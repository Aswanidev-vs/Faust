package session

import (
	"context"
	"fmt"
	"math"

	"faust/internal/kern"
)

// prefillChunkTokens bounds batched-prefill scratch. Each chunk reads the
// weights once for all its tokens; larger prompts pay one weight pass per
// chunk instead of one per token (the sequential stepLFM3 path).
const prefillChunkTokens = 64

type lfm3Batch struct {
	x, h, aux, tmpH        []float32 // [T*hidden]
	q, attn                []float32 // [T*heads*headDim]
	k, v                   []float32 // [T*kvHeads*headDim]
	gate, up, mid          []float32 // [T*inter]
	proj3, convIn, convOut []float32 // [T*3*hidden], [T*hidden], [T*hidden]
	gateVals               []float32 // [T*heads]
}

func newLFM3Batch(m *Model, capTokens int) *lfm3Batch {
	kvW := m.kvHeads * m.headDim
	return &lfm3Batch{
		x:        make([]float32, capTokens*m.hidden),
		h:        make([]float32, capTokens*m.hidden),
		attn:     make([]float32, capTokens*m.heads*m.headDim),
		aux:      make([]float32, capTokens*m.hidden),
		tmpH:     make([]float32, capTokens*m.hidden),
		q:        make([]float32, capTokens*m.heads*m.headDim),
		k:        make([]float32, capTokens*kvW),
		v:        make([]float32, capTokens*kvW),
		gate:     make([]float32, capTokens*m.inter),
		up:       make([]float32, capTokens*m.inter),
		mid:      make([]float32, capTokens*m.inter),
		proj3:    make([]float32, capTokens*3*m.hidden),
		convIn:   make([]float32, capTokens*m.hidden),
		convOut:  make([]float32, capTokens*m.hidden),
		gateVals: make([]float32, capTokens*m.heads),
	}
}

func (s *Session) matmul(dst []float32, w matWeight, in []float32, tokens, rows, cols int) error {
	return w.MatMul(dst, in, tokens, rows, cols, s.threads)
}

func (s *Session) rmsNormRow(dst, x, scale []float32, width int) error {
	s.args[0], s.args[1] = x, scale
	return kern.ScalarRMSNorm(dst, s.args[:2], kern.Attrs{Cols: width, Eps: s.m.eps})
}

// addResidualNorm adds aux (sandwich-RMSNormed when configured) into x.
// tmp must have len == len(x).
func (s *Session) addResidualNorm(x, aux, norm, tmp []float32) error {
	width := len(x)
	if s.m.useSandwich && len(norm) == width {
		s.args[0], s.args[1] = aux, norm
		if err := kern.ScalarRMSNorm(tmp, s.args[:2], kern.Attrs{Cols: width, Eps: s.m.eps}); err != nil {
			return err
		}
		for i := range x {
			x[i] += tmp[i]
		}
		return nil
	}
	for i := range x {
		x[i] += aux[i]
	}
	return nil
}

// prefillLFM3 processes prompt ids in chunks through the same layers as
// stepLFM3, returning the next-token logits for the last prompt position.
// Results match sequential stepping (asserted by tests); the win is reading
// each weight matrix once per chunk instead of once per token.
func (s *Session) prefillLFM3(ctx context.Context, ids []int) ([]float32, error) {
	m := s.m
	if len(ids) == 0 {
		return nil, fmt.Errorf("session: empty prompt")
	}
	b := newLFM3Batch(m, min(prefillChunkTokens, len(ids)))
	lastT := 0
	for start := 0; start < len(ids); start += prefillChunkTokens {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := min(start+prefillChunkTokens, len(ids))
		if err := s.prefillChunkLFM3(b, ids[start:end]); err != nil {
			return nil, err
		}
		lastT = end - start
		s.pos += lastT
	}
	copy(s.x, b.x[(lastT-1)*m.hidden:lastT*m.hidden])
	s.args[0], s.args[1] = s.x, m.finalNorm
	if err := kern.ScalarRMSNorm(s.h, s.args[:2], kern.Attrs{Cols: m.hidden, Eps: m.eps}); err != nil {
		return nil, fmt.Errorf("session: final rmsnorm: %w", err)
	}
	head := m.lmHead
	if head.IsZero() {
		head = m.emb
	}
	if err := s.matvec(s.logits, head, s.h, m.vocab, m.hidden); err != nil {
		return nil, fmt.Errorf("session: lm head: %w", err)
	}
	return s.logits, nil
}

// prefillChunkLFM3 runs one chunk of ids through all layers. s.pos is the
// chunk's base position on entry and is advanced by the caller.
func (s *Session) prefillChunkLFM3(b *lfm3Batch, ids []int) error {
	m := s.m
	T := len(ids)
	H := m.hidden
	hd := m.headDim
	kvW := m.kvHeads * hd
	qW := m.heads * hd
	base := s.pos
	cosH := make([]float32, hd/2)
	sinH := make([]float32, hd/2)

	for t, id := range ids {
		if err := m.emb.EmbRow(b.x[t*H:(t+1)*H], id, H); err != nil {
			return fmt.Errorf("session: embedding: %w", err)
		}
	}

	for li := range m.layers {
		lw := &m.layers[li]
		for t := 0; t < T; t++ {
			if err := s.rmsNormRow(b.h[t*H:(t+1)*H], b.x[t*H:(t+1)*H], lw.norm, H); err != nil {
				return fmt.Errorf("session: layer %d rmsnorm: %w", li, err)
			}
		}

		if lw.layerType != "conv" {
			if err := s.matmul(b.q[:T*qW], lw.q, b.h[:T*H], T, qW, H); err != nil {
				return fmt.Errorf("session: layer %d q: %w", li, err)
			}
			if len(lw.qNorm) == hd {
				for t := 0; t < T; t++ {
					for h := 0; h < m.heads; h++ {
						sl := b.q[t*qW+h*hd : t*qW+(h+1)*hd]
						s.args[0], s.args[1] = sl, lw.qNorm
						if err := kern.ScalarRMSNorm(sl, s.args[:2], kern.Attrs{Cols: hd, Eps: m.eps}); err != nil {
							return fmt.Errorf("session: layer %d qnorm: %w", li, err)
						}
					}
				}
			}
			if err := s.matmul(b.k[:T*kvW], lw.k, b.h[:T*H], T, kvW, H); err != nil {
				return fmt.Errorf("session: layer %d k: %w", li, err)
			}
			if len(lw.kNorm) == hd {
				for t := 0; t < T; t++ {
					for h := 0; h < m.kvHeads; h++ {
						sl := b.k[t*kvW+h*hd : t*kvW+(h+1)*hd]
						s.args[0], s.args[1] = sl, lw.kNorm
						if err := kern.ScalarRMSNorm(sl, s.args[:2], kern.Attrs{Cols: hd, Eps: m.eps}); err != nil {
							return fmt.Errorf("session: layer %d knorm: %w", li, err)
						}
					}
				}
			}
			if err := s.matmul(b.v[:T*kvW], lw.v, b.h[:T*H], T, kvW, H); err != nil {
				return fmt.Errorf("session: layer %d v: %w", li, err)
			}
			for t := 0; t < T; t++ {
				ropeCosSin(lw.layerType, base+t, hd, cosH, sinH)
				ropeApplyRow(b.q[t*qW:(t+1)*qW], m.heads, b.k[t*kvW:(t+1)*kvW], m.kvHeads, hd, cosH, sinH)
			}
			for t := 0; t < T; t++ {
				if _, err := s.kv.Append(li, b.k[t*kvW:(t+1)*kvW], b.v[t*kvW:(t+1)*kvW]); err != nil {
					return fmt.Errorf("session: layer %d kv append: %w", li, err)
				}
			}
			total := base + T
			if err := s.kv.Gather(li, total, s.kScr, s.vScr); err != nil {
				return fmt.Errorf("session: layer %d kv gather: %w", li, err)
			}
			// Sliding-window layers attend over the full prefix here, exactly
			// as stepLFM3 does; windowing is a separate parity fix.
			for t := 0; t < T; t++ {
				if err := kern.AttentionStrided(b.attn[t*qW:(t+1)*qW], b.q[t*qW:(t+1)*qW], s.kScr, s.vScr, s.scores, m.heads, m.kvHeads, hd, base+t+1, total); err != nil {
					return fmt.Errorf("session: layer %d attention: %w", li, err)
				}
			}
			if m.useAttnGate && !lw.gProj.IsZero() {
				if err := s.matmul(b.gateVals[:T*m.heads], lw.gProj, b.h[:T*H], T, m.heads, H); err != nil {
					return fmt.Errorf("session: layer %d gate proj: %w", li, err)
				}
				for t := 0; t < T; t++ {
					for h := 0; h < m.heads; h++ {
						g := float32(1.0 / (1.0 + math.Exp(float64(-b.gateVals[t*m.heads+h]))))
						for d := 0; d < hd; d++ {
							b.attn[t*qW+h*hd+d] *= g
						}
					}
				}
			}
			if err := s.matmul(b.aux[:T*H], lw.o, b.attn[:T*qW], T, H, qW); err != nil {
				return fmt.Errorf("session: layer %d o: %w", li, err)
			}
			for t := 0; t < T; t++ {
				if err := s.addResidualNorm(b.x[t*H:(t+1)*H], b.aux[t*H:(t+1)*H], lw.postOpNorm, b.tmpH[t*H:(t+1)*H]); err != nil {
					return fmt.Errorf("session: layer %d post op norm: %w", li, err)
				}
			}
		} else {
			if err := s.prefillConvChunk(b, lw, li, T); err != nil {
				return err
			}
		}
		// SwiGLU FFN, batched over tokens.
		for t := 0; t < T; t++ {
			if err := s.rmsNormRow(b.h[t*H:(t+1)*H], b.x[t*H:(t+1)*H], lw.ffnNorm, H); err != nil {
				return fmt.Errorf("session: layer %d ffn rmsnorm: %w", li, err)
			}
		}
		if err := s.matmul(b.gate[:T*m.inter], lw.gate, b.h[:T*H], T, m.inter, H); err != nil {
			return fmt.Errorf("session: layer %d gate: %w", li, err)
		}
		if err := s.matmul(b.up[:T*m.inter], lw.up, b.h[:T*H], T, m.inter, H); err != nil {
			return fmt.Errorf("session: layer %d up: %w", li, err)
		}
		for t := 0; t < T; t++ {
			gateRow := b.gate[t*m.inter : (t+1)*m.inter]
			midRow := b.mid[t*m.inter : (t+1)*m.inter]
			upRow := b.up[t*m.inter : (t+1)*m.inter]
			s.args[0] = gateRow
			if err := kern.ScalarSiLU(midRow, s.args[:1], kern.Attrs{}); err != nil {
				return fmt.Errorf("session: layer %d silu: %w", li, err)
			}
			for i := range midRow {
				midRow[i] *= upRow[i]
			}
		}
		if err := s.matmul(b.aux[:T*H], lw.down, b.mid[:T*m.inter], T, H, m.inter); err != nil {
			return fmt.Errorf("session: layer %d down: %w", li, err)
		}
		for t := 0; t < T; t++ {
			if err := s.addResidualNorm(b.x[t*H:(t+1)*H], b.aux[t*H:(t+1)*H], lw.postFfnNorm, b.tmpH[t*H:(t+1)*H]); err != nil {
				return fmt.Errorf("session: layer %d post ffn norm: %w", li, err)
			}
		}
	}
	return nil
}

// prefillConvChunk runs one gated short-conv layer over a chunk: in-proj
// matmul, depthwise causal convolution against the carried state, out-proj
// matmul, sandwich norm + residual. Mirrors the conv branch of stepLFM3.
func (s *Session) prefillConvChunk(b *lfm3Batch, lw *layerWeights, li, T int) error {
	m := s.m
	H := m.hidden
	if err := s.matmul(b.proj3[:T*3*H], lw.inProj, b.h[:T*H], T, 3*H, H); err != nil {
		return fmt.Errorf("session: layer %d in_proj: %w", li, err)
	}
	// Gated input: B * x (third chunk), keeping C (second chunk) for later.
	for t := 0; t < T; t++ {
		row := b.proj3[t*3*H : (t+1)*3*H]
		for c := 0; c < H; c++ {
			b.convIn[t*H+c] = row[c] * row[2*H+c]
		}
	}
	L := m.convLCache
	if L <= 1 {
		L = 2
	}
	stateLen := L - 1
	st := s.convStates[li]
	seqAt := func(c, idx int) float32 {
		if idx < stateLen {
			return st[c*stateLen+idx]
		}
		return b.convIn[(idx-stateLen)*H+c]
	}
	for c := 0; c < H; c++ {
		var bias float32
		if len(lw.convBiasW) == H {
			bias = lw.convBiasW[c]
		}
		wRow := lw.convW[c*L : (c+1)*L]
		for t := 0; t < T; t++ {
			acc := bias
			for k := 0; k < L; k++ {
				acc += wRow[k] * seqAt(c, t+k)
			}
			b.convOut[t*H+c] = acc
		}
	}
	// Carry the last stateLen inputs forward as the next chunk's state.
	vals := make([]float32, stateLen)
	for c := 0; c < H; c++ {
		for k := 0; k < stateLen; k++ {
			vals[k] = seqAt(c, T+k)
		}
		copy(st[c*stateLen:(c+1)*stateLen], vals)
	}
	// y = C * convOut, then out-proj.
	for t := 0; t < T; t++ {
		row := b.proj3[t*3*H : (t+1)*3*H]
		for c := 0; c < H; c++ {
			b.convOut[t*H+c] *= row[H+c]
		}
	}
	if err := s.matmul(b.aux[:T*H], lw.outProj, b.convOut[:T*H], T, H, H); err != nil {
		return fmt.Errorf("session: layer %d out_proj: %w", li, err)
	}
	for t := 0; t < T; t++ {
		if err := s.addResidualNorm(b.x[t*H:(t+1)*H], b.aux[t*H:(t+1)*H], lw.postOpNorm, b.tmpH[t*H:(t+1)*H]); err != nil {
			return fmt.Errorf("session: layer %d post op norm: %w", li, err)
		}
	}
	return nil
}
