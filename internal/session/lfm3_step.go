package session

import (
	"fmt"
	"math"

	"faust/internal/kern"
)

func (s *Session) stepLFM3(tokenID int) ([]float32, error) {
	m := s.m
	pos := s.pos
	if err := m.emb.EmbRow(s.x, tokenID, m.hidden); err != nil {
		return nil, fmt.Errorf("session: embedding: %w", err)
	}

	for li := range m.layers {
		lw := &m.layers[li]
		// operator norm
		s.args[0], s.args[1] = s.x, lw.norm
		if err := kern.ScalarRMSNorm(s.h, s.args[:2], kern.Attrs{Cols: m.hidden, Eps: m.eps}); err != nil {
			return nil, fmt.Errorf("session: layer %d rmsnorm: %w", li, err)
		}

		if lw.layerType != "conv" {
			kvRows := m.kvHeads * m.headDim
			// q
			if err := s.matvec(s.q, lw.q, s.h, m.hidden, m.hidden); err != nil {
				return nil, fmt.Errorf("session: layer %d q: %w", li, err)
			}
			if len(lw.qNorm) == m.headDim {
				for h := 0; h < m.heads; h++ {
					off := h * m.headDim
					sl := s.q[off : off+m.headDim]
					in := [][]float32{sl, lw.qNorm}
					if err := kern.ScalarRMSNorm(sl, in, kern.Attrs{Cols: m.headDim, Eps: m.eps}); err != nil {
						return nil, fmt.Errorf("session: layer %d qnorm: %w", li, err)
					}
				}
			}
			// k
			if err := s.matvec(s.k, lw.k, s.h, kvRows, m.hidden); err != nil {
				return nil, fmt.Errorf("session: layer %d k: %w", li, err)
			}
			if len(lw.kNorm) == m.headDim {
				for h := 0; h < m.kvHeads; h++ {
					off := h * m.headDim
					sl := s.k[off : off+m.headDim]
					in := [][]float32{sl, lw.kNorm}
					if err := kern.ScalarRMSNorm(sl, in, kern.Attrs{Cols: m.headDim, Eps: m.eps}); err != nil {
						return nil, fmt.Errorf("session: layer %d knorm: %w", li, err)
					}
				}
			}
			// v
			if err := s.matvec(s.v, lw.v, s.h, kvRows, m.hidden); err != nil {
				return nil, fmt.Errorf("session: layer %d v: %w", li, err)
			}
			// RoPE
			s.applyRopeLFM(lw.layerType, pos)

			if _, err := s.kv.Append(li, s.k, s.v); err != nil {
				return nil, fmt.Errorf("session: layer %d kv append: %w", li, err)
			}
			if err := s.kv.Gather(li, pos+1, s.kScr, s.vScr); err != nil {
				return nil, fmt.Errorf("session: layer %d kv gather: %w", li, err)
			}
			if err := kern.Attention(s.attn, s.q, s.kScr, s.vScr, s.scores, m.heads, m.kvHeads, m.headDim, pos+1); err != nil {
				return nil, fmt.Errorf("session: layer %d attention: %w", li, err)
			}
			// attention gate
			if m.useAttnGate && !lw.gProj.IsZero() {
				gateVals := make([]float32, m.heads)
				if err := s.matvec(gateVals, lw.gProj, s.h, m.heads, m.hidden); err != nil {
					return nil, fmt.Errorf("session: layer %d gate proj: %w", li, err)
				}
				for h := 0; h < m.heads; h++ {
					g := float32(1.0 / (1.0 + math.Exp(float64(-gateVals[h]))))
					for d := 0; d < m.headDim; d++ {
						s.attn[h*m.headDim+d] *= g
					}
				}
			}
			// o_proj
			if err := s.matvec(s.aux[:m.hidden], lw.o, s.attn, m.hidden, m.hidden); err != nil {
				return nil, fmt.Errorf("session: layer %d o: %w", li, err)
			}
			// post operator norm + residual
			if m.useSandwich && len(lw.postOpNorm) == m.hidden {
				s.args[0], s.args[1] = s.aux[:m.hidden], lw.postOpNorm
				if err := kern.ScalarRMSNorm(s.tmp[:m.hidden], s.args[:2], kern.Attrs{Cols: m.hidden, Eps: m.eps}); err != nil {
					return nil, fmt.Errorf("session: layer %d post op norm: %w", li, err)
				}
				for i := 0; i < m.hidden; i++ {
					s.x[i] += s.tmp[i]
				}
			} else {
				for i := 0; i < m.hidden; i++ {
					s.x[i] += s.aux[i]
				}
			}
		} else {
			// conv
			if err := s.matvec(s.tmp[:3*m.hidden], lw.inProj, s.h, 3*m.hidden, m.hidden); err != nil {
				return nil, fmt.Errorf("session: layer %d in_proj: %w", li, err)
			}
			B := s.tmp[:m.hidden]
			C := s.tmp[m.hidden : 2*m.hidden]
			xv := s.tmp[2*m.hidden : 3*m.hidden]
			for i := 0; i < m.hidden; i++ {
				s.gate[i] = B[i] * xv[i]
			}
			st := s.convStates[li]
			L := m.convLCache
			if L <= 1 {
				L = 2
			}
			stateLen := L - 1
			convOut := s.attn
			for c := 0; c < m.hidden; c++ {
				acc := float32(0)
				if lw.convBiasW != nil && len(lw.convBiasW) == m.hidden {
					acc = lw.convBiasW[c]
				}
				for k := 0; k < L; k++ {
					var val float32
					if k < stateLen {
						val = st[c*stateLen+k]
					} else {
						val = s.gate[c]
					}
					acc += lw.convW[c*L+k] * val
				}
				convOut[c] = acc
			}
			// update state (shift within the channel row only)
			for c := 0; c < m.hidden; c++ {
				row := st[c*stateLen : (c+1)*stateLen]
				copy(row, row[1:])
				row[stateLen-1] = s.gate[c]
			}
			// y = C * convOut
			for i := 0; i < m.hidden; i++ {
				s.gate[i] = C[i] * convOut[i]
			}
			if err := s.matvec(s.aux[:m.hidden], lw.outProj, s.gate[:m.hidden], m.hidden, m.hidden); err != nil {
				return nil, fmt.Errorf("session: layer %d out_proj: %w", li, err)
			}
			if m.useSandwich && len(lw.postOpNorm) == m.hidden {
				s.args[0], s.args[1] = s.aux[:m.hidden], lw.postOpNorm
				if err := kern.ScalarRMSNorm(s.tmp[:m.hidden], s.args[:2], kern.Attrs{Cols: m.hidden, Eps: m.eps}); err != nil {
					return nil, fmt.Errorf("session: layer %d post op norm: %w", li, err)
				}
				for i := 0; i < m.hidden; i++ {
					s.x[i] += s.tmp[i]
				}
			} else {
				for i := 0; i < m.hidden; i++ {
					s.x[i] += s.aux[i]
				}
			}
		}

		// FFN SwiGLU
		s.args[0], s.args[1] = s.x, lw.ffnNorm
		if err := kern.ScalarRMSNorm(s.h, s.args[:2], kern.Attrs{Cols: m.hidden, Eps: m.eps}); err != nil {
			return nil, fmt.Errorf("session: layer %d ffn rmsnorm: %w", li, err)
		}
		if err := s.matvec(s.gate, lw.gate, s.h, m.inter, m.hidden); err != nil {
			return nil, fmt.Errorf("session: layer %d gate: %w", li, err)
		}
		if err := s.matvec(s.up, lw.up, s.h, m.inter, m.hidden); err != nil {
			return nil, fmt.Errorf("session: layer %d up: %w", li, err)
		}
		s.args[0] = s.gate
		if err := kern.ScalarSiLU(s.tmp[:m.inter], s.args[:1], kern.Attrs{}); err != nil {
			return nil, fmt.Errorf("session: layer %d silu: %w", li, err)
		}
		for i := 0; i < m.inter; i++ {
			s.mid[i] = s.tmp[i] * s.up[i]
		}
		if err := s.matvec(s.aux[:m.hidden], lw.down, s.mid, m.hidden, m.inter); err != nil {
			return nil, fmt.Errorf("session: layer %d down: %w", li, err)
		}
		if m.useSandwich && len(lw.postFfnNorm) == m.hidden {
			s.args[0], s.args[1] = s.aux[:m.hidden], lw.postFfnNorm
			if err := kern.ScalarRMSNorm(s.tmp[:m.hidden], s.args[:2], kern.Attrs{Cols: m.hidden, Eps: m.eps}); err != nil {
				return nil, fmt.Errorf("session: layer %d post ffn norm: %w", li, err)
			}
			for i := 0; i < m.hidden; i++ {
				s.x[i] += s.tmp[i]
			}
		} else {
			for i := 0; i < m.hidden; i++ {
				s.x[i] += s.aux[i]
			}
		}
	}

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
	s.pos++
	return s.logits, nil
}

func (s *Session) applyRopeLFM(layerType string, pos int) {
	m := s.m
	hd := m.headDim
	half := hd / 2
	cosH := make([]float32, half)
	sinH := make([]float32, half)
	ropeCosSin(layerType, pos, hd, cosH, sinH)
	ropeApplyRow(s.q, m.heads, s.k, m.kvHeads, hd, cosH, sinH)
}

// ropeCosSin fills per-position cos/sin tables (len headDim/2) for one
// layer type: full_attention uses theta 1e6 with partial rotary factor 0.5
// (angles past the rotary fraction get cos=1, sin=0), sliding_attention
// uses theta 1e4 on the full head dim.
func ropeCosSin(layerType string, pos, hd int, cosH, sinH []float32) {
	half := hd / 2
	theta := 1e4
	partial := 1.0
	if layerType == "full_attention" {
		theta = 1e6
		partial = 0.5
	}
	ropeAngles := int(partial * float64(hd) / 2.0)
	for j := 0; j < half; j++ {
		if j < ropeAngles {
			angle := float64(pos) / math.Pow(theta, float64(2*j)/float64(hd))
			cosH[j] = float32(math.Cos(angle))
			sinH[j] = float32(math.Sin(angle))
		} else {
			cosH[j] = 1
			sinH[j] = 0
		}
	}
}

// ropeApplyRow applies rotate-half RoPE in place to one token's q (heads)
// and k (kvHeads) rows using pre-filled cos/sin tables.
func ropeApplyRow(q []float32, heads int, k []float32, kvHeads int, hd int, cosH, sinH []float32) {
	half := hd / 2
	for h := 0; h < heads; h++ {
		base := h * hd
		for j := 0; j < half; j++ {
			a := q[base+j]
			b := q[base+j+half]
			c := cosH[j]
			sn := sinH[j]
			q[base+j] = a*c - b*sn
			q[base+j+half] = b*c + a*sn
		}
	}
	for h := 0; h < kvHeads; h++ {
		base := h * hd
		for j := 0; j < half; j++ {
			a := k[base+j]
			b := k[base+j+half]
			c := cosH[j]
			sn := sinH[j]
			k[base+j] = a*c - b*sn
			k[base+j+half] = b*c + a*sn
		}
	}
}
