// Package session runs Llama-class decode over validated weights: prefill,
// autoregressive steps through the Phase 1 scalar kernels, a block-paged KV
// cache, and sampling. It is the Phase 3 runtime (ARCHITECTURE.md §11); the
// models/llama IR adapter remains the static-graph demo path.
package session

import (
	"encoding/binary"
	"fmt"
	"runtime"
	"slices"
	"sync"

	"faust/internal/format"
	"faust/internal/format/hfconfig"
	"faust/internal/quant"
	"faust/internal/tensor"
)

// Weight name aliases: canonical Hugging Face first, GGUF short form second.
// Adapters in other families will declare their own tables (§11.1).
var (
	embNames      = []string{"model.embed_tokens.weight", "token_embd.weight"}
	finalNormName = []string{"model.norm.weight", "output_norm.weight"}
	lmHeadNames   = []string{"lm_head.weight", "output.weight"}

	layerNames = []struct {
		norm, q, k, v, o, ffnNorm, gate, up, down []string
	}{
		{
			norm:    []string{"model.layers.%d.input_layernorm.weight", "blk.%d.attn_norm.weight"},
			q:       []string{"model.layers.%d.self_attn.q_proj.weight", "blk.%d.attn_q.weight"},
			k:       []string{"model.layers.%d.self_attn.k_proj.weight", "blk.%d.attn_k.weight"},
			v:       []string{"model.layers.%d.self_attn.v_proj.weight", "blk.%d.attn_v.weight"},
			o:       []string{"model.layers.%d.self_attn.o_proj.weight", "blk.%d.attn_output.weight"},
			ffnNorm: []string{"model.layers.%d.post_attention_layernorm.weight", "blk.%d.ffn_norm.weight"},
			gate:    []string{"model.layers.%d.mlp.gate_proj.weight", "blk.%d.ffn_gate.weight"},
			up:      []string{"model.layers.%d.mlp.up_proj.weight", "blk.%d.ffn_up.weight"},
			down:    []string{"model.layers.%d.mlp.down_proj.weight", "blk.%d.ffn_down.weight"},
		},
	}
)

type layerWeights struct {
	layerType        string
	norm, q, k, v, o []float32
	ffnNorm          []float32
	gate, up, down   []float32
	qNorm, kNorm     []float32
	gProj            []float32
	postOpNorm       []float32
	postFfnNorm      []float32
	convW            []float32
	convBiasW        []float32
	inProj, outProj  []float32
}

// Model is a validated Llama-class weight set ready for decode. Weights are
// decoded to []float32 once at load; the store's borrowed bytes are not
// retained, so the store may close independently after LoadModel.
type Model struct {
	modelType      string
	cfg            *hfconfig.Config
	eps            float32
	hidden, inter  int
	heads, kvHeads int
	headDim        int
	vocab          int
	emb            []float32
	layers         []layerWeights
	finalNorm      []float32
	lmHead         []float32 // nil means tied to emb
	eos            int
	layerTypes     []string
	useSandwich    bool
	useAttnGate    bool
	convLCache     int
	convBias       bool
	slidingWindow  int
}

// VocabSize returns the embedding row count.
func (m *Model) VocabSize() int { return m.vocab }

// EOS returns the configured end-of-sequence token id, or -1 when unset.
func (m *Model) EOS() int { return m.eos }

// LoadModel validates cfg and store into a decodable Model. Every required
// tensor must exist as F32 with the shape the config implies; a quantized or
// mis-shaped weight is a load error, never a mid-generation surprise (§13).
func LoadModel(cfg *hfconfig.Config, store format.Store) (*Model, error) {
	if cfg == nil {
		return nil, fmt.Errorf("session: nil config")
	}
	if cfg.ModelType == "lfm3" {
		return loadLFM3Model(cfg, store)
	}
	hidden := cfg.HiddenSize
	if hidden <= 0 || cfg.NumAttentionHeads <= 0 || hidden%cfg.NumAttentionHeads != 0 {
		return nil, fmt.Errorf("session: hidden_size %d not divisible by num_attention_heads %d", hidden, cfg.NumAttentionHeads)
	}
	kvHeads := cfg.NumKeyValueHeads
	if kvHeads <= 0 {
		kvHeads = cfg.NumAttentionHeads
	}
	if cfg.NumAttentionHeads%kvHeads != 0 {
		return nil, fmt.Errorf("session: heads %d not a multiple of kv heads %d", cfg.NumAttentionHeads, kvHeads)
	}
	m := &Model{
		cfg: cfg, hidden: hidden, inter: cfg.IntermediateSize,
		heads: cfg.NumAttentionHeads, kvHeads: kvHeads,
		headDim: hidden / cfg.NumAttentionHeads, eos: cfg.EOS,
	}
	m.eps = float32(cfg.RMSNormEps)
	if m.eps == 0 {
		m.eps = 1e-5
	}

	embW, err := lookup(store, embNames)
	if err != nil {
		return nil, err
	}
	if len(embW.Shape) != 2 || embW.Shape[1] != int64(hidden) {
		return nil, fmt.Errorf("session: embedding shape %v, want [vocab %d]", []int64(embW.Shape), hidden)
	}
	m.vocab = int(embW.Shape[0])
	if cfg.VocabSize > 0 && cfg.VocabSize != m.vocab {
		return nil, fmt.Errorf("session: vocab_size %d != embedding rows %d", cfg.VocabSize, m.vocab)
	}
	if m.emb, err = toF32(embW); err != nil {
		return nil, fmt.Errorf("session: %w", err)
	}

	names := layerNames[0]
	for li := 0; li < cfg.NumHiddenLayers; li++ {
		var lw layerWeights
		steps := []struct {
			dst   *[]float32
			alias []string
			want  tensor.Shape
		}{
			{&lw.norm, names.norm, tensor.Shape{int64(hidden)}},
			{&lw.q, names.q, tensor.Shape{int64(hidden), int64(hidden)}},
			{&lw.k, names.k, tensor.Shape{int64(kvHeads * m.headDim), int64(hidden)}},
			{&lw.v, names.v, tensor.Shape{int64(kvHeads * m.headDim), int64(hidden)}},
			{&lw.o, names.o, tensor.Shape{int64(hidden), int64(hidden)}},
			{&lw.ffnNorm, names.ffnNorm, tensor.Shape{int64(hidden)}},
			{&lw.gate, names.gate, tensor.Shape{int64(cfg.IntermediateSize), int64(hidden)}},
			{&lw.up, names.up, tensor.Shape{int64(cfg.IntermediateSize), int64(hidden)}},
			{&lw.down, names.down, tensor.Shape{int64(hidden), int64(cfg.IntermediateSize)}},
		}
		for _, st := range steps {
			alias := make([]string, len(st.alias))
			for i, a := range st.alias {
				alias[i] = fmt.Sprintf(a, li)
			}
			w, err := lookup(store, alias)
			if err != nil {
				return nil, fmt.Errorf("session: layer %d: %w", li, err)
			}
			if !slices.Equal([]int64(w.Shape), []int64(st.want)) {
				return nil, fmt.Errorf("session: layer %d weight %q shape %v, want %v", li, w.Name, []int64(w.Shape), st.want)
			}
			f, err := toF32(w)
			if err != nil {
				return nil, fmt.Errorf("session: layer %d: %w", li, err)
			}
			*st.dst = f
		}
		m.layers = append(m.layers, lw)
	}

	fn, err := lookup(store, finalNormName)
	if err != nil {
		return nil, err
	}
	if !slices.Equal([]int64(fn.Shape), []int64{int64(hidden)}) {
		return nil, fmt.Errorf("session: final norm shape %v, want [%d]", []int64(fn.Shape), hidden)
	}
	if m.finalNorm, err = toF32(fn); err != nil {
		return nil, fmt.Errorf("session: %w", err)
	}
	if w, ok := lookupOK(store, lmHeadNames); ok {
		want := tensor.Shape{int64(m.vocab), int64(hidden)}
		if !slices.Equal([]int64(w.Shape), []int64(want)) {
			return nil, fmt.Errorf("session: lm head shape %v, want %v", []int64(w.Shape), want)
		}
		if m.lmHead, err = toF32(w); err != nil {
			return nil, fmt.Errorf("session: %w", err)
		}
	}
	return m, nil
}

func lookup(store format.Store, names []string) (format.Weight, error) {
	w, ok := lookupOK(store, names)
	if !ok {
		return format.Weight{}, fmt.Errorf("session: weight not found (tried %v)", names)
	}
	return w, nil
}

func lookupOK(store format.Store, names []string) (format.Weight, bool) {
	for _, n := range names {
		if w, found := store.Weight(n); found {
			return w, true
		}
	}
	return format.Weight{}, false
}

// toF32 decodes an F32 weight once. Quantized scores stay unsupported until
// the Phase 4 fused kernels land; dequantizing here would hide that boundary.
func toF32(w format.Weight) ([]float32, error) {
	if w.DType != tensor.F32 {
		return nil, fmt.Errorf("weight %q dtype %s, want F32", w.Name, w.DType)
	}
	t := tensor.Tensor{Name: w.Name, DT: w.DType, Shape: w.Shape, Data: w.Data, Quant: w.Quant}
	f, err := t.F32s()
	if err != nil {
		return nil, err
	}
	n, err := w.Shape.Numel()
	if err != nil || int64(len(f)) != n {
		return nil, fmt.Errorf("weight %q: %d floats for shape %v", w.Name, len(f), []int64(w.Shape))
	}
	return f, nil
}

// dequantParallel expands quantized blocks into dst, splitting the block
// range across workers for large weights. Malformed inputs fall through to
// the sequential decoder so its error is preserved verbatim. Chunks are
// block-aligned and write disjoint dst ranges.
func dequantParallel(dst []float32, src []byte, blockBytes, blockValues int, fn func([]float32, []byte) error) error {
	if len(src)%blockBytes != 0 || len(dst) != len(src)/blockBytes*blockValues {
		return fn(dst, src)
	}
	blocks := len(src) / blockBytes
	workers := runtime.NumCPU()
	if workers > 16 {
		workers = 16
	}
	if workers <= 1 || blocks < workers*4 {
		return fn(dst, src)
	}
	per := (blocks + workers - 1) / workers
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for wi := 0; wi < workers; wi++ {
		start := wi * per
		if start >= blocks {
			break
		}
		end := min(start+per, blocks)
		wg.Add(1)
		go func(wi, start, end int) {
			defer wg.Done()
			errs[wi] = fn(dst[start*blockValues:end*blockValues], src[start*blockBytes:end*blockBytes])
		}(wi, start, end)
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

// weightToF32 decodes a weight (F32, Q4_0, Q8_0, or Q6_K) into a flat
// []float32 of numel elements. Large quantized weights dequantize in
// parallel across blocks (see dequantParallel).
func weightToF32(w format.Weight) ([]float32, error) {
	n, err := w.Shape.Numel()
	if err != nil {
		return nil, fmt.Errorf("weight %q: %w", w.Name, err)
	}
	if n <= 0 {
		return nil, fmt.Errorf("weight %q: invalid numel %d", w.Name, n)
	}
	switch w.DType {
	case tensor.F32:
		return toF32(w)
	case tensor.Q4_0:
		dst := make([]float32, n)
		if err := dequantParallel(dst, w.Data, quant.Q4_0BlockBytes, quant.Q4_0BlockValues, quant.DequantQ4_0); err != nil {
			return nil, fmt.Errorf("weight %q: %w", w.Name, err)
		}
		return dst, nil
	case tensor.Q8_0:
		dst := make([]float32, n)
		if err := dequantParallel(dst, w.Data, quant.Q8_0BlockBytes, quant.Q8_0BlockValues, quant.DequantQ8_0); err != nil {
			return nil, fmt.Errorf("weight %q: %w", w.Name, err)
		}
		return dst, nil
	case tensor.Q6_K:
		dst := make([]float32, n)
		if err := dequantParallel(dst, w.Data, 210, 256, dequantQ6_K); err != nil {
			return nil, fmt.Errorf("weight %q: %w", w.Name, err)
		}
		return dst, nil
	default:
		return nil, fmt.Errorf("weight %q: unsupported dtype %s", w.Name, w.DType)
	}
}

// dequantQ6_K expands Q6_K blocks into dst.
func dequantQ6_K(dst []float32, src []byte) error {
	const blockSizeValues = 256
	const blockSizeBytes = 210
	if len(src)%blockSizeBytes != 0 {
		return fmt.Errorf("%w: %d bytes is not a whole number of Q6_K blocks (%d)", quant.ErrLayout, len(src), blockSizeBytes)
	}
	want := len(src) / blockSizeBytes * blockSizeValues
	if len(dst) != want {
		return fmt.Errorf("%w: dst %d elements, want %d", quant.ErrLayout, len(dst), want)
	}
	for blk, off := 0, 0; off < len(src); blk, off = blk+1, off+blockSizeBytes {
		b := src[off : off+blockSizeBytes]
		d := quant.F16ToF32(binary.LittleEndian.Uint16(b[208:210]))
		ql := b[0:128]
		qh := b[128:192]
		sc := b[192:208]
		out := dst[blk*blockSizeValues:]
		qql := ql
		qqh := qh
		ssc := sc
		y := out
		for n := 0; n < blockSizeValues; n += 128 {
			for l := 0; l < 32; l++ {
				is := l / 16
				q1 := int(qql[l]&0x0F) | ((int(qqh[l]>>0) & 3) << 4)
				q1 -= 32
				q2 := int(qql[l+32]&0x0F) | ((int(qqh[l]>>2) & 3) << 4)
				q2 -= 32
				q3 := int(qql[l]>>4) | ((int(qqh[l]>>4) & 3) << 4)
				q3 -= 32
				q4 := int(qql[l+32]>>4) | ((int(qqh[l]>>6) & 3) << 4)
				q4 -= 32
				y[l] = d * float32(int8(ssc[is+0])) * float32(q1)
				y[l+32] = d * float32(int8(ssc[is+2])) * float32(q2)
				y[l+64] = d * float32(int8(ssc[is+4])) * float32(q3)
				y[l+96] = d * float32(int8(ssc[is+6])) * float32(q4)
			}
			y = y[128:]
			qql = qql[64:]
			qqh = qqh[32:]
			ssc = ssc[8:]
		}
	}
	return nil
}
