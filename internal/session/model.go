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
	"faust/internal/format/ggufx"
	"faust/internal/format/hfconfig"
	"faust/internal/kern"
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
	layerType       string
	norm            []float32
	q, k, v, o      matWeight
	ffnNorm         []float32
	gate, up, down  matWeight
	qNorm, kNorm    []float32
	gProj           matWeight
	postOpNorm      []float32
	postFfnNorm     []float32
	convW           []float32
	convBiasW       []float32
	inProj, outProj matWeight
}

// matWeight is a model matrix stored either as F32 floats or as retained
// quantized bytes. MatVec/MatMul dispatch by dtype, so Q4_0/Q8_0/Q6_K
// models are never expanded to F32 at load.
type matWeight struct {
	dtype tensor.DType
	q     []byte          // raw quantized bytes when dtype != tensor.F32; aliases the store's Data
	w     []float32       // F32 data when dtype == tensor.F32
	gpu   quant.GPUWeight // device-resident copy when offloaded; nil = CPU only
}

// IsZero reports an unset weight (absent optional weights).
func (m matWeight) IsZero() bool {
	return len(m.w) == 0 && len(m.q) == 0
}

// MatVec computes dst[i] = dot(W[i], in). workers<=1 selects scalar kernels.
func (m matWeight) MatVec(dst, in []float32, rows, cols, workers int) error {
	// GPU dispatch is single-dispatch (never row-split): session-level calls
	// are sequential, so one session never issues concurrent GPU matvecs.
	// A backend declining (false) falls through to the CPU kernels below.
	if m.gpu != nil {
		if b := quant.GPU(); b != nil {
			handled := false
			switch m.dtype {
			case tensor.Q4_0:
				handled = b.MatVecQ4_0(m.gpu, dst, in)
			case tensor.Q6_K:
				handled = b.MatVecQ6_K(m.gpu, dst, in)
			}
			if handled {
				return nil
			}
		}
	}
	switch m.dtype {
	case tensor.F32:
		return kern.MatVecParallel(dst, m.w, in, rows, cols, workers)
	case tensor.Q4_0:
		if workers <= 1 {
			return quant.MatVecQ4_0(dst, m.q, in, rows, cols)
		}
		return quant.MatVecQ4_0Parallel(dst, m.q, in, rows, cols, workers)
	case tensor.Q8_0:
		if workers <= 1 {
			return quant.MatVecQ8_0(dst, m.q, in, rows, cols)
		}
		return quant.MatVecQ8_0Parallel(dst, m.q, in, rows, cols, workers)
	case tensor.Q6_K:
		if workers <= 1 {
			return quant.MatVecQ6_K(dst, m.q, in, rows, cols)
		}
		return quant.MatVecQ6_KParallel(dst, m.q, in, rows, cols, workers)
	default:
		return fmt.Errorf("matWeight: unsupported dtype %s", m.dtype)
	}
}

// MatMul computes dst[t*rows+i] = dot(W[i], in[t*cols:(t+1)*cols]) for all tokens.
func (m matWeight) MatMul(dst, in []float32, tokens, rows, cols, workers int) error {
	switch m.dtype {
	case tensor.F32:
		return kern.MatMulParallel(dst, m.w, in, tokens, rows, cols, workers)
	case tensor.Q4_0:
		if m.gpu != nil {
			// GPU-resident weights: prefill must not bypass MatVec's GPU
			// dispatch into the CPU quant kernels. One backend MatMul
			// dispatch covers all tokens (weights stay in VRAM);
			// a declined dispatch falls back to per-token GPU matvecs.
			if rows <= 0 || cols <= 0 || tokens <= 0 {
				return fmt.Errorf("matWeight: MatMul: tokens %d rows %d cols %d must be positive", tokens, rows, cols)
			}
			if len(in) != tokens*cols {
				return fmt.Errorf("matWeight: MatMul: in %d elements, want %d", len(in), tokens*cols)
			}
			if len(dst) != tokens*rows {
				return fmt.Errorf("matWeight: MatMul: dst %d elements, want %d", len(dst), tokens*rows)
			}
			if b := quant.GPU(); b != nil && tokens > 1 && b.MatMulQ4_0(m.gpu, dst, in, tokens, rows, cols) {
				return nil
			}
			for t := 0; t < tokens; t++ {
				if err := m.MatVec(dst[t*rows:(t+1)*rows], in[t*cols:(t+1)*cols], rows, cols, workers); err != nil {
					return err
				}
			}
			return nil
		}
		return quant.MatMulQ4_0Parallel(dst, m.q, in, tokens, rows, cols, workers)
	case tensor.Q8_0, tensor.Q6_K:
		if rows <= 0 || cols <= 0 || tokens <= 0 {
			return fmt.Errorf("matWeight: MatMul: tokens %d rows %d cols %d must be positive", tokens, rows, cols)
		}
		if len(in) != tokens*cols {
			return fmt.Errorf("matWeight: MatMul: in %d elements, want %d", len(in), tokens*cols)
		}
		if len(dst) != tokens*rows {
			return fmt.Errorf("matWeight: MatMul: dst %d elements, want %d", len(dst), tokens*rows)
		}
		// Batched prefill runs the per-token integer vec_dot, re-reading
		// the packed weights per token. The previous path dequantized
		// the whole matrix to a fresh F32 copy on every call (tens of
		// MB per matrix per chunk), which costs far more traffic and
		// allocation than re-reading the compressed bytes; a tiled
		// GEMM kernel is the future optimization (llama.cpp sgemm).
		// GPU-resident Q6_K weights use the single-dispatch GPU matmul.
		if m.dtype == tensor.Q6_K && m.gpu != nil && tokens > 1 {
			if b := quant.GPU(); b != nil && b.MatMulQ6_K(m.gpu, dst, in, tokens, rows, cols) {
				return nil
			}
		}
		for t := 0; t < tokens; t++ {
			if err := m.MatVec(dst[t*rows:(t+1)*rows], in[t*cols:(t+1)*cols], rows, cols, workers); err != nil {
				return err
			}
		}
		return nil
	default:
		return fmt.Errorf("matWeight: unsupported dtype %s", m.dtype)
	}
}

// EmbRow copies/dequantizes embedding row `row` (cols wide) into dst.
func (m matWeight) EmbRow(dst []float32, row, cols int) error {
	if cols <= 0 {
		return fmt.Errorf("matWeight: EmbRow: cols %d must be positive", cols)
	}
	if len(dst) != cols {
		return fmt.Errorf("matWeight: EmbRow: dst %d elements, want %d", len(dst), cols)
	}
	if row < 0 {
		return fmt.Errorf("matWeight: EmbRow: row %d out of range", row)
	}
	switch m.dtype {
	case tensor.F32:
		if (row+1)*cols > len(m.w) {
			return fmt.Errorf("matWeight: EmbRow: row %d out of range for %d elements", row, len(m.w))
		}
		copy(dst, m.w[row*cols:(row+1)*cols])
		return nil
	case tensor.Q4_0, tensor.Q8_0, tensor.Q6_K:
		blockValues, blockBytes, _ := quantBlockLayout(m.dtype)
		if cols%blockValues != 0 {
			return fmt.Errorf("matWeight: EmbRow: cols %d not multiple of %d for %s", cols, blockValues, m.dtype)
		}
		rowBytes := cols / blockValues * blockBytes
		if (row+1)*rowBytes > len(m.q) {
			return fmt.Errorf("matWeight: EmbRow: row %d out of range for %d bytes", row, len(m.q))
		}
		src := m.q[row*rowBytes : (row+1)*rowBytes]
		var err error
		switch m.dtype {
		case tensor.Q4_0:
			err = quant.DequantQ4_0(dst, src)
		case tensor.Q8_0:
			err = quant.DequantQ8_0(dst, src)
		default:
			err = quant.DequantQ6_K(dst, src)
		}
		if err != nil {
			return fmt.Errorf("matWeight: EmbRow: %w", err)
		}
		return nil
	default:
		return fmt.Errorf("matWeight: unsupported dtype %s", m.dtype)
	}
}

func quantBlockLayout(dt tensor.DType) (values, bytes int, ok bool) {
	switch dt {
	case tensor.Q4_0:
		return quant.Q4_0BlockValues, quant.Q4_0BlockBytes, true
	case tensor.Q8_0:
		return quant.Q8_0BlockValues, quant.Q8_0BlockBytes, true
	case tensor.Q6_K:
		return quant.Q6_KBlockValues, quant.Q6_KBlockBytes, true
	}
	return 0, 0, false
}

// matWeightFrom builds a matWeight from a store weight without dequantizing
// quantized weights (they alias w.Data; the Model's retained store keeps
// that memory alive). F32 weights copy via toF32. Unsupported dtypes error.
func matWeightFrom(w format.Weight) (matWeight, error) {
	n, err := w.Shape.Numel()
	if err != nil {
		return matWeight{}, fmt.Errorf("weight %q: %w", w.Name, err)
	}
	if n <= 0 {
		return matWeight{}, fmt.Errorf("weight %q: invalid numel %d", w.Name, n)
	}
	switch w.DType {
	case tensor.F32:
		f, err := toF32(w)
		if err != nil {
			return matWeight{}, err
		}
		return matWeight{dtype: tensor.F32, w: f}, nil
	case tensor.Q4_0, tensor.Q8_0, tensor.Q6_K:
		blockValues, blockBytes, _ := quantBlockLayout(w.DType)
		want := n / int64(blockValues) * int64(blockBytes)
		if n%int64(blockValues) != 0 || int64(len(w.Data)) != want {
			return matWeight{}, fmt.Errorf("weight %q: %d bytes for shape %v, want %d for %s", w.Name, len(w.Data), []int64(w.Shape), want, w.DType)
		}
		return matWeight{dtype: w.DType, q: w.Data}, nil
	default:
		return matWeight{}, fmt.Errorf("weight %q: unsupported dtype %s", w.Name, w.DType)
	}
}

// Model is a validated Llama-class weight set ready for decode. Matrix
// weights keep their stored dtype (quantized weights alias the retained
// store's bytes); norms are decoded to []float32 once at load.
type Model struct {
	modelType      string
	cfg            *hfconfig.Config
	eps            float32
	hidden, inter  int
	heads, kvHeads int
	headDim        int
	vocab          int
	emb            matWeight
	layers         []layerWeights
	finalNorm      []float32
	lmHead         matWeight // zero means tied to emb
	store          format.Store
	closeOnce      sync.Once
	closeErr       error
	eos            int
	layerTypes     []string
	useSandwich    bool
	useAttnGate    bool
	convLCache     int
	convBias       bool
	slidingWindow  int
}

// prefaultStore warms a ggufx store's mappings so the first inference pass
// does not pay demand-paging stalls; a no-op for non-GGUF stores (e.g.
// in-memory safetensors fixtures, already resident).
func prefaultStore(store format.Store) {
	if p, ok := store.(*ggufx.Model); ok {
		p.Prefault()
	}
}

// VocabSize returns the embedding row count.
func (m *Model) VocabSize() int { return m.vocab }

// EOS returns the configured end-of-sequence token id, or -1 when unset.
func (m *Model) EOS() int { return m.eos }

// Close releases the retained store exactly once; safe to call repeatedly.
func (m *Model) Close() error {
	if m == nil {
		return nil
	}
	m.closeOnce.Do(func() {
		m.releaseGPUWeights()
		if m.store != nil {
			m.closeErr = m.store.Close()
		}
	})
	return m.closeErr
}

// LoadModel validates cfg and store into a decodable Model. Matrices may
// be F32, Q4_0, Q8_0, or Q6_K and are retained in their stored form; norms
// are decoded to F32. A mis-shaped or unsupported weight is a load error,
// never a mid-generation surprise (§13). On success the Model retains the
// store (see Close); on any error the store is closed before returning.
func LoadModel(cfg *hfconfig.Config, store format.Store) (m *Model, err error) {
	if cfg == nil {
		if store != nil {
			_ = store.Close()
		}
		return nil, fmt.Errorf("session: nil config")
	}
	if cfg.ModelType == "lfm3" {
		return loadLFM3Model(cfg, store)
	}
	defer func() {
		if err != nil {
			m = nil
			if store != nil {
				_ = store.Close()
			}
		}
	}()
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
	m = &Model{
		cfg: cfg, store: store, hidden: hidden, inter: cfg.IntermediateSize,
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
	if blockValues, _, quantized := quantBlockLayout(embW.DType); quantized && embW.Shape[1]%int64(blockValues) != 0 {
		return nil, fmt.Errorf("session: embedding shape %v, cols %d not multiple of %d for %s", []int64(embW.Shape), embW.Shape[1], blockValues, embW.DType)
	}
	if m.emb, err = matWeightFrom(embW); err != nil {
		return nil, fmt.Errorf("session: %w", err)
	}

	names := layerNames[0]
	for li := 0; li < cfg.NumHiddenLayers; li++ {
		var lw layerWeights
		steps := []struct {
			dstF  *[]float32
			dstM  *matWeight
			alias []string
			want  tensor.Shape
		}{
			{dstF: &lw.norm, alias: names.norm, want: tensor.Shape{int64(hidden)}},
			{dstM: &lw.q, alias: names.q, want: tensor.Shape{int64(hidden), int64(hidden)}},
			{dstM: &lw.k, alias: names.k, want: tensor.Shape{int64(kvHeads * m.headDim), int64(hidden)}},
			{dstM: &lw.v, alias: names.v, want: tensor.Shape{int64(kvHeads * m.headDim), int64(hidden)}},
			{dstM: &lw.o, alias: names.o, want: tensor.Shape{int64(hidden), int64(hidden)}},
			{dstF: &lw.ffnNorm, alias: names.ffnNorm, want: tensor.Shape{int64(hidden)}},
			{dstM: &lw.gate, alias: names.gate, want: tensor.Shape{int64(cfg.IntermediateSize), int64(hidden)}},
			{dstM: &lw.up, alias: names.up, want: tensor.Shape{int64(cfg.IntermediateSize), int64(hidden)}},
			{dstM: &lw.down, alias: names.down, want: tensor.Shape{int64(hidden), int64(cfg.IntermediateSize)}},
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
			if st.dstM != nil {
				if blockValues, _, quantized := quantBlockLayout(w.DType); quantized && w.Shape[1]%int64(blockValues) != 0 {
					return nil, fmt.Errorf("session: layer %d weight %q shape %v, cols %d not multiple of %d for %s", li, w.Name, []int64(w.Shape), w.Shape[1], blockValues, w.DType)
				}
				mw, err := matWeightFrom(w)
				if err != nil {
					return nil, fmt.Errorf("session: layer %d: %w", li, err)
				}
				*st.dstM = mw
			} else {
				f, err := weightToF32(w)
				if err != nil {
					return nil, fmt.Errorf("session: layer %d: %w", li, err)
				}
				*st.dstF = f
			}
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
	if m.finalNorm, err = weightToF32(fn); err != nil {
		return nil, fmt.Errorf("session: %w", err)
	}
	if w, ok := lookupOK(store, lmHeadNames); ok {
		want := tensor.Shape{int64(m.vocab), int64(hidden)}
		if !slices.Equal([]int64(w.Shape), []int64(want)) {
			return nil, fmt.Errorf("session: lm head shape %v, want %v", []int64(w.Shape), want)
		}
		if blockValues, _, quantized := quantBlockLayout(w.DType); quantized && w.Shape[1]%int64(blockValues) != 0 {
			return nil, fmt.Errorf("session: lm head shape %v, cols %d not multiple of %d for %s", []int64(w.Shape), w.Shape[1], blockValues, w.DType)
		}
		if m.lmHead, err = matWeightFrom(w); err != nil {
			return nil, fmt.Errorf("session: %w", err)
		}
	}
	prefaultStore(store)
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

// toF32 decodes an F32 weight once.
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
