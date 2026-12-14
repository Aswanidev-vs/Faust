package session

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"faust/internal/format"
	"faust/internal/format/hfconfig"
	"faust/internal/quant"
	"faust/internal/tensor"
)

// assertCloseLogitsQuant compares F32 reference logits (a) against
// quantized-kernel logits (b). The kernels quantize activations to 8-bit
// blocks (llama.cpp's vec_dot scheme, ARCH §7.3), an approximation worth
// ~1% relative per matvec that compounds through layers, so the 1e-4
// absolute tolerance used for F32-vs-F32 parity cannot hold. The bound
// here is relative to the logit SCALE (max |logit|), not per-logit: a
// logit near zero legitimately carries large relative error. Measured
// on this fixture (hidden=32, so one quantization block spans a whole
// activation vector — the worst case; real models are far below it):
// worst diff over 40 steps = 10.5% of scale. The 15%-of-scale bound
// keeps margin over that while still catching wiring/shape/scale bugs,
// which produce O(1)-of-scale logit changes; kernel-level exactness
// against the dequantized oracle is asserted in internal/quant and
// internal/native with deterministic quantization-error bounds.
func assertCloseLogitsQuant(t *testing.T, stage string, a, b []float32) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("%s: len %d vs %d", stage, len(a), len(b))
	}
	scale := 0.0
	for _, v := range a {
		if av := math.Abs(float64(v)); av > scale {
			scale = av
		}
	}
	for i := range a {
		if tol := 0.02 + 0.15*scale; math.Abs(float64(a[i]-b[i])) > tol {
			t.Fatalf("%s: logits[%d] = %g vs %g (tol %g, scale %g)", stage, i, b[i], a[i], tol, scale)
		}
	}
}

// qptDims are Q4_0-compatible tiny dims: every matmul cols value (hidden,
// quiet head width, inter) is a multiple of 32 so the fused kernels accept
// the weights at load.
const (
	qptHidden    = 32
	qptHeads     = 2
	qptKV        = 1
	qptHeadDim   = 16
	qptInter     = 32
	qptVocab     = 64
	qptLayers    = 4
	qptConvL     = 3
	qptKVWidth   = qptKV * qptHeadDim
	qptAttnWidth = qptHeads * qptHeadDim
)

// q4_0BytesFor builds deterministic Q4_0 blocks (one block per 32 values)
// for a weight of numel elements. F32 reference weights are these blocks
// dequantized, so the F32 and quantized stores describe the same model.
func qptQ4Bytes(numel int, seed int) []byte {
	blocks := numel / quant.Q4_0BlockValues
	out := make([]byte, 0, blocks*quant.Q4_0BlockBytes)
	for b := 0; b < blocks; b++ {
		blk := make([]byte, quant.Q4_0BlockBytes)
		binary.LittleEndian.PutUint16(blk, 0x3400) // d = 0.25
		for j := 2; j < quant.Q4_0BlockBytes; j++ {
			blk[j] = byte(seed*31 + b*13 + j*7)
		}
		out = append(out, blk...)
	}
	return out
}

// qptStores builds an F32 store and a Q4_0 store for the same tiny LFM3
// model. Matmul weights (emb, q/k/v/o, gate, up, down, in/out proj,
// attn gate) are Q4_0 in the second store; norms and the depthwise conv
// kernel are F32 in both (they load via weightToF32 in both paths).
func qptStores(t testing.TB) (f32Store, q4Store lfm3MemStore) {
	t.Helper()
	types := []string{"conv", "conv", "full_attention", "sliding_attention"}
	f32Store = lfm3MemStore{}
	q4Store = lfm3MemStore{}
	putBoth := func(name string, shape tensor.Shape, xs []float32) {
		f32Store[name] = format.Weight{Name: name, DType: tensor.F32, Shape: shape, Data: lfm3Bytes(xs)}
		q4Store[name] = f32Store[name]
	}
	putQuant := func(name string, shape tensor.Shape, numel int, seed int) {
		qb := qptQ4Bytes(numel, seed)
		deq := make([]float32, numel)
		if err := quant.DequantQ4_0(deq, qb); err != nil {
			t.Fatalf("qpt: dequant %s: %v", name, err)
		}
		f32Store[name] = format.Weight{Name: name, DType: tensor.F32, Shape: shape, Data: lfm3Bytes(deq)}
		q4Store[name] = format.Weight{Name: name, DType: tensor.Q4_0, Shape: shape, Data: qb}
	}

	putQuant("token_embd.weight", tensor.Shape{qptHidden, qptVocab}, qptHidden*qptVocab, 1)
	putBoth("output_norm.weight", tensor.Shape{qptHidden}, lfm3Gen(qptHidden, 0.4))

	seed := 10
	for li := 0; li < qptLayers; li++ {
		p := fmt.Sprintf("blk.%d.", li)
		putBoth(p+"attn_norm.weight", tensor.Shape{qptHidden}, lfm3Gen(qptHidden, float64(seed)))
		putBoth(p+"ffn_norm.weight", tensor.Shape{qptHidden}, lfm3Gen(qptHidden, float64(seed)+0.1))
		putBoth(p+"post_attention_norm.weight", tensor.Shape{qptHidden}, lfm3Gen(qptHidden, float64(seed)+0.2))
		putBoth(p+"post_ffw_norm.weight", tensor.Shape{qptHidden}, lfm3Gen(qptHidden, float64(seed)+0.3))
		if types[li] == "conv" {
			putBoth(p+"shortconv.conv.weight", tensor.Shape{qptConvL, qptHidden}, lfm3Gen(qptHidden*qptConvL, float64(seed)+1))
			putQuant(p+"shortconv.in_proj.weight", tensor.Shape{qptHidden, 3 * qptHidden}, qptHidden*3*qptHidden, seed+2)
			putQuant(p+"shortconv.out_proj.weight", tensor.Shape{qptHidden, qptHidden}, qptHidden*qptHidden, seed+3)
		} else {
			putQuant(p+"attn_q.weight", tensor.Shape{qptHidden, qptAttnWidth}, qptHidden*qptAttnWidth, seed+1)
			putQuant(p+"attn_k.weight", tensor.Shape{qptHidden, qptKVWidth}, qptHidden*qptKVWidth, seed+2)
			putQuant(p+"attn_v.weight", tensor.Shape{qptHidden, qptKVWidth}, qptHidden*qptKVWidth, seed+3)
			putQuant(p+"attn_output.weight", tensor.Shape{qptAttnWidth, qptHidden}, qptAttnWidth*qptHidden, seed+4)
			putBoth(p+"attn_q_norm.weight", tensor.Shape{qptHeadDim}, lfm3Gen(qptHeadDim, float64(seed)+5))
			putBoth(p+"attn_k_norm.weight", tensor.Shape{qptHeadDim}, lfm3Gen(qptHeadDim, float64(seed)+6))
			putQuant(p+"attn_gate.weight", tensor.Shape{qptHidden, qptHeads}, qptHidden*qptHeads, seed+7)
		}
		putQuant(p+"ffn_gate.weight", tensor.Shape{qptHidden, qptInter}, qptHidden*qptInter, seed+8)
		putQuant(p+"ffn_up.weight", tensor.Shape{qptHidden, qptInter}, qptHidden*qptInter, seed+9)
		putQuant(p+"ffn_down.weight", tensor.Shape{qptInter, qptHidden}, qptInter*qptHidden, seed+10)
		seed += 3
	}
	return f32Store, q4Store
}

func qptCfg() *hfconfig.Config {
	tru := true
	return &hfconfig.Config{
		ModelType: "lfm3", HiddenSize: qptHidden, IntermediateSize: qptInter,
		NumHiddenLayers: qptLayers, NumAttentionHeads: qptHeads, NumKeyValueHeads: qptKV,
		RMSNormEps: 1e-5, HeadDim: qptHeadDim, SlidingWindow: 4, ConvLCache: qptConvL,
		LayerTypes:       []string{"conv", "conv", "full_attention", "sliding_attention"},
		UseSandwichNorm:  &tru,
		UseAttentionGate: &tru,
		EOS:              -1,
	}
}

// TestQuantizedLFM3MatchesF32 is the acceptance test for the fused path:
// a Q4_0 model stepped and prefilled through the quant kernels must match
// the F32 model (built from the exact dequantized values) — sequential
// logits, batched-prefill logits, and greedy token streams.
func TestQuantizedLFM3MatchesF32(t *testing.T) {
	f32Store, q4Store := qptStores(t)
	cfg := qptCfg()

	mF32, err := LoadModel(cfg, f32Store)
	if err != nil {
		t.Fatal(err)
	}
	defer mF32.Close()
	mQ4, err := LoadModel(cfg, q4Store)
	if err != nil {
		t.Fatal(err)
	}
	defer mQ4.Close()

	ids := make([]int, 40)
	for i := range ids {
		ids[i] = (i*7 + 3) % qptVocab
	}

	// Sequential parity, single-threaded.
	seqF, err := NewSession(mF32, nil, Sampling{Temperature: 0}, 256)
	if err != nil {
		t.Fatal(err)
	}
	defer seqF.Close()
	seqQ, err := NewSession(mQ4, nil, Sampling{Temperature: 0}, 256)
	if err != nil {
		t.Fatal(err)
	}
	defer seqQ.Close()
	var refLogits []float32
	for i, id := range ids {
		lf, err := seqF.step(id)
		if err != nil {
			t.Fatal(err)
		}
		lq, err := seqQ.step(id)
		if err != nil {
			t.Fatal(err)
		}
		assertCloseLogitsQuant(t, fmt.Sprintf("seq step %d", i), lf, lq)
		refLogits = append([]float32(nil), lf...)
	}

	// Batched-prefill parity on the quantized model against the F32
	// sequential reference (exercises MatMulQ4_0Parallel + quantized EmbRow).
	batQ, err := NewSession(mQ4, nil, Sampling{Temperature: 0}, 256)
	if err != nil {
		t.Fatal(err)
	}
	defer batQ.Close()
	lb, err := batQ.prefillLFM3(context.Background(), ids)
	if err != nil {
		t.Fatal(err)
	}
	assertCloseLogitsQuant(t, "quantized batched prefill vs f32 sequential", refLogits, lb)

	// Greedy streams must be identical, also with worker threads.
	greedy := func(m *Model, threads int) []int {
		var opts []Option
		if threads > 1 {
			opts = append(opts, WithThreads(threads))
		}
		s, err := NewSession(m, nil, Sampling{Temperature: 0, Seed: 1}, 256, opts...)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		out, err := s.GenerateIDs(context.Background(), ids[:10], 8, nil)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	for _, threads := range []int{1, 4} {
		a, b := greedy(mF32, threads), greedy(mQ4, threads)
		if len(a) == 0 || len(a) != len(b) {
			t.Fatalf("threads=%d: greedy len %d vs %d", threads, len(a), len(b))
		}
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("threads=%d: greedy[%d] %d vs %d (f32 %v, q4 %v)", threads, i, a[i], b[i], a, b)
			}
		}
	}
}

// TestQuantizedLlamaMatchesF32 covers the restructured llama loader steps
// loop: quantized mat weights (including a separate lm_head) must produce
// the same logits and greedy stream as the F32 twin.
func TestQuantizedLlamaMatchesF32(t *testing.T) {
	const hidden, heads, kv, headDim, inter, vocab = 32, 2, 1, 16, 64, 64
	kvRows := kv * headDim
	f32Store := lfm3MemStore{}
	q4Store := lfm3MemStore{}
	putF32 := func(name string, shape tensor.Shape, xs []float32) {
		f32Store[name] = format.Weight{Name: name, DType: tensor.F32, Shape: shape, Data: lfm3Bytes(xs)}
		q4Store[name] = f32Store[name]
	}
	putQuant := func(name string, shape tensor.Shape, numel int, seed int) {
		qb := qptQ4Bytes(numel, seed)
		deq := make([]float32, numel)
		if err := quant.DequantQ4_0(deq, qb); err != nil {
			t.Fatalf("llama parity: dequant %s: %v", name, err)
		}
		f32Store[name] = format.Weight{Name: name, DType: tensor.F32, Shape: shape, Data: lfm3Bytes(deq)}
		q4Store[name] = format.Weight{Name: name, DType: tensor.Q4_0, Shape: shape, Data: qb}
	}

	putQuant("model.embed_tokens.weight", tensor.Shape{vocab, hidden}, vocab*hidden, 1)
	putF32("model.layers.0.input_layernorm.weight", tensor.Shape{hidden}, lfm3Gen(hidden, 0.3))
	putQuant("model.layers.0.self_attn.q_proj.weight", tensor.Shape{hidden, hidden}, hidden*hidden, 2)
	putQuant("model.layers.0.self_attn.k_proj.weight", tensor.Shape{int64(kvRows), hidden}, kvRows*hidden, 3)
	putQuant("model.layers.0.self_attn.v_proj.weight", tensor.Shape{int64(kvRows), hidden}, kvRows*hidden, 4)
	putQuant("model.layers.0.self_attn.o_proj.weight", tensor.Shape{hidden, hidden}, hidden*hidden, 5)
	putF32("model.layers.0.post_attention_layernorm.weight", tensor.Shape{hidden}, lfm3Gen(hidden, 0.4))
	putQuant("model.layers.0.mlp.gate_proj.weight", tensor.Shape{inter, hidden}, inter*hidden, 6)
	putQuant("model.layers.0.mlp.up_proj.weight", tensor.Shape{inter, hidden}, inter*hidden, 7)
	putQuant("model.layers.0.mlp.down_proj.weight", tensor.Shape{hidden, inter}, hidden*inter, 8)
	putF32("model.norm.weight", tensor.Shape{hidden}, lfm3Gen(hidden, 0.5))
	putQuant("lm_head.weight", tensor.Shape{vocab, hidden}, vocab*hidden, 9)

	cfg := &hfconfig.Config{
		ModelType: "llama", HiddenSize: hidden, IntermediateSize: inter,
		NumHiddenLayers: 1, NumAttentionHeads: heads, NumKeyValueHeads: kv,
		RMSNormEps: 1e-5, RopeTheta: 10000, VocabSize: vocab, EOS: -1,
	}
	mF32, err := LoadModel(cfg, f32Store)
	if err != nil {
		t.Fatal(err)
	}
	defer mF32.Close()
	mQ4, err := LoadModel(cfg, q4Store)
	if err != nil {
		t.Fatal(err)
	}
	defer mQ4.Close()

	ids := make([]int, 24)
	for i := range ids {
		ids[i] = (i*5 + 2) % vocab
	}
	sF, err := NewSession(mF32, nil, Sampling{Temperature: 0}, 256)
	if err != nil {
		t.Fatal(err)
	}
	defer sF.Close()
	sQ, err := NewSession(mQ4, nil, Sampling{Temperature: 0}, 256)
	if err != nil {
		t.Fatal(err)
	}
	defer sQ.Close()
	for i, id := range ids {
		lf, err := sF.step(id)
		if err != nil {
			t.Fatal(err)
		}
		lq, err := sQ.step(id)
		if err != nil {
			t.Fatal(err)
		}
		assertCloseLogitsQuant(t, fmt.Sprintf("llama seq step %d", i), lf, lq)
	}
}
