package session

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"faust/internal/format"
	"faust/internal/format/hfconfig"
	"faust/internal/tensor"
)

type lfm3MemStore map[string]format.Weight

func (s lfm3MemStore) Names() []string {
	out := make([]string, 0, len(s))
	for n := range s {
		out = append(out, n)
	}
	return out
}
func (s lfm3MemStore) Weight(name string) (format.Weight, bool) { w, ok := s[name]; return w, ok }
func (s lfm3MemStore) Close() error                             { return nil }

func lfm3Bytes(xs []float32) []byte {
	b := make([]byte, 4*len(xs))
	for i, v := range xs {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func lfm3Gen(n int, seed float64) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(0.5 * math.Sin(float64(i)*1.31+seed))
	}
	return out
}

// tinyLFM3Store builds a 4-layer LFM3 (conv, conv, full_attention,
// sliding_attention) with tiny dims for prefill equivalence tests.
func tinyLFM3Store() lfm3MemStore {
	const hidden, heads, kv, hd, inter, vocab, layers, convL = 8, 2, 1, 4, 16, 8, 4, 3
	kvW := kv * hd
	types := []string{"conv", "conv", "full_attention", "sliding_attention"}
	store := lfm3MemStore{}
	put := func(name string, shape tensor.Shape, xs []float32) {
		store[name] = format.Weight{Name: name, DType: tensor.F32, Shape: shape, Data: lfm3Bytes(xs)}
	}
	put("token_embd.weight", tensor.Shape{hidden, vocab}, lfm3Gen(hidden*vocab, 0.3))
	put("output_norm.weight", tensor.Shape{hidden}, lfm3Gen(hidden, 0.4))
	seed := 1.0
	for li := 0; li < layers; li++ {
		p := fmt.Sprintf("blk.%d.", li)
		put(p+"attn_norm.weight", tensor.Shape{hidden}, lfm3Gen(hidden, seed))
		put(p+"ffn_norm.weight", tensor.Shape{hidden}, lfm3Gen(hidden, seed+0.1))
		put(p+"post_attention_norm.weight", tensor.Shape{hidden}, lfm3Gen(hidden, seed+0.2))
		put(p+"post_ffw_norm.weight", tensor.Shape{hidden}, lfm3Gen(hidden, seed+0.3))
		if types[li] == "conv" {
			put(p+"shortconv.conv.weight", tensor.Shape{convL, hidden}, lfm3Gen(hidden*convL, seed+1))
			put(p+"shortconv.in_proj.weight", tensor.Shape{hidden, 3 * hidden}, lfm3Gen(3*hidden*hidden, seed+2))
			put(p+"shortconv.out_proj.weight", tensor.Shape{hidden, hidden}, lfm3Gen(hidden*hidden, seed+3))
		} else {
			put(p+"attn_q.weight", tensor.Shape{hidden, heads * hd}, lfm3Gen(hidden*heads*hd, seed+1))
			put(p+"attn_k.weight", tensor.Shape{hidden, int64(kvW)}, lfm3Gen(hidden*kvW, seed+2))
			put(p+"attn_v.weight", tensor.Shape{hidden, int64(kvW)}, lfm3Gen(hidden*kvW, seed+3))
			put(p+"attn_output.weight", tensor.Shape{heads * hd, hidden}, lfm3Gen(hidden*heads*hd, seed+4))
			put(p+"attn_q_norm.weight", tensor.Shape{hd}, lfm3Gen(hd, seed+5))
			put(p+"attn_k_norm.weight", tensor.Shape{hd}, lfm3Gen(hd, seed+6))
			put(p+"attn_gate.weight", tensor.Shape{hidden, heads}, lfm3Gen(hidden*heads, seed+7))
		}
		put(p+"ffn_gate.weight", tensor.Shape{hidden, inter}, lfm3Gen(hidden*inter, seed+8))
		put(p+"ffn_up.weight", tensor.Shape{hidden, inter}, lfm3Gen(hidden*inter, seed+9))
		put(p+"ffn_down.weight", tensor.Shape{inter, hidden}, lfm3Gen(inter*hidden, seed+10))
		seed += 3.7
	}
	return store
}

func tinyLFM3Model(t testing.TB) *Model {
	t.Helper()
	tru := true
	cfg := &hfconfig.Config{
		ModelType: "lfm3", HiddenSize: 8, IntermediateSize: 16,
		NumHiddenLayers: 4, NumAttentionHeads: 2, NumKeyValueHeads: 1,
		RMSNormEps: 1e-5, HeadDim: 4, SlidingWindow: 4, ConvLCache: 3,
		LayerTypes:       []string{"conv", "conv", "full_attention", "sliding_attention"},
		UseSandwichNorm:  &tru,
		UseAttentionGate: &tru,
		EOS:              -1,
	}
	m, err := LoadModel(cfg, tinyLFM3Store())
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func assertCloseLogits(t *testing.T, stage string, a, b []float32) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("%s: len %d vs %d", stage, len(a), len(b))
	}
	for i := range a {
		if math.Abs(float64(a[i]-b[i])) > 1e-4 {
			t.Fatalf("%s: logits[%d] = %g vs %g", stage, i, a[i], b[i])
		}
	}
}

// TestLFM3BatchedPrefillMatchesSequential is the acceptance test for batched
// prefill: chunked matmul prefill must reproduce sequential stepping,
// including conv state and KV lengths, and stay in sync through decode.
func TestLFM3BatchedPrefillMatchesSequential(t *testing.T) {
	m := tinyLFM3Model(t)
	ids := make([]int, 70)
	for i := range ids {
		ids[i] = (i*3 + 1) % 8
	}
	ctx := context.Background()

	seq, err := NewSession(m, nil, Sampling{Temperature: 0}, 256)
	if err != nil {
		t.Fatal(err)
	}
	defer seq.Close()
	var seqLogits []float32
	for _, id := range ids {
		l, err := seq.step(id)
		if err != nil {
			t.Fatal(err)
		}
		seqLogits = append([]float32(nil), l...)
	}

	bat, err := NewSession(m, nil, Sampling{Temperature: 0}, 256)
	if err != nil {
		t.Fatal(err)
	}
	defer bat.Close()
	batLogits, err := bat.prefillLFM3(ctx, ids)
	if err != nil {
		t.Fatal(err)
	}
	assertCloseLogits(t, "prefill", seqLogits, batLogits)
	if seq.pos != bat.pos {
		t.Fatalf("pos %d vs %d", seq.pos, bat.pos)
	}
	for li := range m.layers {
		if seq.kv.Len(li) != bat.kv.Len(li) {
			t.Fatalf("layer %d kv len %d vs %d", li, seq.kv.Len(li), bat.kv.Len(li))
		}
		if m.layers[li].layerType == "conv" {
			a, b := seq.convStates[li], bat.convStates[li]
			if len(a) != len(b) {
				t.Fatalf("layer %d conv state len %d vs %d", li, len(a), len(b))
			}
			for i := range a {
				if math.Abs(float64(a[i]-b[i])) > 1e-5 {
					t.Fatalf("layer %d convState[%d] = %g vs %g", li, i, a[i], b[i])
				}
			}
		}
	}

	// Decode parity after batched prefill.
	for _, next := range []int{3, 4, 5} {
		la, err := seq.step(next)
		if err != nil {
			t.Fatal(err)
		}
		lb, err := bat.step(next)
		if err != nil {
			t.Fatal(err)
		}
		assertCloseLogits(t, fmt.Sprintf("decode after %d", next), la, lb)
	}
}

// TestLFM3GenerateIDsUsesBatchedPrefill checks the public path: greedy
func TestLFM3GenerateIDsUsesBatchedPrefill(t *testing.T) {
	m := tinyLFM3Model(t)
	run := func() []int {
		s, err := NewSession(m, nil, Sampling{Temperature: 0, Seed: 1}, 256)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		out, err := s.GenerateIDs(context.Background(), []int{1, 2, 3, 4, 5, 6, 7, 0, 1, 2}, 8, nil)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	a, b := run(), run()
	if len(a) == 0 {
		t.Fatal("no tokens generated")
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("nondeterministic greedy output: %v vs %v", a, b)
		}
	}
}
