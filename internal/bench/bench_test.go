package bench_test

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"testing"

	"faust"
	"faust/internal/bench"
	"faust/internal/format/fixture"
	"github.com/abrander/gguf"
)

const (
	hidden = 4
	heads  = 2
	inter  = 8
	vocab  = 5
)

func gen(n int, seed float64) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(0.6 * math.Sin(float64(i)*1.37+seed))
	}
	return out
}

func tinyModel(t *testing.T) *faust.Model {
	t.Helper()
	md := gguf.Metadata{}
	md.Set("general.architecture", "llama")
	md.Set[uint32]("llama.embedding_length", hidden)
	md.Set[uint32]("llama.block_count", 1)
	md.Set[uint32]("llama.attention.head_count", heads)
	md.Set[uint32]("llama.attention.head_count_kv", 1)
	md.Set[uint32]("llama.feed_forward_length", inter)
	md.SetArray("tokenizer.ggml.tokens", []string{"a", "b", "ab", "c", "</s>"})
	md.SetArray("tokenizer.ggml.merges", []string{"a b"})
	md.Set[uint32]("tokenizer.ggml.eos_token_id", 4)
	ws := []fixture.W{
		{Name: "token_embd.weight", Shape: []int64{vocab, hidden}, Data: gen(vocab*hidden, 0.3)},
		{Name: "blk.0.attn_norm.weight", Shape: []int64{hidden}, Data: []float32{1, 0.8, 1.2, 0.9}},
		{Name: "blk.0.attn_q.weight", Shape: []int64{hidden, hidden}, Data: gen(hidden*hidden, 1.1)},
		{Name: "blk.0.attn_k.weight", Shape: []int64{2, hidden}, Data: gen(2*hidden, 2.2)},
		{Name: "blk.0.attn_v.weight", Shape: []int64{2, hidden}, Data: gen(2*hidden, 3.3)},
		{Name: "blk.0.attn_output.weight", Shape: []int64{hidden, hidden}, Data: gen(hidden*hidden, 4.4)},
		{Name: "blk.0.ffn_norm.weight", Shape: []int64{hidden}, Data: []float32{0.9, 1.1, 1, 1.3}},
		{Name: "blk.0.ffn_gate.weight", Shape: []int64{inter, hidden}, Data: gen(inter*hidden, 5.5)},
		{Name: "blk.0.ffn_up.weight", Shape: []int64{inter, hidden}, Data: gen(inter*hidden, 6.6)},
		{Name: "blk.0.ffn_down.weight", Shape: []int64{hidden, inter}, Data: gen(hidden*inter, 7.7)},
		{Name: "output_norm.weight", Shape: []int64{hidden}, Data: []float32{1, 1, 0.7, 1.4}},
		{Name: "output.weight", Shape: []int64{vocab, hidden}, Data: gen(vocab*hidden, 8.8)},
	}
	path := t.TempDir() + "/tiny.gguf"
	if err := fixture.GGUFMeta(path, md, ws); err != nil {
		t.Fatal(err)
	}
	eng, err := faust.Open()
	if err != nil {
		t.Fatal(err)
	}
	m, err := eng.LoadModel(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

func TestRunEmitsArchivableJSON(t *testing.T) {
	m := tinyModel(t)
	// Enough tokens that the run spans several clock ticks even on a tiny
	// model: sub-tick runs are deliberately reported as unmeasurable.
	res, err := bench.Run(context.Background(), m, bench.Case{Name: "B11", Prompt: "ab", MaxNew: 64}, 2, 12.5)
	if err != nil {
		t.Fatal(err)
	}
	if res.Bench != "B11" || res.Reps != 2 || !res.Median {
		t.Fatalf("result header = %+v", res)
	}
	if res.Machine.OS == "" || res.Machine.Go == "" {
		t.Fatalf("machine profile incomplete: %+v", res.Machine)
	}
	// GenTokPerS is 0 when every rep finished inside one clock tick; both are
	// honest outcomes, so only the always-measured fields are asserted.
	if res.Results.LoadMS != 12.5 || res.Results.GenTokPerS < 0 || res.Results.TTFTMS < 0 {
		t.Fatalf("metrics = %+v", res.Results)
	}
	doc, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("result is not JSON-encodable: %v", err)
	}
	var back bench.Result
	if err := json.Unmarshal(doc, &back); err != nil || back.Bench != "B11" {
		t.Fatalf("roundtrip: %v %+v", err, back)
	}
	_ = binary.LittleEndian
}
