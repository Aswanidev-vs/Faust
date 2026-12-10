package llama_test

import (
	"math"
	"path/filepath"
	"reflect"
	"testing"

	"faust/internal/format/fixture"
	"faust/internal/format/ggufx"
	"faust/internal/format/hfconfig"
	"faust/internal/format/safetensors"
	"faust/internal/kern"
	"faust/models/llama"
)

const hidden = 4

// weights returns the same logical tensors under canonical HF names; GGUF
// aliases are produced separately because the two containers name them
// differently.
func hfWeights() []fixture.W {
	norm := []float32{1, 0.5, 2, -1}
	q := []float32{
		0.5, 1, -1, 2,
		1, 0, 2, -0.5,
		-1, 1.5, 0.25, 1,
		2, -2, 1, 0.75,
	}
	return []fixture.W{
		{Name: "model.layers.0.input_layernorm.weight", Shape: []int64{hidden}, Data: norm},
		{Name: "model.layers.0.self_attn.q_proj.weight", Shape: []int64{hidden, hidden}, Data: q},
	}
}

func ggufWeights() []fixture.W {
	hf := hfWeights()
	return []fixture.W{
		{Name: "blk.0.attn_norm.weight", Shape: hf[0].Shape, Data: hf[0].Data},
		{Name: "blk.0.attn_q.weight", Shape: hf[1].Shape, Data: hf[1].Data},
	}
}

func tinyConfig(t *testing.T) *hfconfig.Config {
	t.Helper()
	cfg, err := hfconfig.Load(fixture.Config(hidden, 1, 2, 32))
	if err != nil {
		t.Fatalf("hfconfig.Load: %v", err)
	}
	return cfg
}

func TestBuildIdenticalIRFromGGUFAndSafetensors(t *testing.T) {
	cfg := tinyConfig(t)

	ggufPath := filepath.Join(t.TempDir(), "tiny.gguf")
	if err := fixture.GGUF(ggufPath, "llama", ggufWeights()); err != nil {
		t.Fatalf("fixture.GGUF: %v", err)
	}
	ggufModel, err := ggufx.Open(ggufPath, ggufx.Limits{})
	if err != nil {
		t.Fatalf("ggufx.Open: %v", err)
	}
	defer ggufModel.Close()

	index, shards := fixture.IndexAndShards(hfWeights(), 2)
	stFile, err := safetensors.OpenIndex(index, shards)
	if err != nil {
		t.Fatalf("safetensors.OpenIndex: %v", err)
	}

	gGGUF, err := llama.Build(cfg, ggufModel)
	if err != nil {
		t.Fatalf("Build(gguf): %v", err)
	}
	gST, err := llama.Build(cfg, stFile)
	if err != nil {
		t.Fatalf("Build(safetensors): %v", err)
	}
	if !reflect.DeepEqual(gGGUF, gST) {
		t.Fatalf("IR differs by container:\nGGUF: %+v\nST:   %+v", gGGUF, gST)
	}
}

func TestBuildRunsAgainstHandOracle(t *testing.T) {
	cfg := tinyConfig(t)
	_, shards := fixture.IndexAndShards(hfWeights(), 2)
	index, _ := fixture.IndexAndShards(hfWeights(), 2)
	stFile, err := safetensors.OpenIndex(index, shards)
	if err != nil {
		t.Fatalf("safetensors.OpenIndex: %v", err)
	}
	g, err := llama.Build(cfg, stFile)
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	ex, err := kern.New(g)
	if err != nil {
		t.Fatalf("kern.New: %v", err)
	}
	norm := hfWeights()[0].Data
	q := hfWeights()[1].Data
	x := []float32{0.1, -0.2, 0.3, 0.5}
	out, err := ex.Run([][]float32{x, norm, q})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(out) != 1 || len(out[0]) != hidden {
		t.Fatalf("output = %v", out)
	}

	// Oracle in float64: rms = sqrt(mean(x²)+eps); h = x/rms*norm;
	// qv = Q·h; a = qv·sigmoid(qv).
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	rms := math.Sqrt(ss/hidden + cfg.RMSNormEps)
	h := make([]float64, hidden)
	for i := range h {
		h[i] = float64(x[i]) / rms * float64(norm[i])
	}
	for i := 0; i < hidden; i++ {
		var qv float64
		for j := 0; j < hidden; j++ {
			qv += float64(q[i*hidden+j]) * h[j]
		}
		want := qv / (1 + math.Exp(-qv))
		if diff := math.Abs(float64(out[0][i]) - want); diff > 1e-4 {
			t.Errorf("out[%d] = %g, want %g (diff %g)", i, out[0][i], want, diff)
		}
	}

	inputs := [][]float32{x, norm, q}
	if allocs := testing.AllocsPerRun(100, func() { _, _ = ex.Run(inputs) }); allocs != 0 {
		t.Errorf("Run allocs/op = %g, want 0", allocs)
	}
}

func TestBuildErrors(t *testing.T) {
	cfg := tinyConfig(t)

	_, shards := fixture.IndexAndShards(nil, 1)
	index := []byte(`{"weight_map":{}}`)
	if _, err := safetensors.OpenIndex(index, shards); err == nil {
		t.Fatal("OpenIndex accepted an empty weight_map")
	}

	if _, err := llama.Build(nil, nil); err == nil {
		t.Fatal("Build(nil, nil) = nil, want error")
	}

	// Wrong hidden size: norm tensor is length 4 but config says 8.
	big, err := hfconfig.Load(fixture.Config(8, 1, 2, 32))
	if err != nil {
		t.Fatal(err)
	}
	index2, shards2 := fixture.IndexAndShards(hfWeights(), 1)
	st2, err := safetensors.OpenIndex(index2, shards2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := llama.Build(big, st2); err == nil {
		t.Fatal("Build accepted mismatched shapes")
	}

	// Missing weight.
	partial := []fixture.W{{Name: "model.layers.0.input_layernorm.weight", Shape: []int64{hidden}, Data: make([]float32, hidden)}}
	index3, shards3 := fixture.IndexAndShards(partial, 1)
	st3, err := safetensors.OpenIndex(index3, shards3)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := llama.Build(cfg, st3); err == nil {
		t.Fatal("Build accepted a missing weight")
	}
}
