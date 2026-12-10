// Package llama adapts Llama-class weights into Faust IR (ARCHITECTURE.md §11.1).
//
// Phase 2 scope: the layer-0 attention entry path (input norm, Q projection,
// SiLU activation) as a CPU-runnable graph over the Phase 1 kernel set. The
// full transformer (attention, KV cache, MLP, LM head) is Phase 3; the shape of
// this function stays: weights + config in, validated IR out.
package llama

import (
	"fmt"

	"faust/internal/format"
	"faust/internal/format/hfconfig"
	"faust/internal/ir"
	"faust/internal/tensor"
)

// Canonical Hugging Face names and their GGUF aliases for the layer-0
// tensors this adapter consumes. GGUF files name every tensor with the
// short `blk.N.*` form, so both spellings must resolve to the same value.
var (
	normNames = []string{"model.layers.0.input_layernorm.weight", "blk.0.attn_norm.weight"}
	qNames    = []string{"model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight"}
)

// Build returns the layer-0 IR graph: RMSNorm(x, norm) → MatVec(q, ·) → SiLU.
//
// Graph inputs (in order): x [hidden], norm [hidden], q [hidden, hidden].
// Graph output: the SiLU activation [hidden]. All weights must be F32: the
// Phase 1 executor runs F32 values only, and a quantized weight is a Phase 4
// kernel decision, not something this adapter may silently dequantize.
func Build(cfg *hfconfig.Config, store format.Store) (*ir.Graph, error) {
	if cfg == nil {
		return nil, fmt.Errorf("llama: nil config")
	}
	if store == nil {
		return nil, fmt.Errorf("llama: nil weight store")
	}
	hidden := cfg.HiddenSize
	if hidden <= 0 {
		return nil, fmt.Errorf("llama: hidden size %d must be positive", hidden)
	}
	norm, err := lookup(store, normNames)
	if err != nil {
		return nil, err
	}
	qw, err := lookup(store, qNames)
	if err != nil {
		return nil, err
	}
	vec := tensor.Shape{int64(hidden)}
	mat := tensor.Shape{int64(hidden), int64(hidden)}
	if !sameShape(norm.Shape, vec) {
		return nil, fmt.Errorf("llama: %s shape %v, want %v", norm.Name, []int64(norm.Shape), vec)
	}
	if !sameShape(qw.Shape, mat) {
		return nil, fmt.Errorf("llama: %s shape %v, want %v", qw.Name, []int64(qw.Shape), mat)
	}
	for _, w := range []format.Weight{norm, qw} {
		if w.DType != tensor.F32 {
			return nil, fmt.Errorf("llama: weight %q dtype %s, want F32 (quantized weights need the Phase 4 kernels)", w.Name, w.DType)
		}
	}

	// Values: 0 x, 1 norm, 2 q weights, 3 h, 4 q, 5 a. Weight values carry the
	// canonical HF name so IR is identical whichever container it came from.
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "x", DT: tensor.F32, Shape: vec},
			{Name: normNames[0], DT: norm.DType, Shape: cloneShape(norm.Shape)},
			{Name: qNames[0], DT: qw.DType, Shape: cloneShape(qw.Shape)},
			{Name: "h", DT: tensor.F32},
			{Name: "q", DT: tensor.F32},
			{Name: "a", DT: tensor.F32},
		},
		Nodes: []ir.Node{
			{Op: ir.OpRMSNorm, Inputs: []int{0, 1}, Output: 3, Attrs: map[string]any{"eps": cfg.RMSNormEps}},
			{Op: ir.OpMatVec, Inputs: []int{2, 3}, Output: 4},
			{Op: ir.OpSiLU, Inputs: []int{4}, Output: 5},
		},
		Inputs:  []int{0, 1, 2},
		Outputs: []int{5},
	}
	if err := g.Validate(); err != nil {
		return nil, fmt.Errorf("llama: built invalid graph: %w", err)
	}
	return g, nil
}

// lookup returns the first weight found under any of names, trying the
// canonical HF spelling before the GGUF alias.
func lookup(store format.Store, names []string) (format.Weight, error) {
	for _, n := range names {
		if w, ok := store.Weight(n); ok {
			return w, nil
		}
	}
	return format.Weight{}, fmt.Errorf("llama: weight not found (tried %v)", names)
}

func sameShape(a, b tensor.Shape) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// cloneShape gives the graph its own backing array: stores hand out copies,
// but the graph outlives them and must not alias their internals.
func cloneShape(s tensor.Shape) tensor.Shape {
	out := make(tensor.Shape, len(s))
	copy(out, s)
	return out
}
