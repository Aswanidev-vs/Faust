package opt

import (
	"slices"
	"testing"

	"faust/internal/ir"
	"faust/internal/tensor"
)

func TestShapePropagateMatVec(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "w", DT: tensor.F32, Shape: tensor.Shape{4, 2}},
			{Name: "x", DT: tensor.F32, Shape: tensor.Shape{2}},
			{Name: "y", DT: tensor.F32},
		},
		Nodes:   []ir.Node{{Op: ir.OpMatVec, Inputs: []int{0, 1}, Output: 2}},
		Inputs:  []int{0, 1},
		Outputs: []int{2},
	}
	if err := ShapePropagate(g); err != nil {
		t.Fatalf("ShapePropagate() = %v", err)
	}
	if want := (tensor.Shape{4}); !slices.Equal(g.Values[2].Shape, want) {
		t.Fatalf("y.Shape = %v, want %v", g.Values[2].Shape, want)
	}
}

func TestShapePropagateMatMul(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "a", DT: tensor.F32, Shape: tensor.Shape{3, 5}},
			{Name: "b", DT: tensor.F32, Shape: tensor.Shape{5, 7}},
			{Name: "c", DT: tensor.F32},
		},
		Nodes:   []ir.Node{{Op: ir.OpMatMul, Inputs: []int{0, 1}, Output: 2}},
		Inputs:  []int{0, 1},
		Outputs: []int{2},
	}
	if err := ShapePropagate(g); err != nil {
		t.Fatalf("ShapePropagate() = %v", err)
	}
	if want := (tensor.Shape{3, 7}); !slices.Equal(g.Values[2].Shape, want) {
		t.Fatalf("c.Shape = %v, want %v", g.Values[2].Shape, want)
	}
}

func TestShapePropagateChain(t *testing.T) {
	// MatMul [2,3]x[3,4] -> [2,4]; Softmax keeps it; Mul with itself keeps it.
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "a", DT: tensor.F32, Shape: tensor.Shape{2, 3}},
			{Name: "b", DT: tensor.F32, Shape: tensor.Shape{3, 4}},
			{Name: "mm", DT: tensor.F32},
			{Name: "sm", DT: tensor.F32},
			{Name: "out", DT: tensor.F32},
		},
		Nodes: []ir.Node{
			{Op: ir.OpMatMul, Inputs: []int{0, 1}, Output: 2},
			{Op: ir.OpSoftmax, Inputs: []int{2}, Output: 3, Attrs: map[string]any{"axis": -1}},
			{Op: ir.OpMul, Inputs: []int{3, 3}, Output: 4},
		},
		Inputs:  []int{0, 1},
		Outputs: []int{4},
	}
	if err := ShapePropagate(g); err != nil {
		t.Fatalf("ShapePropagate() = %v", err)
	}
	want := tensor.Shape{2, 4}
	for _, i := range []int{2, 3, 4} {
		if !slices.Equal(g.Values[i].Shape, want) {
			t.Errorf("Values[%d].Shape = %v, want %v", i, g.Values[i].Shape, want)
		}
	}
}

func TestShapePropagateUnaryAndExtraInputs(t *testing.T) {
	// RMSNorm(x, scale) and RoPE(x, cos, sin) both take their shape from x.
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "x", DT: tensor.F32, Shape: tensor.Shape{2, 4}},
			{Name: "scale", DT: tensor.F32, Shape: tensor.Shape{4}},
			{Name: "normed", DT: tensor.F32},
			{Name: "cos", DT: tensor.F32, Shape: tensor.Shape{2, 4}},
			{Name: "sin", DT: tensor.F32, Shape: tensor.Shape{2, 4}},
			{Name: "rope", DT: tensor.F32},
			{Name: "silu", DT: tensor.F32},
			{Name: "gelu", DT: tensor.F32},
			{Name: "ln", DT: tensor.F32},
		},
		Nodes: []ir.Node{
			{Op: ir.OpRMSNorm, Inputs: []int{0, 1}, Output: 2},
			{Op: ir.OpRoPE, Inputs: []int{2, 3, 4}, Output: 5},
			{Op: ir.OpSiLU, Inputs: []int{5}, Output: 6},
			{Op: ir.OpGELU, Inputs: []int{6}, Output: 7},
			{Op: ir.OpLayerNorm, Inputs: []int{7}, Output: 8},
		},
		Inputs:  []int{0, 1, 3, 4},
		Outputs: []int{8},
	}
	if err := ShapePropagate(g); err != nil {
		t.Fatalf("ShapePropagate() = %v", err)
	}
	want := tensor.Shape{2, 4}
	for _, i := range []int{2, 5, 6, 7, 8} {
		if !slices.Equal(g.Values[i].Shape, want) {
			t.Errorf("Values[%d].Shape = %v, want %v", i, g.Values[i].Shape, want)
		}
	}
	// The input shape must not alias the propagated shapes.
	g.Values[8].Shape[0] = 99
	if g.Values[0].Shape[0] != 2 {
		t.Fatalf("propagated shape aliases input shape: x = %v", g.Values[0].Shape)
	}
}

func TestShapePropagateErrors(t *testing.T) {
	tests := []struct {
		name string
		g    *ir.Graph
	}{
		{"unknown op", &ir.Graph{
			Values: []ir.Value{{Shape: tensor.Shape{2}}, {Shape: tensor.Shape{2}}},
			Nodes:  []ir.Node{{Op: ir.OpID("Bogus"), Inputs: []int{0}, Output: 1}},
			Inputs: []int{0}, Outputs: []int{1},
		}},
		{"unknown input shape", &ir.Graph{
			Values: []ir.Value{{Name: "x"}, {Name: "y"}},
			Nodes:  []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1}},
			Inputs: []int{0}, Outputs: []int{1},
		}},
		{"matvec inner mismatch", &ir.Graph{
			Values: []ir.Value{{Shape: tensor.Shape{4, 2}}, {Shape: tensor.Shape{3}}, {}},
			Nodes:  []ir.Node{{Op: ir.OpMatVec, Inputs: []int{0, 1}, Output: 2}},
			Inputs: []int{0, 1}, Outputs: []int{2},
		}},
		{"matvec weight rank", &ir.Graph{
			Values: []ir.Value{{Shape: tensor.Shape{2}}, {Shape: tensor.Shape{2}}, {}},
			Nodes:  []ir.Node{{Op: ir.OpMatVec, Inputs: []int{0, 1}, Output: 2}},
			Inputs: []int{0, 1}, Outputs: []int{2},
		}},
		{"matvec one input", &ir.Graph{
			Values: []ir.Value{{Shape: tensor.Shape{2}}, {}},
			Nodes:  []ir.Node{{Op: ir.OpMatVec, Inputs: []int{0}, Output: 1}},
			Inputs: []int{0}, Outputs: []int{1},
		}},
		{"matmul rank", &ir.Graph{
			Values: []ir.Value{{Shape: tensor.Shape{2}}, {Shape: tensor.Shape{2}}, {}},
			Nodes:  []ir.Node{{Op: ir.OpMatMul, Inputs: []int{0, 1}, Output: 2}},
			Inputs: []int{0, 1}, Outputs: []int{2},
		}},
		{"matmul inner mismatch", &ir.Graph{
			Values: []ir.Value{{Shape: tensor.Shape{2, 3}}, {Shape: tensor.Shape{4, 5}}, {}},
			Nodes:  []ir.Node{{Op: ir.OpMatMul, Inputs: []int{0, 1}, Output: 2}},
			Inputs: []int{0, 1}, Outputs: []int{2},
		}},
		{"add mismatched shapes", &ir.Graph{
			Values: []ir.Value{{Shape: tensor.Shape{2, 3}}, {Shape: tensor.Shape{3}}, {}},
			Nodes:  []ir.Node{{Op: ir.OpAdd, Inputs: []int{0, 1}, Output: 2}},
			Inputs: []int{0, 1}, Outputs: []int{2},
		}},
		{"invalid graph", &ir.Graph{
			Values: []ir.Value{{Shape: tensor.Shape{2}}},
			Nodes:  []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 5}},
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := ShapePropagate(tt.g); err == nil {
				t.Fatal("ShapePropagate() = nil, want error")
			}
		})
	}
	if err := ShapePropagate(nil); err == nil {
		t.Fatal("ShapePropagate(nil) = nil, want error")
	}
}

func TestShapePropagateScalar(t *testing.T) {
	// Empty non-nil shape is a scalar, not unknown.
	g := &ir.Graph{
		Values: []ir.Value{
			{DT: tensor.F32, Shape: tensor.Shape{}},
			{DT: tensor.F32},
		},
		Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1}},
		Inputs:  []int{0},
		Outputs: []int{1},
	}
	if err := ShapePropagate(g); err != nil {
		t.Fatalf("ShapePropagate() = %v", err)
	}
	if g.Values[1].Shape == nil || len(g.Values[1].Shape) != 0 {
		t.Fatalf("scalar shape = %#v, want non-nil empty", g.Values[1].Shape)
	}
}
