package ir

import (
	"testing"

	"faust/internal/tensor"
)

// validGraph is the canonical small graph used by the Validate tests:
//
//	0 x   (input)
//	1 y   (input)
//	2 sum = Add(x, y)
//	3 out = SiLU(sum)  (graph output)
func validGraph() *Graph {
	return &Graph{
		Values: []Value{
			{Name: "x", DT: tensor.F32, Shape: tensor.Shape{2, 3}},
			{Name: "y", DT: tensor.F32, Shape: tensor.Shape{2, 3}},
			{Name: "sum", DT: tensor.F32, Shape: tensor.Shape{2, 3}},
			{Name: "out", DT: tensor.F32, Shape: tensor.Shape{2, 3}},
		},
		Nodes: []Node{
			{Op: OpAdd, Inputs: []int{0, 1}, Output: 2},
			{Op: OpSiLU, Inputs: []int{2}, Output: 3},
		},
		Inputs:  []int{0, 1},
		Outputs: []int{3},
	}
}

func TestValidateOK(t *testing.T) {
	if err := validGraph().Validate(); err != nil {
		t.Fatalf("Validate() = %v, want nil", err)
	}
	if err := (&Graph{}).Validate(); err != nil {
		t.Fatalf("empty graph Validate() = %v, want nil", err)
	}
	// Node with no inputs (a constant-like op) and an output that is also a
	// graph output.
	g := &Graph{
		Values:  []Value{{Name: "c"}},
		Nodes:   []Node{{Op: OpGELU, Output: 0}},
		Outputs: []int{0},
	}
	if err := g.Validate(); err != nil {
		t.Fatalf("constant graph Validate() = %v, want nil", err)
	}
}

func TestValidateBad(t *testing.T) {
	tests := []struct {
		name string
		mut  func(g *Graph)
	}{
		{"forward reference", func(g *Graph) {
			g.Nodes[0].Inputs = []int{0, 3}
		}},
		{"self reference", func(g *Graph) {
			g.Nodes[0].Inputs = []int{0, 2}
		}},
		{"input out of range", func(g *Graph) {
			g.Nodes[0].Inputs = []int{0, 99}
		}},
		{"negative input", func(g *Graph) {
			g.Nodes[0].Inputs = []int{-1}
		}},
		{"output out of range", func(g *Graph) {
			g.Nodes[1].Output = 42
		}},
		{"duplicate node output", func(g *Graph) {
			g.Nodes[1].Output = 2
		}},
		{"output shadows input", func(g *Graph) {
			g.Nodes[1].Output = 0
		}},
		{"undefined graph output", func(g *Graph) {
			g.Values = append(g.Values, Value{Name: "orphan", DT: tensor.F32, Shape: tensor.Shape{1}})
			g.Outputs = []int{len(g.Values) - 1}
		}},
		{"graph output out of range", func(g *Graph) {
			g.Outputs = []int{99}
		}},
		{"graph input out of range", func(g *Graph) {
			g.Inputs = []int{0, 42}
		}},
		{"duplicate graph input", func(g *Graph) {
			g.Inputs = []int{0, 0}
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := validGraph()
			tt.mut(g)
			if err := g.Validate(); err == nil {
				t.Fatal("Validate() = nil, want error")
			}
		})
	}
}

func TestValue(t *testing.T) {
	g := validGraph()
	if v := g.Value(2); v.Name != "sum" {
		t.Fatalf("Value(2).Name = %q, want sum", v.Name)
	}
	if v := g.Value(-1); v.Name != "" || v.Shape != nil {
		t.Fatalf("Value(-1) = %+v, want zero Value", v)
	}
	if v := g.Value(len(g.Values)); v.Name != "" {
		t.Fatalf("Value(len) = %+v, want zero Value", v)
	}
}
