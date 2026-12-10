package opt

import (
	"fmt"

	"faust/internal/ir"
	"faust/internal/tensor"
)

// ShapePropagate computes and stores the output shape of every node, in
// topological order, into Graph.Values. Input shapes must already be known
// (non-nil); results overwrite any previously stored output shape.
//
// A nil Shape is unknown and is an error, as is an unregistered op or a
// rank/extent mismatch. It validates the graph first.
func ShapePropagate(g *ir.Graph) error {
	if g == nil {
		return fmt.Errorf("opt: shape propagate: nil graph")
	}
	if err := g.Validate(); err != nil {
		return fmt.Errorf("opt: shape propagate: %w", err)
	}
	for i := range g.Nodes {
		n := &g.Nodes[i]
		in := make([]tensor.Shape, len(n.Inputs))
		for j, vi := range n.Inputs {
			s := g.Values[vi].Shape
			if s == nil {
				return fmt.Errorf("opt: node %d (%s): input %d (value %d %q) has unknown shape",
					i, n.Op, j, vi, g.Values[vi].Name)
			}
			in[j] = s
		}
		out, err := shapeOf(n.Op, in)
		if err != nil {
			return fmt.Errorf("opt: node %d (%s): %w", i, n.Op, err)
		}
		g.Values[n.Output].Shape = out
	}
	return nil
}

// shapeOf applies one op's shape rule.
//
// MatVec takes (weight [rows,cols], activation [cols]) and yields [rows].
// MatMul takes ([m,k], [k,n]) and yields [m,n]. Add/Mul require equal shapes
// (Phase 1 has no broadcasting). Unary ops take their shape from the first
// input; extra inputs (norm scale, RoPE cos/sin) do not affect the result.
func shapeOf(op ir.OpID, in []tensor.Shape) (tensor.Shape, error) {
	switch op {
	case ir.OpMatVec:
		if len(in) != 2 {
			return nil, fmt.Errorf("MatVec: want 2 inputs (weight, activation), got %d", len(in))
		}
		w, x := in[0], in[1]
		if len(w) != 2 {
			return nil, fmt.Errorf("MatVec: weight must be rank 2, got %v", w)
		}
		if len(x) != 1 {
			return nil, fmt.Errorf("MatVec: activation must be rank 1, got %v", x)
		}
		if w[1] != x[0] {
			return nil, fmt.Errorf("MatVec: weight cols %d != activation len %d", w[1], x[0])
		}
		return tensor.Shape{w[0]}, nil
	case ir.OpMatMul:
		if len(in) != 2 {
			return nil, fmt.Errorf("MatMul: want 2 inputs, got %d", len(in))
		}
		a, b := in[0], in[1]
		if len(a) != 2 || len(b) != 2 {
			return nil, fmt.Errorf("MatMul: both inputs must be rank 2, got %v and %v", a, b)
		}
		if a[1] != b[0] {
			return nil, fmt.Errorf("MatMul: inner dims differ: %v x %v", a, b)
		}
		return tensor.Shape{a[0], b[1]}, nil
	case ir.OpAdd, ir.OpMul:
		if len(in) != 2 {
			return nil, fmt.Errorf("%s: want 2 inputs, got %d", op, len(in))
		}
		if !sameShape(in[0], in[1]) {
			return nil, fmt.Errorf("%s: Phase 1 requires equal shapes, got %v and %v", op, in[0], in[1])
		}
		return cloneShape(in[0]), nil
	case ir.OpRMSNorm, ir.OpLayerNorm, ir.OpSoftmax, ir.OpRoPE, ir.OpSiLU, ir.OpGELU, ir.OpRelu:
		if len(in) == 0 {
			return nil, fmt.Errorf("%s: want at least 1 input, got 0", op)
		}
		return cloneShape(in[0]), nil
	}
	return nil, fmt.Errorf("unknown op %q", op)
}
