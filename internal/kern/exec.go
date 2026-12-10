package kern

import (
	"errors"
	"fmt"

	"faust/internal/ir"
	"faust/internal/ir/opt"
	"faust/internal/tensor"
)

// maxNodeInputs matches the fixed kernel-argument scratch: RoPE and LayerNorm
// take three inputs, and a larger arity cannot be dispatched without allocating.
const maxNodeInputs = 3

var maxIntValue = int(^uint(0) >> 1)

// nodeExec is the dispatch record prepared once by New. Inputs are value
// indices, not slices, so Run only has to fill the fixed argument scratch.
type nodeExec struct {
	op     ir.OpID
	fn     KernelFunc
	inputs [maxNodeInputs]int
	nIn    int
	output int
	attrs  Attrs
}

// Executor interprets an ir.Graph with the registered CPU kernels.
//
// It owns all value buffers and the returned output slice: results stay valid
// until the next Run, so callers must copy them if they need to keep them.
// Run mutates those shared buffers and the argument scratch, so an Executor is
// not goroutine-safe.
type Executor struct {
	g       *ir.Graph
	values  [][]float32
	nodes   []nodeExec
	outputs [][]float32
	argBuf  [maxNodeInputs][]float32
}

// New validates g, resolves every node to a kernel and allocates one buffer
// per value. When any node output shape is unknown, ShapePropagate is called
// and writes the inferred shapes back into g.Values in place; g must not be
// mutated concurrently with New.
func New(g *ir.Graph) (*Executor, error) {
	if g == nil {
		return nil, errors.New("kern: New: nil graph")
	}
	if err := g.Validate(); err != nil {
		return nil, fmt.Errorf("kern: New: invalid graph: %w", err)
	}

	for i := range g.Nodes {
		if g.Values[g.Nodes[i].Output].Shape == nil {
			if err := opt.ShapePropagate(g); err != nil {
				return nil, fmt.Errorf("kern: New: shape propagation: %w", err)
			}
			break
		}
	}

	e := &Executor{
		g:       g,
		values:  make([][]float32, len(g.Values)),
		nodes:   make([]nodeExec, len(g.Nodes)),
		outputs: make([][]float32, len(g.Outputs)),
	}
	for i := range g.Values {
		v := &g.Values[i]
		if v.Shape == nil {
			return nil, fmt.Errorf("kern: New: value %d (%q): unknown shape", i, v.Name)
		}
		if v.DT != tensor.F32 {
			return nil, fmt.Errorf("kern: New: value %d (%q): dtype %s, want F32", i, v.Name, v.DT)
		}
		n, err := v.Shape.Numel()
		if err != nil {
			return nil, fmt.Errorf("kern: New: value %d (%q): %w", i, v.Name, err)
		}
		if n > int64(maxIntValue) {
			return nil, fmt.Errorf("kern: New: value %d (%q): %d elements exceeds int", i, v.Name, n)
		}
		e.values[i] = make([]float32, int(n))
	}
	for i, vi := range g.Outputs {
		e.outputs[i] = e.values[vi]
	}

	for i := range g.Nodes {
		n := &g.Nodes[i]
		fn, ok := Lookup(n.Op)
		if !ok {
			return nil, fmt.Errorf("kern: New: node %d (%s): no registered kernel", i, n.Op)
		}
		minIn := 1
		switch n.Op {
		case ir.OpMatVec, ir.OpMatMul, ir.OpAdd, ir.OpMul:
			minIn = 2
		}
		if len(n.Inputs) < minIn || len(n.Inputs) > maxNodeInputs {
			return nil, fmt.Errorf("kern: New: node %d (%s): %d inputs, want %d..%d", i, n.Op, len(n.Inputs), minIn, maxNodeInputs)
		}
		attrs, err := nodeAttrs(i, n, g)
		if err != nil {
			return nil, err
		}
		nd := &e.nodes[i]
		nd.op, nd.fn, nd.output, nd.attrs = n.Op, fn, n.Output, attrs
		nd.nIn = len(n.Inputs)
		for j, vi := range n.Inputs {
			nd.inputs[j] = vi
		}
	}
	return e, nil
}

// nodeAttrs derives dimensions from propagated shapes, not from node
// attributes: a malformed attribute cannot make a kernel read a wrong layout.
func nodeAttrs(i int, n *ir.Node, g *ir.Graph) (Attrs, error) {
	a := Attrs{Axis: -1, Eps: DefaultEps}
	if v, ok := n.Attrs["axis"]; ok {
		x, ok := axisValue(v)
		if !ok {
			return a, fmt.Errorf("kern: New: node %d (%s): attr %q has invalid type", i, n.Op, "axis")
		}
		a.Axis = x
	}
	if v, ok := n.Attrs["eps"]; ok {
		x, ok := epsValue(v)
		if !ok {
			return a, fmt.Errorf("kern: New: node %d (%s): attr %q has invalid type", i, n.Op, "eps")
		}
		if x != 0 { // DefaultEps covers both an absent and an explicitly zero eps.
			a.Eps = x
		}
	}

	switch n.Op {
	case ir.OpMatVec:
		w := g.Values[n.Inputs[0]].Shape
		if len(w) != 2 {
			return a, fmt.Errorf("kern: New: node %d (%s): weight shape %v, want rank 2", i, n.Op, w)
		}
		a.Rows, a.Cols = int(w[0]), int(w[1])
	case ir.OpMatMul:
		s0, s1 := g.Values[n.Inputs[0]].Shape, g.Values[n.Inputs[1]].Shape
		if len(s0) != 2 || len(s1) != 2 {
			return a, fmt.Errorf("kern: New: node %d (%s): want rank-2 inputs, got %v and %v", i, n.Op, s0, s1)
		}
		a.Rows, a.Cols, a.N = int(s0[0]), int(s0[1]), int(s1[1])
	case ir.OpRMSNorm, ir.OpLayerNorm, ir.OpSoftmax:
		s := g.Values[n.Inputs[0]].Shape
		if len(s) > 0 {
			a.Cols = int(s[len(s)-1])
		}
	}
	return a, nil
}

// axisValue accepts the same attribute types importers use for eps; a float
// is truncated because the only Phase 1 group axes are whole numbers (-1, 0).
func axisValue(v any) (int, bool) {
	switch x := v.(type) {
	case int:
		return x, true
	case int64:
		return int(x), true
	case float32:
		return int(x), true
	case float64:
		return int(x), true
	}
	return 0, false
}

func epsValue(v any) (float32, bool) {
	switch x := v.(type) {
	case int:
		return float32(x), true
	case int64:
		return float32(x), true
	case float32:
		return x, true
	case float64:
		return float32(x), true
	}
	return 0, false
}

// Run copies inputs into the owned buffers, then executes nodes in order.
// Kernels get a slice of the fixed scratch array and precomputed attrs, so the
// hot path allocates nothing; only errors take the fmt path.
func (e *Executor) Run(inputs [][]float32) ([][]float32, error) {
	if len(inputs) != len(e.g.Inputs) {
		return nil, fmt.Errorf("kern: Run: got %d inputs, want %d", len(inputs), len(e.g.Inputs))
	}
	for i, in := range inputs {
		buf := e.values[e.g.Inputs[i]]
		if len(in) != len(buf) {
			return nil, fmt.Errorf("kern: Run: input %d: got %d elements, want %d", i, len(in), len(buf))
		}
		copy(buf, in)
	}
	for i := range e.nodes {
		nd := &e.nodes[i]
		for j := 0; j < nd.nIn; j++ {
			e.argBuf[j] = e.values[nd.inputs[j]]
		}
		if err := nd.fn(e.values[nd.output], e.argBuf[:nd.nIn], nd.attrs); err != nil {
			return nil, fmt.Errorf("kern: Run: node %d (%s): %w", i, nd.op, err)
		}
	}
	return e.outputs, nil
}
