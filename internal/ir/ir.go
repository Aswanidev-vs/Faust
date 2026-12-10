// Package ir defines Faust's format-agnostic graph: values carrying a dtype
// and shape, nodes naming registered ops, and a graph with explicit inputs and
// outputs (ARCHITECTURE.md §5.2). Every importer populates this IR; the
// optimizer (internal/ir/opt), the planner and the executor consume it.
//
// Invariants enforced by Graph.Validate: nodes are in topological order, every
// value has at most one producer (a graph input or one node output), and node
// outputs are unique.
package ir

import (
	"fmt"

	"faust/internal/tensor"
)

// Value is one SSA value in the graph.
//
// Shape nil means unknown; a non-nil empty Shape is a scalar (rank 0). That
// distinction matters to shape propagation, which errors on unknown shapes.
type Value struct {
	Name  string
	DT    tensor.DType
	Shape tensor.Shape
}

// Node is one operation. Inputs and Output index into Graph.Values. Attrs
// holds op-specific attributes (axes, eps, rope params) typed per op.
type Node struct {
	Op     OpID
	Inputs []int
	Output int
	Attrs  map[string]any
}

// Graph is a dataflow graph in topological node order.
type Graph struct {
	Values  []Value
	Nodes   []Node
	Inputs  []int
	Outputs []int
}

// Value returns Values[i], or the zero Value if i is out of range.
func (g *Graph) Value(i int) Value {
	if i < 0 || i >= len(g.Values) {
		return Value{}
	}
	return g.Values[i]
}

// Validate checks graph well-formedness: all indices in range, graph inputs
// distinct and not produced by a node, each node output unique and defined
// exactly once, every node input already defined (a graph input or an earlier
// node's output), and every graph output defined.
func (g *Graph) Validate() error {
	nv := len(g.Values)
	defined := make(map[int]bool, nv+len(g.Nodes))
	producer := make(map[int]int, len(g.Nodes))

	for i, in := range g.Inputs {
		if in < 0 || in >= nv {
			return fmt.Errorf("graph input %d: value index %d out of range [0,%d)", i, in, nv)
		}
		if defined[in] {
			return fmt.Errorf("graph input %d: duplicate value %d", i, in)
		}
		defined[in] = true
	}
	for i := range g.Nodes {
		n := &g.Nodes[i]
		if n.Output < 0 || n.Output >= nv {
			return fmt.Errorf("node %d (%s): output %d out of range [0,%d)", i, n.Op, n.Output, nv)
		}
		if prev, ok := producer[n.Output]; ok {
			return fmt.Errorf("node %d (%s): output %d already produced by node %d", i, n.Op, n.Output, prev)
		}
		if defined[n.Output] {
			return fmt.Errorf("node %d (%s): output %d shadows graph input", i, n.Op, n.Output)
		}
		for j, in := range n.Inputs {
			if in < 0 || in >= nv {
				return fmt.Errorf("node %d (%s): input %d: value index %d out of range [0,%d)", i, n.Op, j, in, nv)
			}
			if !defined[in] {
				return fmt.Errorf("node %d (%s): input %d: value %d is not defined before this node", i, n.Op, j, in)
			}
		}
		producer[n.Output] = i
		defined[n.Output] = true
	}
	for i, out := range g.Outputs {
		if out < 0 || out >= nv {
			return fmt.Errorf("graph output %d: value index %d out of range [0,%d)", i, out, nv)
		}
		if !defined[out] {
			return fmt.Errorf("graph output %d: value %d is not defined", i, out)
		}
	}
	return nil
}
