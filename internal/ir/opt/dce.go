package opt

import "faust/internal/ir"

// DeadCodeElim returns a new graph containing only the nodes reachable
// backwards from g.Outputs, with values renumbered compactly. g is not
// modified.
//
// Graph inputs and outputs are always preserved (they are the graph's external
// interface), as are the node outputs and intermediate values they depend on.
// Kept nodes keep their relative order, so topological order is preserved; kept
// values keep their relative index order, so the renumbering is stable.
//
// For an invalid graph the result is best-effort: reachability only follows
// in-range indices. Run Graph.Validate first when the graph is untrusted.
func DeadCodeElim(g *ir.Graph) *ir.Graph {
	if g == nil {
		return &ir.Graph{}
	}
	nv := len(g.Values)

	live := make([]bool, nv)
	mark := func(i int) bool {
		if i < 0 || i >= nv {
			return false
		}
		live[i] = true
		return true
	}
	for _, in := range g.Inputs {
		mark(in)
	}
	for _, out := range g.Outputs {
		mark(out)
	}

	// Nodes are topologically ordered, so one descending pass is enough: a
	// node's inputs are produced by earlier nodes, which are visited later.
	nodeLive := make([]bool, len(g.Nodes))
	for i := len(g.Nodes) - 1; i >= 0; i-- {
		n := &g.Nodes[i]
		if n.Output < 0 || n.Output >= nv || !live[n.Output] {
			continue
		}
		nodeLive[i] = true
		for _, in := range n.Inputs {
			mark(in)
		}
	}

	oldToNew := make([]int, nv)
	values := make([]ir.Value, 0, nv)
	for i := range oldToNew {
		oldToNew[i] = -1
	}
	for i, v := range g.Values {
		if !live[i] {
			continue
		}
		oldToNew[i] = len(values)
		values = append(values, v)
	}
	remap := func(i int) int {
		if i < 0 || i >= nv {
			return -1
		}
		return oldToNew[i]
	}

	nodes := make([]ir.Node, 0, len(g.Nodes))
	for i := range g.Nodes {
		if !nodeLive[i] {
			continue
		}
		n := g.Nodes[i]
		inputs := make([]int, len(n.Inputs))
		for j, in := range n.Inputs {
			inputs[j] = remap(in)
		}
		var attrs map[string]any
		if n.Attrs != nil {
			attrs = make(map[string]any, len(n.Attrs))
			for k, v := range n.Attrs {
				attrs[k] = v
			}
		}
		nodes = append(nodes, ir.Node{
			Op:     n.Op,
			Inputs: inputs,
			Output: oldToNew[n.Output],
			Attrs:  attrs,
		})
	}

	inputs := make([]int, 0, len(g.Inputs))
	for _, in := range g.Inputs {
		if v := remap(in); v >= 0 {
			inputs = append(inputs, v)
		}
	}
	outputs := make([]int, 0, len(g.Outputs))
	for _, out := range g.Outputs {
		if v := remap(out); v >= 0 {
			outputs = append(outputs, v)
		}
	}
	return &ir.Graph{Values: values, Nodes: nodes, Inputs: inputs, Outputs: outputs}
}
