// Package opt holds backend-agnostic, pure optimization passes over the IR:
// shape propagation and dead-code elimination (ARCHITECTURE.md §5.2). Passes
// never mutate semantics silently: an op or shape they do not understand is an
// explicit error, not a skipped node.
package opt

import "faust/internal/tensor"

func cloneShape(s tensor.Shape) tensor.Shape {
	out := make(tensor.Shape, len(s))
	copy(out, s)
	return out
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
