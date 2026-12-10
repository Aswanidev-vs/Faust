// Package kern holds Faust's CPU kernels: a scalar oracle tier for every op,
// the registry that maps IR ops to kernel functions, and the graph executor.
//
// Kernels operate on caller-provided []float32 buffers only. They never
// allocate on the hot path and never panic on bad shapes: length errors wrap
// ErrShape so importers and the executor can report them with node context.
// SIMD/native tiers (Phase 4) and quantized kernels (internal/quant) will
// register through the same table; the scalar tier stays as their oracle
// (ARCHITECTURE.md §7.2, docs/contract.md §3 rule 2).
package kern

import (
	"errors"
	"fmt"
)

// DefaultEps is the epsilon used by RMSNorm and LayerNorm when an op does not
// supply one (or supplies zero).
const DefaultEps float32 = 1e-5

// ErrShape is wrapped by every kernel length/shape error.
var ErrShape = errors.New("kern: shape mismatch")

// Attrs carries the precomputed dimensions and op parameters a kernel needs.
// The executor derives Rows/Cols/N from propagated shapes, not from caller
// attributes, so a kernel never has to re-infer a layout on the hot path.
//
// Cols is also the group width for the norm/softmax ops: 0 means one group
// covering the whole buffer (rank-1 input).
type Attrs struct {
	Rows int     // MatVec: weight rows; MatMul: m.
	Cols int     // MatVec: weight cols; MatMul: k; norms/softmax: group width.
	N    int     // MatMul: n.
	Axis int     // Softmax axis; -1 (last) is the only Phase 1 group axis.
	Eps  float32 // RMSNorm/LayerNorm epsilon.
}

// KernelFunc executes one op into dst from inputs. dst must not overlap any
// input. On a length mismatch it returns an error wrapping ErrShape.
type KernelFunc func(dst []float32, inputs [][]float32, attrs Attrs) error

// checkLen reports a wrong buffer length. Error paths only: the hot loops
// never call it, so AllocsPerRun stays zero on the happy path.
func checkLen(op, what string, got, want int) error {
	if got != want {
		return fmt.Errorf("%s: %s: %w: got %d, want %d", op, what, ErrShape, got, want)
	}
	return nil
}
