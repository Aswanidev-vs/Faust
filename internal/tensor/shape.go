package tensor

import (
	"errors"
	"fmt"
	"math"
)

var (
	// ErrSymbolic is returned by Shape.Numel when a dimension is symbolic
	// (-1, ONNX dynamic). The planner resolves symbolic dims per session.
	ErrSymbolic = errors.New("tensor: symbolic dimension")
	// ErrOverflow is returned when an element count does not fit in int64.
	ErrOverflow = errors.New("tensor: element count overflows int64")
	// ErrShape is returned for a malformed shape (e.g. a negative dim other
	// than the symbolic -1).
	ErrShape = errors.New("tensor: invalid shape")
)

// Shape is a row-major tensor shape. A dim of -1 is symbolic (unknown until
// planning); any other negative dim is invalid. The empty shape is a scalar
// with one element.
type Shape []int64

// Numel returns the number of elements, product of the dims. The product is
// accumulated in uint64 and checked against math.MaxInt64 on every step, so
// huge dims return ErrOverflow instead of wrapping. A symbolic dim (-1)
// returns ErrSymbolic; any other negative dim returns ErrShape.
func (s Shape) Numel() (int64, error) {
	n := uint64(1)
	for i, d := range s {
		switch {
		case d == -1:
			return 0, fmt.Errorf("%w at dim %d", ErrSymbolic, i)
		case d < 0:
			return 0, fmt.Errorf("%w: dim %d = %d", ErrShape, i, d)
		}
		u := uint64(d)
		if u != 0 && n > math.MaxInt64/u {
			return 0, fmt.Errorf("%w: dims up to %d", ErrOverflow, i)
		}
		n *= u
	}
	if n > math.MaxInt64 {
		return 0, ErrOverflow
	}
	return int64(n), nil
}
