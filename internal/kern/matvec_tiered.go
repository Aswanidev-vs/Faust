package kern

import (
	"fmt"
	"sync"
)

// MatVecDot is MatVec on the fastest installed dot tier. It keeps the scalar
// kernel's exact validation and zero-allocation contract; only the inner
// summation order differs (tolerance-tested against ScalarMatVec).
func MatVecDot(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("MatVecDot", "inputs", len(inputs), 2); err != nil {
		return err
	}
	wLen, ok := dimsProduct(attrs.Rows, attrs.Cols)
	if !ok {
		return fmt.Errorf("MatVecDot: dims %dx%d: %w", attrs.Rows, attrs.Cols, ErrShape)
	}
	if err := checkLen("MatVecDot", "weight", len(inputs[0]), wLen); err != nil {
		return err
	}
	if err := checkLen("MatVecDot", "x", len(inputs[1]), attrs.Cols); err != nil {
		return err
	}
	if err := checkLen("MatVecDot", "dst", len(dst), attrs.Rows); err != nil {
		return err
	}
	w, x := inputs[0], inputs[1]
	for i := 0; i < attrs.Rows; i++ {
		dst[i] = dotImpl(w[i*attrs.Cols:(i+1)*attrs.Cols], x)
	}
	return nil
}

// parallelMinWork is the element count below which starting goroutines costs
// more than it saves. It is a conservative starting point, not a measured
// constant: Phase 4 benchmarks tune it before the runtime adopts this path.
const parallelMinWork = 1 << 18

// MatVecParallel splits rows across up to workers goroutines. Each worker
// writes disjoint dst rows, so no lock or scratch is needed. It is the
// Phase 4 multithreaded baseline: per-call goroutines allocate, so it is an
// explicit API rather than the registry default until a pool is measured.
func MatVecParallel(dst []float32, w, x []float32, rows, cols, workers int) error {
	if rows <= 0 || cols <= 0 {
		return fmt.Errorf("MatVecParallel: rows %d cols %d: %w", rows, cols, ErrShape)
	}
	if len(w) != rows*cols || len(x) != cols || len(dst) != rows {
		return fmt.Errorf("MatVecParallel: lengths w=%d x=%d dst=%d, want %d/%d/%d: %w",
			len(w), len(x), len(dst), rows*cols, cols, rows, ErrShape)
	}
	if workers <= 1 || rows*cols < parallelMinWork || rows < workers {
		return MatVecDot(dst, [][]float32{w, x}, Attrs{Rows: rows, Cols: cols})
	}
	per := (rows + workers - 1) / workers
	var wg sync.WaitGroup
	for start := 0; start < rows; start += per {
		end := min(start+per, rows)
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			for i := start; i < end; i++ {
				dst[i] = dotImpl(w[i*cols:(i+1)*cols], x)
			}
		}(start, end)
	}
	wg.Wait()
	return nil
}
