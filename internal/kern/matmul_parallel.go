package kern

import (
	"fmt"
	"sync"
)

// MatMulParallel computes dst[t*rows+i] = dot(w[i*cols:(i+1)*cols], x[t*cols:(t+1)*cols])
// for tokens t: a batched matvec (prefill) over the token axis. Splitting by
// output row i keeps each weight row in cache while all tokens are computed,
// so a prompt of T tokens reads the weight matrix once instead of T times.
func MatMulParallel(dst, w, x []float32, tokens, rows, cols, workers int) error {
	if tokens <= 0 || rows <= 0 || cols <= 0 {
		return fmt.Errorf("MatMulParallel: tokens %d rows %d cols %d: %w", tokens, rows, cols, ErrShape)
	}
	if len(w) != rows*cols || len(x) != tokens*cols || len(dst) != tokens*rows {
		return fmt.Errorf("MatMulParallel: lengths w=%d x=%d dst=%d, want %d/%d/%d: %w",
			len(w), len(x), len(dst), rows*cols, tokens*cols, tokens*rows, ErrShape)
	}
	if workers <= 1 || tokens*rows*cols < parallelMinWork || rows < workers {
		for i := 0; i < rows; i++ {
			wi := w[i*cols : (i+1)*cols]
			for t := 0; t < tokens; t++ {
				dst[t*rows+i] = dotImpl(wi, x[t*cols:(t+1)*cols])
			}
		}
		return nil
	}
	per := (rows + workers - 1) / workers
	var wg sync.WaitGroup
	for start := 0; start < rows; start += per {
		end := min(start+per, rows)
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			for i := start; i < end; i++ {
				wi := w[i*cols : (i+1)*cols]
				for t := 0; t < tokens; t++ {
					dst[t*rows+i] = dotImpl(wi, x[t*cols:(t+1)*cols])
				}
			}
		}(start, end)
	}
	wg.Wait()
	return nil
}
