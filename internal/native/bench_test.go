package native_test

import (
	"fmt"
	"sync"
	"testing"

	"faust/internal/native"
	"faust/internal/quant"
)

// The "dispatch" sub-benchmarks call quant.MatVec*, which tries the native
// kernel first; with the library loaded they measure the same code as
// "native". To measure the pure-Go tier under the same names, run with
// FAUST_NATIVE_LIB pointing at a missing file (native.Available() = false).
//
// splitRows mirrors quant.runRows so the parallel numbers below measure the
// same row-partitioned shape the decode path actually uses.
func splitRows(rows, workers int, fn func(start, end int)) {
	if workers <= 1 || rows < workers {
		fn(0, rows)
		return
	}
	per := (rows + workers - 1) / workers
	var wg sync.WaitGroup
	for start := 0; start < rows; start += per {
		end := min(start+per, rows)
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			fn(start, end)
		}(start, end)
	}
	wg.Wait()
}

func BenchmarkQ4_0MatVec(b *testing.B) {
	if !native.Available() {
		b.Skipf("native kernels unavailable: %s", native.Note())
	}
	for _, shape := range []struct{ rows, cols int }{{2048, 2048}, {7680, 2048}, {128, 2048}} {
		rows, cols := shape.rows, shape.cols
		w := q4_0Bytes(rows, cols, 1)
		x := ramps(cols)
		dst := make([]float32, rows)
		rowBytes := cols / quant.Q4_0BlockValues * quant.Q4_0BlockBytes
		name := fmt.Sprintf("rows=%d", rows)

		b.Run(name+"/dispatch", func(b *testing.B) {
			b.SetBytes(int64(len(w)))
			for i := 0; i < b.N; i++ {
				if err := quant.MatVecQ4_0(dst, w, x, rows, cols); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(name+"/native", func(b *testing.B) {
			b.SetBytes(int64(len(w)))
			for i := 0; i < b.N; i++ {
				if !native.Q4_0MatVec(dst, w, x, rows, cols) {
					b.Fatal("declined")
				}
			}
		})
		b.Run(name+"/dispatch-parallel8", func(b *testing.B) {
			b.SetBytes(int64(len(w)))
			for i := 0; i < b.N; i++ {
				splitRows(rows, 8, func(start, end int) {
					if err := quant.MatVecQ4_0(dst[start:end], w[start*rowBytes:end*rowBytes], x, end-start, cols); err != nil {
						b.Fatal(err)
					}
				})
			}
		})
		b.Run(name+"/native-parallel8", func(b *testing.B) {
			b.SetBytes(int64(len(w)))
			for i := 0; i < b.N; i++ {
				splitRows(rows, 8, func(start, end int) {
					if !native.Q4_0MatVec(dst[start:end], w[start*rowBytes:end*rowBytes], x, end-start, cols) {
						b.Fatal("declined")
					}
				})
			}
		})
	}
}

func BenchmarkQ6_KMatVec(b *testing.B) {
	if !native.Available() {
		b.Skipf("native kernels unavailable: %s", native.Note())
	}
	const rows, cols = 2048, 2048
	w := q6KBytes(rows, cols, 7)
	x := ramps(cols)
	dst := make([]float32, rows)
	rowBytes := cols / quant.Q6_KBlockValues * quant.Q6_KBlockBytes

	b.Run("dispatch", func(b *testing.B) {
		b.SetBytes(int64(len(w)))
		for i := 0; i < b.N; i++ {
			if err := quant.MatVecQ6_K(dst, w, x, rows, cols); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("native", func(b *testing.B) {
		b.SetBytes(int64(len(w)))
		for i := 0; i < b.N; i++ {
			if !native.Q6_KMatVec(dst, w, x, rows, cols) {
				b.Fatal("declined")
			}
		}
	})
	b.Run("dispatch-parallel8", func(b *testing.B) {
		b.SetBytes(int64(len(w)))
		for i := 0; i < b.N; i++ {
			splitRows(rows, 8, func(start, end int) {
				if err := quant.MatVecQ6_K(dst[start:end], w[start*rowBytes:end*rowBytes], x, end-start, cols); err != nil {
					b.Fatal(err)
				}
			})
		}
	})
	b.Run("native-parallel8", func(b *testing.B) {
		b.SetBytes(int64(len(w)))
		for i := 0; i < b.N; i++ {
			splitRows(rows, 8, func(start, end int) {
				if !native.Q6_KMatVec(dst[start:end], w[start*rowBytes:end*rowBytes], x, end-start, cols) {
					b.Fatal("declined")
				}
			})
		}
	})
}
