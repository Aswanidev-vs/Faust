package kern_test

import (
	"math"
	"testing"

	"faust/internal/kern"
)

func naiveMatMul(dst, w, x []float32, tokens, rows, cols int) {
	for t := 0; t < tokens; t++ {
		for i := 0; i < rows; i++ {
			var acc float32
			for j := 0; j < cols; j++ {
				acc += w[i*cols+j] * x[t*cols+j]
			}
			dst[t*rows+i] = acc
		}
	}
}

func TestMatMulParallel(t *testing.T) {
	for _, tc := range []struct {
		tokens, rows, cols, workers int
	}{
		{1, 4, 8, 1},
		{3, 16, 32, 4},
		{7, 33, 65, 8},
		{64, 128, 256, 8}, // above parallelMinWork
		{2, 3, 4, 8},      // rows < workers: sequential fallback
		{5, 64, 64, 0},    // workers 0: sequential
	} {
		w := make([]float32, tc.rows*tc.cols)
		x := make([]float32, tc.tokens*tc.cols)
		for i := range w {
			w[i] = float32(math.Sin(float64(i)*1.7)) * 0.1
		}
		for i := range x {
			x[i] = float32(math.Cos(float64(i)*0.3)) * 0.1
		}
		want := make([]float32, tc.tokens*tc.rows)
		naiveMatMul(want, w, x, tc.tokens, tc.rows, tc.cols)
		got := make([]float32, tc.tokens*tc.rows)
		if err := kern.MatMulParallel(got, w, x, tc.tokens, tc.rows, tc.cols, tc.workers); err != nil {
			t.Fatalf("%+v: %v", tc, err)
		}
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-4 {
				t.Fatalf("%+v [%d] = %g, want %g", tc, i, got[i], want[i])
			}
		}
	}
	if err := kern.MatMulParallel(make([]float32, 4), make([]float32, 4), make([]float32, 4), 0, 2, 2, 1); err == nil {
		t.Fatal("zero tokens accepted")
	}
	if err := kern.MatMulParallel(make([]float32, 3), make([]float32, 4), make([]float32, 4), 2, 2, 2, 1); err == nil {
		t.Fatal("short dst accepted")
	}
}
