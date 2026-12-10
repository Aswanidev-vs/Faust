package kern

import (
	"math"
	"runtime"
	"testing"
	"time"
)

func rnd32(n int, seed float32) []float32 {
	out := make([]float32, n)
	v := seed
	for i := range out {
		v = v*1.37 + 0.11
		if v > 100 {
			v -= 200
		}
		out[i] = v
	}
	return out
}

// closeVec compares with a RELATIVE tolerance: reordered float32 summation
// differs proportionally to the magnitude, so an absolute epsilon would
// reject correct SIMD results for large accumulations.
func closeVec(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d != %d", what, len(got), len(want))
	}
	for i := range want {
		scale := math.Max(1, math.Abs(float64(want[i])))
		if diff := math.Abs(float64(got[i] - want[i])); diff > tol*scale {
			t.Fatalf("%s[%d] = %g, want %g (diff %g > %g)", what, i, got[i], want[i], diff, tol*scale)
		}
	}
}

func TestDotMatchesScalarOracle(t *testing.T) {
	a, b := rnd32(1000, 0.3), rnd32(1000, -0.7)
	got := Dot(a, b)
	want := dotScalar(a, b)
	if diff := math.Abs(float64(got - want)); diff > 1e-2 {
		t.Fatalf("Dot = %g, scalar = %g (diff %g)", got, want, diff)
	}
	if Dot(nil, nil) != 0 {
		t.Fatal("Dot(nil, nil) != 0")
	}
	// Odd lengths exercise the SIMD tail.
	if diff := math.Abs(float64(Dot(a[:37], b[:37]) - dotScalar(a[:37], b[:37]))); diff > 1e-2 {
		t.Fatalf("tail dot mismatch: %g", diff)
	}
}

func TestMatVecDotMatchesScalar(t *testing.T) {
	const rows, cols = 17, 33
	w, x := rnd32(rows*cols, 0.5), rnd32(cols, 0.9)
	got, want := make([]float32, rows), make([]float32, rows)
	if err := MatVecDot(got, [][]float32{w, x}, Attrs{Rows: rows, Cols: cols}); err != nil {
		t.Fatal(err)
	}
	if err := ScalarMatVec(want, [][]float32{w, x}, Attrs{Rows: rows, Cols: cols}); err != nil {
		t.Fatal(err)
	}
	closeVec(t, "MatVecDot", got, want, 1e-3)
	if err := MatVecDot(got, [][]float32{w, x}, Attrs{Rows: rows, Cols: cols + 1}); err == nil {
		t.Fatal("accepted mismatched dims")
	}

	allocs := testing.AllocsPerRun(100, func() {
		_ = MatVecDot(got, [][]float32{w, x}, Attrs{Rows: rows, Cols: cols})
	})
	if allocs != 0 {
		t.Errorf("MatVecDot allocs = %g, want 0", allocs)
	}
}

func TestMatVecParallelMatchesScalar(t *testing.T) {
	const rows, cols = 1024, 512 // above parallelMinWork
	w, x := rnd32(rows*cols, 0.1), rnd32(cols, 0.4)
	got, want := make([]float32, rows), make([]float32, rows)
	if err := MatVecParallel(got, w, x, rows, cols, 4); err != nil {
		t.Fatal(err)
	}
	if err := ScalarMatVec(want, [][]float32{w, x}, Attrs{Rows: rows, Cols: cols}); err != nil {
		t.Fatal(err)
	}
	closeVec(t, "MatVecParallel", got, want, 1e-2)

	// Degenerate cases fall back to the single-threaded path.
	if err := MatVecParallel(got, w, x, rows, cols, 0); err != nil {
		t.Fatal(err)
	}
	closeVec(t, "MatVecParallel(0 workers)", got, want, 1e-2)
	if err := MatVecParallel(got[:1], w, x, rows, cols, 4); err == nil {
		t.Fatal("accepted short dst")
	}
}

func TestMatMulBlockedMatchesScalar(t *testing.T) {
	const m, k, n = 7, 13, 5
	a, b := rnd32(m*k, 0.2), rnd32(k*n, -0.3)
	want := make([]float32, m*n)
	if err := ScalarMatMul(want, [][]float32{a, b}, Attrs{Rows: m, Cols: k, N: n}); err != nil {
		t.Fatal(err)
	}
	for _, kb := range []int{0, 1, 4, k, k + 3} {
		got := make([]float32, m*n)
		if err := MatMulBlocked(got, a, b, m, k, n, kb); err != nil {
			t.Fatalf("kBlock %d: %v", kb, err)
		}
		closeVec(t, "MatMulBlocked", got, want, 1e-4)
	}
	if err := MatMulBlocked(make([]float32, 3), a, b, m, k, n, 0); err == nil {
		t.Fatal("accepted short dst")
	}
}

func BenchmarkMatVecScalar(b *testing.B) {
	const rows, cols = 1024, 1024
	w, x := rnd32(rows*cols, 0.5), rnd32(cols, 0.9)
	dst := make([]float32, rows)
	args := [][]float32{w, x}
	attrs := Attrs{Rows: rows, Cols: cols}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := ScalarMatVec(dst, args, attrs); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkMatVecDot(b *testing.B) {
	const rows, cols = 1024, 1024
	w, x := rnd32(rows*cols, 0.5), rnd32(cols, 0.9)
	dst := make([]float32, rows)
	args := [][]float32{w, x}
	attrs := Attrs{Rows: rows, Cols: cols}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := MatVecDot(dst, args, attrs); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkMatVecParallel(b *testing.B) {
	const rows, cols = 1024, 1024
	w, x := rnd32(rows*cols, 0.5), rnd32(cols, 0.9)
	dst := make([]float32, rows)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := MatVecParallel(dst, w, x, rows, cols, 4); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkMatMulBlocked(b *testing.B) {
	const m, k, n = 256, 256, 256
	a, bb := rnd32(m*k, 0.2), rnd32(k*n, -0.3)
	dst := make([]float32, m*n)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := MatMulBlocked(dst, a, bb, m, k, n, 32); err != nil {
			b.Fatal(err)
		}
	}
}

// TestMatVecParallelNoGoroutineLeak: the only goroutine spawn in the engine
// is MatVecParallel's row split, and every worker is joined by the WaitGroup
// before return. This asserts the process goroutine count settles back.
func TestMatVecParallelNoGoroutineLeak(t *testing.T) {
	const rows, cols = 1024, 512
	w, x := rnd32(rows*cols, 0.1), rnd32(cols, 0.4)
	dst := make([]float32, rows)
	base := runtime.NumGoroutine()
	for i := 0; i < 50; i++ {
		if err := MatVecParallel(dst, w, x, rows, cols, 4); err != nil {
			t.Fatal(err)
		}
	}
	deadline := time.Now().Add(2 * time.Second)
	for runtime.NumGoroutine() > base && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if n := runtime.NumGoroutine(); n > base {
		t.Fatalf("goroutines leaked: %d > %d", n, base)
	}
}
