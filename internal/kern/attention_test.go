package kern_test

import (
	"math"
	"testing"

	"faust/internal/kern"
)

func close32(t *testing.T, what string, got, want float32) {
	t.Helper()
	if diff := math.Abs(float64(got - want)); diff > 1e-5 {
		t.Errorf("%s = %g, want %g (diff %g)", what, got, want, diff)
	}
}

func TestAttentionSinglePosition(t *testing.T) {
	// One cached position: softmax weight is 1, output equals V.
	dst := make([]float32, 2)
	q := []float32{1, 0}
	k := []float32{0, 1}
	v := []float32{3, -4}
	if err := kern.Attention(dst, q, k, v, make([]float32, 4), 1, 1, 2, 1); err != nil {
		t.Fatal(err)
	}
	close32(t, "[0]", dst[0], 3)
	close32(t, "[1]", dst[1], -4)
}

func TestAttentionTwoPositions(t *testing.T) {
	dst := make([]float32, 2)
	q := []float32{1, 1}
	k := []float32{1, 0, 0, 1} // positions [1,0], [0,1]
	v := []float32{2, 0, 0, 4}
	if err := kern.Attention(dst, q, k, v, make([]float32, 4), 1, 1, 2, 2); err != nil {
		t.Fatal(err)
	}
	// Both scores equal 1/sqrt(2); softmax is uniform => mean of V rows.
	close32(t, "[0]", dst[0], 1)
	close32(t, "[1]", dst[1], 2)
}

func TestAttentionGQAAndErrors(t *testing.T) {
	// 2 query heads, 1 KV head: both heads see the same cache.
	dst := make([]float32, 4)
	q := []float32{1, 0, 0, 1}
	k := []float32{1, 0}
	v := []float32{5, 6}
	if err := kern.Attention(dst, q, k, v, make([]float32, 2), 2, 1, 2, 1); err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{5, 6, 5, 6} {
		close32(t, "gqa", dst[i], want)
	}
	if err := kern.Attention(dst, q, k, v, make([]float32, 2), 3, 2, 2, 1); err == nil {
		t.Fatal("accepted non-divisible heads")
	}
	if err := kern.Attention(dst, q[:2], k, v, make([]float32, 2), 2, 1, 2, 1); err == nil {
		t.Fatal("accepted short q")
	}
	allocs := testing.AllocsPerRun(100, func() {
		_ = kern.Attention(dst, q, k, v, make([]float32, 2), 2, 1, 2, 1)
	})
	// The closure allocates the scores slice literal per call; assert small.
	if allocs > 1 {
		t.Errorf("Attention allocs = %g, want <= 1", allocs)
	}
}
