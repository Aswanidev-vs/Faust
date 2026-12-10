package kern

// dotImpl is the process-wide dot-product tier. The scalar loop is the
// permanent default and oracle; a GOEXPERIMENT=simd build swaps in the
// portable-SIMD version at init (dot_simd.go). Dispatch is a function value
// read once per dot, never a per-element branch (ARCH §7.2).
var dotImpl = dotScalar

// dotScalar is the float32 oracle for dot products: plain, bounds-checked,
// fixed summation order.
func dotScalar(a, b []float32) float32 {
	var sum float32
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// Dot returns the dot product of equally long vectors using the fastest
// installed tier. The tier may reorder summation, so results are equal to the
// scalar oracle only within floating-point tolerance (asserted in tests).
func Dot(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	return dotImpl(a[:n], b[:n])
}
