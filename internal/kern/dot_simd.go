//go:build goexperiment.simd

package kern

import "simd"

// dotSIMD is the portable-simd tier: size-agnostic vectors, so no lane count
// is hard-coded (ARCH §7.2 tier 1). It accumulates MulAdd lanes and reduces
// through a stack buffer; the tail falls back to scalar.
func dotSIMD(a, b []float32) float32 {
	var acc simd.Float32s
	lanes := acc.Len()
	var buf [16]float32 // covers every vector width the simd package defines
	if lanes > len(buf) {
		return dotScalar(a, b)
	}
	i := 0
	for ; i+lanes <= len(a); i += lanes {
		va := simd.LoadFloat32s(a[i:])
		vb := simd.LoadFloat32s(b[i:])
		acc = va.MulAdd(vb, acc)
	}
	n := acc.StorePart(buf[:])
	var sum float32
	for j := 0; j < n; j++ {
		sum += buf[j]
	}
	for ; i < len(a); i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func init() { dotImpl = dotSIMD }
