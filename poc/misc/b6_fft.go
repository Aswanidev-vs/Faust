package misc

// B6: Gonum dsp/fourier FFT vs a naive O(n^2) DFT oracle, for n = 512/1024/4096.
//
// The naive DFT is the correctness oracle only: it is exact by definition and
// slow by construction, so it is compared at n <= NaiveDFTMaxN (512) while the
// timing comparison covers all three sizes. Max relative error is asserted
// against the oracle, not against a hand-written expectation.

import (
	"math"
	"math/cmplx"
)

// NaiveDFTMaxN bounds where the O(n^2) oracle is allowed to run.
const NaiveDFTMaxN = 512

// NaiveDFT computes the discrete Fourier transform directly from its definition.
func NaiveDFT(x []complex128) []complex128 {
	n := len(x)
	out := make([]complex128, n)
	for k := 0; k < n; k++ {
		var acc complex128
		for j := 0; j < n; j++ {
			phase := -2 * math.Pi * float64(k*j) / float64(n)
			acc += x[j] * cmplx.Rect(1, phase)
		}
		out[k] = acc
	}
	return out
}

// MaxRelErr is the largest per-bin relative error, |a-b|/|b|, with |b| floored
// at 1 so near-zero reference bins are compared on an absolute scale.
func MaxRelErr(got, want []complex128) float64 {
	if len(got) != len(want) {
		return math.Inf(1)
	}
	worst := 0.0
	for i := range want {
		den := cmplx.Abs(want[i])
		if den < 1 {
			den = 1
		}
		if e := cmplx.Abs(got[i]-want[i]) / den; e > worst {
			worst = e
		}
	}
	return worst
}
