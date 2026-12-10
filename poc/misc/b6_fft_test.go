package misc

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"strconv"
	"testing"

	"gonum.org/v1/gonum/dsp/fourier"
)

// B6: Gonum FFT vs naive DFT. Correctness is asserted at n <= 512 against the
// O(n^2) oracle; timing covers 512/1024/4096.

func signal(n int) []float64 {
	r := rand.New(rand.NewPCG(1, 2))
	s := make([]float64, n)
	for i := range s {
		s[i] = math.Sin(2*math.Pi*7*float64(i)/float64(n)) + 0.5*r.Float64()
	}
	return s
}

func complexSignal(n int) []complex128 {
	s := signal(n)
	c := make([]complex128, n)
	for i := range s {
		c[i] = complex(s[i], 0)
	}
	return c
}

// TestB6GonumMatchesNaiveDFT is the correctness gate for the FFT choice.
func TestB6GonumMatchesNaiveDFT(t *testing.T) {
	for _, n := range []int{64, 128, 256, NaiveDFTMaxN} {
		seq := complexSignal(n)
		want := NaiveDFT(seq)
		fft := fourier.NewCmplxFFT(n)
		got := fft.Coefficients(make([]complex128, n), seq)
		err := MaxRelErr(got, want)
		t.Logf("n=%d max-rel-err=%.3e", n, err)
		if err > 1e-9 {
			t.Errorf("n=%d: max relative error %.3e exceeds 1e-9", n, err)
		}
	}
}

// TestB6RoundTrip checks inverse(forward(x))/n == x for all benchmarked sizes.
// Gonum's Sequence is the unnormalized inverse transform: Sequence(Coefficients(x)) == n*x.
func TestB6RoundTrip(t *testing.T) {
	for _, n := range []int{512, 1024, 4096} {
		seq := complexSignal(n)
		fft := fourier.NewCmplxFFT(n)
		coeff := fft.Coefficients(make([]complex128, n), seq)
		raw := fft.Sequence(make([]complex128, n), coeff)
		back := make([]complex128, n)
		for i, v := range raw {
			back[i] = v / complex(float64(n), 0)
		}
		if err := MaxRelErr(back, seq); err > 1e-9 {
			t.Errorf("n=%d: round trip error %.3e", n, err)
		}
	}
}

func BenchmarkB6GonumFFT(b *testing.B) {
	for _, n := range []int{512, 1024, 4096} {
		b.Run(sizeName(n), func(b *testing.B) {
			seq := complexSignal(n)
			fft := fourier.NewCmplxFFT(n)
			dst := make([]complex128, n)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				fft.Coefficients(dst, seq)
			}
		})
	}
}

func BenchmarkB6GonumRealFFT(b *testing.B) {
	for _, n := range []int{512, 1024, 4096} {
		b.Run(sizeName(n), func(b *testing.B) {
			seq := signal(n)
			fft := fourier.NewFFT(n)
			dst := make([]complex128, n/2+1)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				fft.Coefficients(dst, seq)
			}
		})
	}
}

func BenchmarkB6NaiveDFT(b *testing.B) {
	for _, n := range []int{128, 256, NaiveDFTMaxN} {
		b.Run(sizeName(n), func(b *testing.B) {
			seq := complexSignal(n)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if got := NaiveDFT(seq); cmplx.Abs(got[0]) < 0 {
					b.Fatal("unreachable")
				}
			}
		})
	}
}

func sizeName(n int) string { return strconv.Itoa(n) }
