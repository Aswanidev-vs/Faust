package audio

import (
	"math"
	"testing"
)

func TestHann(t *testing.T) {
	w := Hann(8)
	if len(w) != 8 {
		t.Fatalf("len = %d", len(w))
	}
	if math.Abs(w[0]) > 1e-12 || math.Abs(w[4]-1) > 1e-12 {
		t.Fatalf("Hann(8) = %v, want 0 at edges and 1 at center", w)
	}
	for i := range w {
		if math.Abs(w[i]-w[(8-i)%8]) > 1e-12 {
			t.Fatalf("Hann not symmetric at %d: %v", i, w)
		}
	}
	if h := Hann(1); len(h) != 1 || h[0] != 0 {
		t.Fatalf("Hann(1) = %v", h)
	}
}

// naivePower is the DFT oracle: independent of Gonum.
func naivePower(x []float64) []float64 {
	n := len(x)
	out := make([]float64, n/2+1)
	for k := range out {
		var re, im float64
		for i, v := range x {
			ang := -2 * math.Pi * float64(k) * float64(i) / float64(n)
			re += v * math.Cos(ang)
			im += v * math.Sin(ang)
		}
		out[k] = re*re + im*im
	}
	return out
}

func TestSTFTMatchesNaiveDFT(t *testing.T) {
	s, err := NewSTFT(8, 4)
	if err != nil {
		t.Fatal(err)
	}
	samples := make([]float32, 16)
	for i := range samples {
		samples[i] = float32(math.Sin(float64(i)*0.9) + 0.3)
	}
	frames := 0
	err = s.Power(samples, func(f int, power []float32) error {
		start := f * 4
		want := naivePower(func() []float64 {
			x := make([]float64, 8)
			for i := range x {
				x[i] = float64(samples[start+i]) * Hann(8)[i]
			}
			return x
		}())
		for b := range want {
			if diff := math.Abs(float64(power[b]) - want[b]); diff > 1e-6*math.Max(1, want[b]) {
				t.Fatalf("frame %d bin %d = %g, want %g", f, b, power[b], want[b])
			}
		}
		frames++
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if frames != s.Frames(len(samples)) || frames != 3 {
		t.Fatalf("frames = %d (Frames = %d), want 3", frames, s.Frames(len(samples)))
	}
}

func TestSTFTPeakFrequency(t *testing.T) {
	const sr, frameLen, freq = 16000, 512, 440.0
	s, err := NewSTFT(frameLen, frameLen/2)
	if err != nil {
		t.Fatal(err)
	}
	samples := make([]float32, frameLen*4)
	for i := range samples {
		samples[i] = float32(math.Sin(2 * math.Pi * freq * float64(i) / sr))
	}
	err = s.Power(samples, func(_ int, power []float32) error {
		best := 0
		for b := 1; b < len(power); b++ {
			if power[b] > power[best] {
				best = b
			}
		}
		want := int(math.Round(freq / sr * frameLen))
		if best != want {
			t.Fatalf("peak bin = %d, want %d (%.0f Hz)", best, want, freq)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestMel(t *testing.T) {
	const sr, frameLen, mels = 16000, 512, 80
	m, err := NewMel(sr, frameLen, mels)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.filters) != mels {
		t.Fatalf("filters = %d", len(m.filters))
	}
	for i, f := range m.filters {
		var sum float64
		for _, w := range f {
			if w < 0 {
				t.Fatalf("filter %d has negative weight", i)
			}
			sum += w
		}
		if sum == 0 {
			t.Fatalf("filter %d is all zero", i)
		}
	}
	// A tone at 1 kHz must light up a higher mel than one at 200 Hz.
	power := make([]float32, frameLen/2+1)
	bin := func(hz float64) int { return int(math.Round(hz / float64(sr) * frameLen)) }
	power[bin(200)] = 1
	low := make([]float32, mels)
	if err := m.Apply(power, low); err != nil {
		t.Fatal(err)
	}
	clear(power)
	power[bin(1000)] = 1
	high := make([]float32, mels)
	if err := m.Apply(power, high); err != nil {
		t.Fatal(err)
	}
	peak := func(xs []float32) int {
		b := 0
		for i := range xs {
			if xs[i] > xs[b] {
				b = i
			}
		}
		return b
	}
	if peak(low) >= peak(high) {
		t.Fatalf("mel peaks: 200 Hz = %d, 1 kHz = %d; want increasing", peak(low), peak(high))
	}
	if err := m.Apply(power, make([]float32, mels-1)); err == nil {
		t.Fatal("accepted short dst")
	}
	LogMel(high, 1e-10)
	for i, v := range high {
		if v > 0 {
			t.Fatalf("LogMel[%d] = %g, expected <= 0 for probabilities < 1", i, v)
		}
	}
	if _, err := NewMel(0, 512, 80); err == nil {
		t.Fatal("accepted zero sample rate")
	}
}
