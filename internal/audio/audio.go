// Package audio is Faust's front-half for speech models (ARCHITECTURE.md §12.1,
// R4 §4): framing, windowing, STFT and mel filterbanks on float32 PCM, using
// Gonum's FFT as the Phase-0 gate decided (B6). Resampling and container
// decoding stay out of process (internal/media, FFmpeg CLI).
package audio

import (
	"fmt"
	"math"

	"gonum.org/v1/gonum/dsp/fourier"
)

// Hann returns a periodic Hann window of length n: w[i] = 0.5 - 0.5*cos(2πi/n).
// The periodic form is the STFT convention (the symmetric form would shorten
// the effective hop at the edges).
func Hann(n int) []float64 {
	w := make([]float64, n)
	if n <= 1 {
		return w
	}
	for i := range w {
		w[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(n))
	}
	return w
}

// STFT computes windowed short-time Fourier power spectra. It owns its FFT
// plan, window and scratch, so repeated Power calls allocate nothing.
type STFT struct {
	frameLen, hop int
	fft           *fourier.FFT
	window        []float64
	coeff         []complex128
	frame         []float64
}

// NewSTFT validates a frame length (even, >= 2) and hop (>= 1).
func NewSTFT(frameLen, hop int) (*STFT, error) {
	if frameLen < 2 || frameLen%2 != 0 {
		return nil, fmt.Errorf("audio: frame length %d must be even and >= 2", frameLen)
	}
	if hop <= 0 {
		return nil, fmt.Errorf("audio: hop %d must be positive", hop)
	}
	return &STFT{
		frameLen: frameLen,
		hop:      hop,
		fft:      fourier.NewFFT(frameLen),
		window:   Hann(frameLen),
		coeff:    make([]complex128, frameLen/2+1),
		frame:    make([]float64, frameLen),
	}, nil
}

// Bins returns frameLen/2+1, the number of non-redundant frequency bins.
func (s *STFT) Bins() int { return s.frameLen/2 + 1 }

// Frames returns how many full frames fit in n samples.
func (s *STFT) Frames(n int) int {
	if n < s.frameLen {
		return 0
	}
	return (n-s.frameLen)/s.hop + 1
}

// Power streams the power spectrum of each full frame to fn. power has Bins
// entries and is reused between calls, so fn must copy what it keeps. Samples
// beyond the last full frame are ignored (callers pad explicitly if needed).
func (s *STFT) Power(samples []float32, fn func(frame int, power []float32) error) error {
	bins := s.Bins()
	power := make([]float32, bins)
	for f, start := 0, 0; start+s.frameLen <= len(samples); f, start = f+1, start+s.hop {
		for i := range s.frame {
			s.frame[i] = float64(samples[start+i]) * s.window[i]
		}
		s.fft.Coefficients(s.coeff, s.frame)
		for b, c := range s.coeff {
			power[b] = float32(real(c)*real(c) + imag(c)*imag(c))
		}
		if err := fn(f, power); err != nil {
			return err
		}
	}
	return nil
}

// Mel maps STFT power bins onto mel-spaced triangular filters. Filters are
// precomputed once; Apply is allocation-free.
type Mel struct {
	filters [][]float64
}

// MelCountBins is the conventional HTK mel scale used for filter spacing.
func melScale(f float64) float64 { return 2595 * math.Log10(1+f/700) }
func melToHz(m float64) float64  { return 700 * (math.Pow(10, m/2595) - 1) }

// NewMel builds nMels triangular filters over sampleRate up to Nyquist for a
// frameLen-point FFT.
func NewMel(sampleRate, frameLen, nMels int) (*Mel, error) {
	if sampleRate <= 0 || frameLen < 2 || frameLen%2 != 0 || nMels <= 0 {
		return nil, fmt.Errorf("audio: invalid mel parameters sr=%d frameLen=%d mels=%d", sampleRate, frameLen, nMels)
	}
	bins := frameLen/2 + 1
	nyquist := float64(sampleRate) / 2
	lo, hi := melScale(0), melScale(nyquist)
	points := make([]float64, nMels+2)
	for i := range points {
		points[i] = melToHz(lo + (hi-lo)*float64(i)/float64(nMels+1))
	}
	filters := make([][]float64, nMels)
	binHz := float64(sampleRate) / float64(frameLen)
	for m := 0; m < nMels; m++ {
		left, center, right := points[m], points[m+1], points[m+2]
		f := make([]float64, bins)
		for b := 0; b < bins; b++ {
			hz := float64(b) * binHz
			switch {
			case hz >= left && hz <= center && center > left:
				f[b] = (hz - left) / (center - left)
			case hz > center && hz <= right && right > center:
				f[b] = (right - hz) / (right - center)
			}
		}
		filters[m] = f
	}
	return &Mel{filters: filters}, nil
}

// Apply projects one power spectrum into dst (len nMels).
func (m *Mel) Apply(power []float32, dst []float32) error {
	if len(dst) != len(m.filters) {
		return fmt.Errorf("audio: mel dst %d, want %d", len(dst), len(m.filters))
	}
	for i, f := range m.filters {
		if len(power) < len(f) {
			return fmt.Errorf("audio: power %d shorter than %d bins", len(power), len(f))
		}
		var sum float64
		for b, w := range f {
			sum += w * float64(power[b])
		}
		dst[i] = float32(sum)
	}
	return nil
}

// LogMel writes log(max(mel, floor)) for numerical stability, the shape
// Whisper-class encoders consume.
func LogMel(dst []float32, floor float32) {
	if floor <= 0 {
		floor = 1e-10
	}
	for i, v := range dst {
		if v < floor {
			v = floor
		}
		dst[i] = float32(math.Log(float64(v)))
	}
}
