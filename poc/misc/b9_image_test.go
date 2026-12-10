package misc

import (
	"image"
	"testing"
)

// B9: stdlib PNG/JPEG decode of a synthetic 1024x1024 image, plus the naive
// nearest-neighbour halve that stands in for a preprocessing kernel.

func fixture(tb testing.TB) (pngBytes, jpegBytes []byte) {
	tb.Helper()
	img := SyntheticImage()
	p, err := EncodePNG(img)
	if err != nil {
		tb.Fatal(err)
	}
	j, err := EncodeJPEG(img)
	if err != nil {
		tb.Fatal(err)
	}
	return p, j
}

func TestB9DecodeRoundTrip(t *testing.T) {
	p, j := fixture(t)
	for name, tc := range map[string]struct {
		raw    []byte
		decode func([]byte) (image.Image, error)
	}{
		"png":  {p, DecodePNG},
		"jpeg": {j, DecodeJPEG},
	} {
		img, err := tc.decode(tc.raw)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		b := img.Bounds()
		if b.Dx() != ImageSize || b.Dy() != ImageSize {
			t.Errorf("%s: got %dx%d, want %dx%d", name, b.Dx(), b.Dy(), ImageSize, ImageSize)
		}
		t.Logf("%s: %d bytes encoded", name, len(tc.raw))
	}
}

func BenchmarkB9DecodePNG(b *testing.B) {
	raw, _ := fixture(b)
	b.SetBytes(int64(len(raw)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := DecodePNG(raw); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkB9DecodeJPEG(b *testing.B) {
	_, raw := fixture(b)
	b.SetBytes(int64(len(raw)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := DecodeJPEG(raw); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkB9Halve(b *testing.B) {
	img := SyntheticImage()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if Halve(img) == nil {
			b.Fatal("unreachable")
		}
	}
}

func BenchmarkB9EncodePNG(b *testing.B) {
	img := SyntheticImage()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := EncodePNG(img); err != nil {
			b.Fatal(err)
		}
	}
}
