package cpufeat

import (
	"runtime"
	"strings"
	"testing"
)

func TestDetect(t *testing.T) {
	f := Detect()
	if f.LogicalCPUs < 1 {
		t.Errorf("LogicalCPUs = %d, want >= 1", f.LogicalCPUs)
	}
	if f.Vendor == "" {
		t.Error("Vendor must never be empty (unknown is the honest fallback)")
	}
	if again := Detect(); again != f {
		t.Errorf("Detect is not stable across calls:\n first: %s\nsecond: %s", f, again)
	}
	if got := Default.Detect(); got != f {
		t.Errorf("Default.Detect() = %s, want %s", got, f)
	}
}

func TestDetectArchFlags(t *testing.T) {
	f := Detect()
	if want := runtime.GOARCH == "amd64"; f.AMD64 != want {
		t.Errorf("AMD64 = %t, want %t (GOARCH=%s)", f.AMD64, want, runtime.GOARCH)
	}
	if want := runtime.GOARCH == "arm64"; f.ARM64 != want {
		t.Errorf("ARM64 = %t, want %t (GOARCH=%s)", f.ARM64, want, runtime.GOARCH)
	}
	if f.AMD64 && f.ARM64 {
		t.Error("AMD64 and ARM64 are both set")
	}
	if f.AMD64 != f.Intel && runtime.GOARCH != "386" {
		t.Errorf("Intel = %t, AMD64 = %t: x86 feature block should apply exactly on amd64/386", f.Intel, f.AMD64)
	}
	// HasASIMD ("always available" on ARMv8) is what NEON maps to.
	if f.ARM64 && !f.NEON {
		t.Error("NEON is false on arm64, but Advanced SIMD is architecturally mandatory")
	}
}

func TestString(t *testing.T) {
	s := Detect().String()
	if !strings.Contains(s, runtime.GOARCH) {
		t.Errorf("String() %q does not mention GOARCH %q", s, runtime.GOARCH)
	}
	for _, key := range []string{"avx2=", "avx512f=", "fma3=", "neon=", "sve2=", "cpus=", "vendor="} {
		if !strings.Contains(s, key) {
			t.Errorf("String() %q missing %q", s, key)
		}
	}
}

// TestAVX2Host pins the host measured by poc/simd (AMD Ryzen 5 5600H: AVX2 +
// FMA3, no AVX-512). It is amd64-only and skipped everywhere else.
func TestAVX2Host(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("AVX2 host assertion is amd64-only")
	}
	f := Detect()
	if !f.AVX2 {
		t.Fatalf("AVX2 is false on this amd64 host, expected true: %s", f)
	}
	if !f.FMA3 {
		t.Errorf("FMA3 is false on this AVX2 host: %s", f)
	}
	if !f.HasAVX2Plus() {
		t.Errorf("HasAVX2Plus() = false with AVX2+FMA3: %s", f)
	}
	if f.AVX512F {
		t.Logf("AVX-512F present, host differs from the poc/simd measurement: %s", f)
	}
}

func TestHasAVX2Plus(t *testing.T) {
	cases := []struct {
		name string
		f    Features
		want bool
	}{
		{"none", Features{}, false},
		{"avx2 only", Features{AVX2: true}, false},
		{"avx2+fma3", Features{AVX2: true, FMA3: true}, true},
		{"avx512f", Features{AVX512F: true}, true},
	}
	for _, c := range cases {
		if got := c.f.HasAVX2Plus(); got != c.want {
			t.Errorf("%s: HasAVX2Plus() = %t, want %t", c.name, got, c.want)
		}
	}
}
