package hw

import (
	"runtime"
	"testing"
)

func TestInfo(t *testing.T) {
	got := Info()
	if got.GOOS != runtime.GOOS {
		t.Errorf("GOOS = %q, want %q", got.GOOS, runtime.GOOS)
	}
	if got.GOARCH != runtime.GOARCH {
		t.Errorf("GOARCH = %q, want %q", got.GOARCH, runtime.GOARCH)
	}
	if got.NumCPU != runtime.NumCPU() {
		t.Errorf("NumCPU = %d, want %d", got.NumCPU, runtime.NumCPU())
	}
	if got.Model == "" {
		t.Error("Model must never be empty (unknown is the honest fallback)")
	}
	if got.Features.LogicalCPUs != runtime.NumCPU() {
		t.Errorf("Features.LogicalCPUs = %d, want %d", got.Features.LogicalCPUs, runtime.NumCPU())
	}
	if got.Features.AMD64 != (runtime.GOARCH == "amd64") {
		t.Errorf("Features.AMD64 = %t with GOARCH %s", got.Features.AMD64, runtime.GOARCH)
	}
}
