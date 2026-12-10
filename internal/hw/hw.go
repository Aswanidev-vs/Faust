// Package hw is Faust's hardware-abstraction layer: device enumeration and
// capability probes shared by CPU/Vulkan dispatch (ARCHITECTURE.md §4).
package hw

import (
	"os"
	"runtime"

	"faust/internal/cpufeat"
)

// CPUInfo describes the host CPU. The Go runtime only knows GOOS/GOARCH/NumCPU;
// Model and Features are filled best-effort.
type CPUInfo struct {
	GOOS      string `json:"goos"`
	GOARCH    string `json:"goarch"`
	NumCPU    int    `json:"num_cpu"`
	NumGoroot int    `json:"-"`
	// Model is best-effort: no stdlib API exposes a CPU model string, so it
	// comes from FAUST_CPU_MODEL or is "unknown" (never guessed).
	Model string `json:"model"`
	// Features is the instruction-set detail from internal/cpufeat (§7.2).
	Features cpufeat.Features `json:"features"`
}

// Info returns runtime CPU information plus detected instruction-set features.
func Info() CPUInfo {
	return CPUInfo{
		GOOS:     runtime.GOOS,
		GOARCH:   runtime.GOARCH,
		NumCPU:   runtime.NumCPU(),
		Model:    cpuModel(),
		Features: cpufeat.Detect(),
	}
}

func cpuModel() string {
	if m := os.Getenv("FAUST_CPU_MODEL"); m != "" {
		return m
	}
	return "unknown"
}
