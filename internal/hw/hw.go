// Package hw is Faust's hardware-abstraction layer: device enumeration and
// capability probes shared by CPU/Vulkan dispatch (ARCHITECTURE.md §4).
package hw

import "runtime"

// CPUInfo describes the host CPU as seen by the Go runtime.
type CPUInfo struct {
	GOOS      string `json:"goos"`
	GOARCH    string `json:"goarch"`
	NumCPU    int    `json:"num_cpu"`
	NumGoroot int    `json:"-"`
}

// Info returns runtime CPU information. Stub: feature-level detail
// (AVX/NEON/etc.) arrives with internal/cpufeat (§7.2).
func Info() CPUInfo {
	return CPUInfo{
		GOOS:   runtime.GOOS,
		GOARCH: runtime.GOARCH,
		NumCPU: runtime.NumCPU(),
	}
}
