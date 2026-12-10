//go:build windows && !cgo

// nocgo_kernel.go - purego-only build (CGO_ENABLED=0). The CGO path is
// unavailable, so B1/B3 report the purego numbers only. Kept in lockstep with
// cgo_kernel.go so bench_test.go compiles unchanged under both settings.
package ffi

import "github.com/ebitengine/purego"

// CGOAvailable reports whether the CGO path was compiled in.
const CGOAvailable = false

// HasCGO is CGOAvailable as a value usable in if/for conditions.
var HasCGO = CGOAvailable

// CGOEmptyCall is a stub: no cgo in this build.
func CGOEmptyCall() {}

// CGODotI8 is a stub: no cgo in this build.
func CGODotI8(a, b []int8) int32 { return 0 }

// CGOCallCB is a stub: no cgo in this build.
func CGOCallCB(fn uintptr, arg, times int64) int64 { return 0 }

// CGODotQ8_0 is a stub: no cgo in this build.
func CGODotQ8_0(x, y []byte, nblocks int) float32 { return 0 }

// NewCallback returns a C-callable pointer to fn.
func NewCallback(fn func(int64) int64) uintptr {
	return purego.NewCallback(fn)
}
