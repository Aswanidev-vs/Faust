//go:build windows

// b1_test.go - B1: empty-call FFI overhead.
//
// Go->Go          : an empty Go func, the floor.
// purego          : empty_call in kernel.dll, bound with RegisterLibFunc.
// CGO             : empty_call compiled into the binary (cgo build only).
//
// The claim under test is the transition cost, so the callee does nothing.
package ffi

import (
	"testing"
)

func emptyGo() {}

func BenchmarkB1EmptyGo(b *testing.B) {
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		emptyGo()
	}
}

func BenchmarkB1EmptyPurego(b *testing.B) {
	MustLoadKernel()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		pureEmptyCall()
	}
}

func BenchmarkB1EmptyCGO(b *testing.B) {
	if !HasCGO {
		b.Skip("CGO_ENABLED=0: cgo path not compiled in")
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		CGOEmptyCall()
	}
}
