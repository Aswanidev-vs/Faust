//go:build windows

// status.go - human-readable status for the cmd/ffi program: kernel.dll
// location, build mode, and whether the Q8_0 paths agree.
package ffi

import (
	"fmt"
	"io"
	"unsafe"
)

// Status loads kernel.dll and writes a short report to w.
func Status(w io.Writer) error {
	if err := LoadKernel(); err != nil {
		return err
	}
	mode := "purego only (CGO_ENABLED=0)"
	if HasCGO {
		mode = "purego + cgo"
	}
	fmt.Fprintf(w, "kernel.dll : %s\n", dllPath)
	fmt.Fprintf(w, "build mode : %s\n", mode)

	t := B3Tensors[4096]
	scalar := dotQ8_0Scalar(t.X, t.Y, t.Blocks)
	puregoV := pureDotQ8_0(unsafe.Pointer(&t.X[0]), unsafe.Pointer(&t.Y[0]), int64(t.Blocks))
	fmt.Fprintf(w, "dot_q8_0   : n=4096 scalar=%v purego=%v match=%v\n", scalar, puregoV, scalar == puregoV)
	if HasCGO {
		cgoV := CGODotQ8_0(t.X, t.Y, t.Blocks)
		fmt.Fprintf(w, "             cgo=%v match=%v\n", cgoV, scalar == cgoV)
	}

	pureEmptyCall()
	if HasCGO {
		CGOEmptyCall()
		fmt.Fprintln(w, "empty_call : purego+cgo ok")
	} else {
		fmt.Fprintln(w, "empty_call : purego ok")
	}

	fmt.Fprintln(w, "\nbenchmarks (B1-B3):")
	fmt.Fprintln(w, "  go test -bench . -benchmem -count=3 -run '^$'")
	return nil
}
