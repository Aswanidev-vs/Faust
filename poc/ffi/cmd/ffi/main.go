//go:build windows

// cmd/ffi prints the FFI PoC status. Run from poc/ffi:
//
//	go run ./cmd/ffi
package main

import (
	"fmt"
	"os"

	ffi "faustpoc/ffi"
)

func main() {
	if err := ffi.Status(os.Stdout); err != nil {
		fmt.Fprintf(os.Stderr, "ffi: %v\n", err)
		os.Exit(1)
	}
}
