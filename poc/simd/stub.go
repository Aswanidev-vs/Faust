//go:build !goexperiment.simd

// Stub so `go list`, `go build ./...` and `go vet ./...` work without the
// experimental SIMD packages (some Go versions report "build constraints
// exclude all Go files" as a hard error for an empty package). The real PoC
// builds with GOEXPERIMENT=simd; see RESULTS.md and main.go.
package main

import "fmt"

func main() {
	fmt.Println("poc/simd requires GOEXPERIMENT=simd (see RESULTS.md)")
}
