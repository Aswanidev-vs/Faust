// Phase-0 Vulkan PoC for github.com/christerso/vulkan-go (purego, no cgo).
//
// Probes: P1 device enumeration, P2 feature/limit query, P3 compute pipeline
// (shared/add.spv) + dispatch + readback, P6 memory heaps/types. Every claim is
// read from the real Vulkan API on the host that runs it; nothing is assumed.
//
// The binding is Linux-only at the loader layer (see probes_windows.go), so the
// probe bodies live in probes_linux.go and Windows gets a verdict-only stub.
package main

import (
	"flag"
	"fmt"
	"os"
	"runtime"
)

// Recorded from `go get github.com/christerso/vulkan-go@latest` on this host.
const (
	modulePath    = "github.com/christerso/vulkan-go"
	moduleVersion = "v0.0.0-20260618152204-bff25e5b7646"
	moduleCommit  = "bff25e5b7646"
)

func main() {
	shader := flag.String("shader", "../shared/add.spv", "path to the shared add.spv compute shader")
	flag.Parse()

	fmt.Printf("== christerso/vulkan-go Phase-0 PoC ==\n")
	fmt.Printf("module: %s %s (commit %s)\n", modulePath, moduleVersion, moduleCommit)
	fmt.Printf("host:   %s/%s %s\n", runtime.GOOS, runtime.GOARCH, runtime.Version())
	os.Exit(run(*shader))
}
