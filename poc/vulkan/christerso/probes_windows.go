//go:build windows

package main

import (
	"fmt"
	"os"
)

// run reports the Windows loader verdict. The binding cannot be built here, so
// no probe can execute; the exact evidence is printed instead of a guess.
func run(shaderPath string) int {
	fmt.Println("P0 loader: BLOCKED - github.com/christerso/vulkan-go does not compile on windows/amd64")
	fmt.Println("  vulkan/loader.go:24 opens only \"libvulkan.so.1\", then \"libvulkan.so\" via purego.Dlopen.")
	fmt.Println("  go build github.com/christerso/vulkan-go/vk, verbatim:")
	fmt.Println("  # github.com/christerso/vulkan-go/vulkan")
	fmt.Println(`  C:\Users\LENOVO\go\pkg\mod\github.com\christerso\vulkan-go@v0.0.0-20260618152204-bff25e5b7646\vulkan\loader.go:25:19: undefined: purego.Dlopen`)
	fmt.Println(`  C:\Users\LENOVO\go\pkg\mod\github.com\christerso\vulkan-go@v0.0.0-20260618152204-bff25e5b7646\vulkan\loader.go:25:39: undefined: purego.RTLD_NOW`)
	fmt.Println(`  C:\Users\LENOVO\go\pkg\mod\github.com\christerso\vulkan-go@v0.0.0-20260618152204-bff25e5b7646\vulkan\loader.go:25:55: undefined: purego.RTLD_GLOBAL`)
	if st, err := os.Stat(`C:\Windows\System32\vulkan-1.dll`); err == nil {
		fmt.Printf("  note: %s exists (%d bytes) but the binding never tries vulkan-1.dll\n", st.Name(), st.Size())
	}
	fmt.Println("P1..P6: BLOCKED - no instance or device can be created without a loader")
	fmt.Println("verdict: R2 PROVEN - loader support is Linux-only (libvulkan.so.1)")
	return 2
}
