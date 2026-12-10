//go:build faust_vulkan

package main

import (
	"fmt"
	"os"

	"faust/internal/vkbackend"
)

// The probe is registered at init so `faust devices` can report real Vulkan
// devices whenever the binary is built with the faust_vulkan tag.
func init() {
	if err := vkbackend.Register(); err != nil {
		fmt.Fprintln(os.Stderr, "faust: Vulkan probe:", err)
	}
}
