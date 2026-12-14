//go:build faust_vulkan

package faust

import (
	"fmt"
	"os"

	"faust/internal/vkbackend"
)

// Registration lives here, in the public package, so library embedders
// get the Vulkan probe and GPU backend simply by building with the
// faust_vulkan tag: internal/vkbackend is internal, so no outside code
// could register it otherwise. This is the single registration site
// (cmd/faust does not register again).
func init() {
	if err := vkbackend.Register(); err != nil {
		fmt.Fprintln(os.Stderr, "faust: Vulkan backend registration:", err)
	}
}
