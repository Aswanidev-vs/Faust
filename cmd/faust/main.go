package main

import (
	"fmt"
	"os"

	"faust/internal/hw"
)

// version is overridden at build time via -ldflags "-X main.version=...".
var version = "dev"

func main() {
	if len(os.Args) < 2 {
		fmt.Println("usage: faust <version|devices>")
		return
	}
	switch os.Args[1] {
	case "version":
		fmt.Printf("faust %s (%s/%s)\n", version, hw.Info().GOOS, hw.Info().GOARCH)
	case "devices":
		c := hw.Info()
		fmt.Printf("CPU: %s/%s, %d logical CPUs\n", c.GOOS, c.GOARCH, c.NumCPU)
		fmt.Println("Vulkan: see poc/vulkan")
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\nusage: faust <version|devices>\n", os.Args[1])
		os.Exit(2)
	}
}
