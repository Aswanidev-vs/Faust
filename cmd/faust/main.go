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
		if gpus, err := hw.VulkanDevices(); err != nil {
			fmt.Printf("Vulkan: unavailable (%v)\n", err)
		} else {
			for _, g := range gpus {
				fmt.Printf("Vulkan: %s (api %s, driver %s)\n", g.Name, g.APIVersion, g.DriverVersion)
			}
		}
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\nusage: faust <version|devices>\n", os.Args[1])
		os.Exit(2)
	}
}
