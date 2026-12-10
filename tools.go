//go:build tools

// Pin file: keeps Phase-0 dependency versions in go.mod across `go mod tidy`
// until the packages that genuinely import them land (cpufeat, mmapx,
// ggufx, vkbackend, native, bench). Remove entries as real imports replace
// them. Never built into normal binaries (custom `tools` tag).
package faust

import (
	_ "github.com/abrander/gguf"
	_ "github.com/bbredesen/go-vk"
	_ "github.com/christerso/vulkan-go"
	_ "github.com/ebitengine/purego"
	_ "github.com/edsrzf/mmap-go"
	_ "golang.org/x/sys/cpu"
	_ "gonum.org/v1/gonum/mat"
	_ "google.golang.org/protobuf/proto"
)
