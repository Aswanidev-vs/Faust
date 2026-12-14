# Faust — Windows-first. Requires GNU make (chocolatey/MSYS2 present on host).
# Fallback without make: scripts/build.ps1 <target>. SHELL=cmd for native tools.
SHELL := cmd.exe
GO    ?= go
TAGS  ?=
# CLI arguments for `make run`, e.g. `make run ARGS="run tiny.gguf --prompt hi"`.
ARGS  ?= --help
BIN   ?= bin
MODEL ?=

.PHONY: all fmt vet test test-race test-simd bench bench-b11 vulkan test-vulkan build build-cli run devices inspect clean native shaders

all: fmt test

fmt:
	$(GO) fmt ./...
	$(GO) vet ./...

# fmt-check is inlined in CI (ci.yml); `make fmt` formats in place.

vet:
	$(GO) vet ./...

test:
	set CGO_ENABLED=1 && $(GO) test ./...

test-race:
	set CGO_ENABLED=1 && $(GO) test -race ./...

# Differential SIMD tier tests (experimental toolchain gate, kern only).
test-simd:
	set GOEXPERIMENT=simd && $(GO) test ./internal/kern/... -count=1

# Kernel microbenchmarks (scalar vs dot vs parallel vs blocked).
bench:
	$(GO) test ./internal/kern -run=NONE -bench=. -benchmem

# B11 end-to-end harness; needs MODEL, e.g. make bench-b11 MODEL=tiny.gguf
bench-b11:
	if "$(MODEL)"=="" (echo bench-b11 needs MODEL=path\to\model.gguf & exit /b 2)
	$(GO) run ./cmd/faust-bench -model "$(MODEL)" -reps 3 -out b11.json

# Vulkan device enumeration (hardware-dependent; needs the faust_vulkan tag).
vulkan:
	set CGO_ENABLED=1 && $(GO) run -tags faust_vulkan ./cmd/faust devices

test-vulkan:
	set CGO_ENABLED=1 && $(GO) test -tags faust_vulkan -run=Vulkan -v ./internal/vkbackend/...

# Build every package (compile check).
build:
	set CGO_ENABLED=1 && $(GO) build ./...

# Build the CLI binaries into $(BIN)/.
build-cli:
	if not exist $(BIN) mkdir $(BIN)
	$(GO) build -o $(BIN)/faust.exe ./cmd/faust
	$(GO) build -o $(BIN)/faust-bench.exe ./cmd/faust-bench

# Run the CLI; override ARGS, e.g. `make run ARGS="version"` or
# `make run ARGS="run tiny.gguf --prompt hello --max-new 16"`.
run:
	$(GO) run ./cmd/faust $(ARGS)

devices:
	$(GO) run ./cmd/faust devices

# Inspect a model container: make inspect MODEL=tiny.gguf
inspect:
	if "$(MODEL)"=="" (echo inspect needs MODEL=path\to\model & exit /b 2)
	$(GO) run ./cmd/faust inspect "$(MODEL)" --names

clean:
	if exist $(BIN) rmdir /s /q $(BIN)
	if exist b11.json del b11.json

# Vulkan compute shaders (embedded via go:embed; needs glslangValidator).
# The .spv files are committed, so this is only needed after editing .comp.
shaders:
	glslangValidator -V internal/vkbackend/shaders/matvec_q4.comp -o internal/vkbackend/shaders/matvec_q4.spv
	glslangValidator -V internal/vkbackend/shaders/matvec_q6.comp -o internal/vkbackend/shaders/matvec_q6.spv

# Optional AVX2 quantized-matvec library (purego-loaded at runtime; the
# engine falls back to pure-Go kernels when it is absent). Unix equivalent:
#   gcc -O3 -mavx2 -mfma -mf16c -shared -fPIC -o internal/native/csrc/libfaustkern.so internal/native/csrc/faustkern.c
native:
	gcc -O3 -mavx2 -mfma -mf16c -shared -o internal/native/csrc/faustkern.dll internal/native/csrc/faustkern.c
