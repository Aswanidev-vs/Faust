# Faust — High-Performance Go Inference Engine

Faust is an independent, Go-primary inference engine targeting Go 1.27.1+. It aims to match or
surpass llama.cpp on selected GGUF LLM workloads while providing a modular, extensible architecture
— not a wrapper around any existing runtime. The objective is to build an independent execution
runtime, tensor engine, memory manager, kernel system, and hardware abstraction layer.

- **Primary GPU backend:** Vulkan (optional accelerator; CPU backend is the unconditional baseline).
- **Supported model ecosystems:** GGUF, ONNX, Safetensors (+ Hugging Face `config.json`).
- **Target platforms:** Windows, Linux, macOS · AMD64, ARM64 (WASM builds possible).

> Status: **Phase 0 complete, Phase 1 ~75% complete.** See [`phase.md`](phase.md) for the full
> phase tracker and [`ARCHITECTURE.md`](ARCHITECTURE.md) for the engineering blueprint.

---

## Why Faust

- **Independent runtime.** Faust is its own tensor engine, graph IR, optimizer, planner, kernel
  registry, and backends. It is not a Go binding to llama.cpp, ONNX Runtime, or any other
  executor.
- **Go-first, low-level where it matters.** The majority of the codebase is pure Go. Native code
  (CGO, purego, assembly) is isolated behind internal interfaces and must earn its place by
  benchmark.
- **Performance without giving up safety.** Custom arena allocators, bounded tensor pools,
  zero-copy mmap weights, fused quantized kernels, SIMD tiers, and Vulkan offload — with explicit
  ownership and lifetimes, safe public APIs, and GC that stays on (no per-goroutine disable).
- **Honest claims.** Every performance statement is gated by a reproducible benchmark
  (`internal/bench` + `cmd/faust-bench`). Unknown facts stay `unknown` rather than being guessed.

---

## Project layout

```
faust/                          module root; package faust = public SDK
├── faust.go                    Engine, Model, Session, options (public surface)
├── go.mod                      pins (Go 1.27.x, x/sys, purego, mmap-go, protobuf, gonum, …)
├── internal/
│   ├── hw/                     HAL: device enumeration + capability probe
│   ├── cpufeat/                CPU feature detection (golang.org/x/sys/cpu)
│   ├── tensor/                 DType, Shape, Tensor/View, layouts, bounds validation
│   ├── ir/                     Graph, Node, Op registry, quantized tensor metadata
│   │   └── opt/                shape propagation, DCE, fusion annotation
│   ├── plan/                   placement, partitioning, buffer/pipeline planning
│   ├── kern/                   kernel registry + implementations (build-tagged tiers)
│   ├── quant/                  GGML block registry + fused kernels
│   ├── memarena/               custom arena (heap slabs + mmap arenas) ✅
│   ├── tensorpool/             bounded per-session tensor buffer pool ✅
│   ├── mmapx/                  edsrzf/mmap-go wrapper (size guard, madvise, Close) ✅
│   ├── format/                 ggufx, onnxfront, safetensors, hfconfig, onnxproto
│   ├── tokenizer/              HF tokenizer.json, SentencePiece, GGUF builder
│   ├── kvcache/                KV blocks, prefix sharing, paged layout
│   ├── session/                session lifecycle, streaming, cancellation
│   ├── vkbackend/              device manager, suballocator, descriptor pool, pipeline cache
│   ├── native/                 FFI boundary (purego default, optional CGO)
│   ├── media/                  ffmpeg/ffprobe subprocess lifecycle
│   ├── audio/ vision/          STFT/mel, image preprocessing on tensor engine
│   └── bench/                  llama.cpp comparison harness
├── arch/                       adapters: llama, qwen, mistral, gemma, …
├── cmd/
│   ├── faust/                  CLI: inspect model, run inference, list devices
│   ├── faust-bench/            benchmark runner (§14)
│   └── faust-convert/          offline .pt/.bin → Safetensors/GGUF (pickle never in-process)
├── poc/                        throwaway Phase-0 PoCs (simd, ffi, vulkan, misc)
├── testdata/                   fixture models, fuzz seeds
└── docs/                       contract, research (R1–R4), phase gate
```

---

## Build & run

Prerequisites: Go 1.27.x, CGO toolchain (gcc) for dev builds.

```sh
# Build (CPU-only, CGO-free release config)
go build ./...

# Run tests
go test ./...

# With experimental SIMD (required for kern SIMD tiers)
GOEXPERIMENT=simd go test ./internal/kern/...

# CLI
go run ./cmd/faust version
go run ./cmd/faust devices

# Benchmarks
go test ./poc/misc/ -bench=. -benchmem -count=3
```

Build tags: `faust_vulkan` (Vulkan backend), `faust_native` (purego/CGO accelerators),
`faust_daulet` (CGO tokenizer fallback oracle), `tools` (pin file). Default build must
compile and run CPU-only.

---

## Key decisions (verified via Context7 + local probes)

| Area | Decision |
|---|---|
| SIMD | `simd`/`simd/archsimd` behind `GOEXPERIMENT=simd`; scalar fallback mandatory; isolated in `internal/kern` |
| CPU detection | `golang.org/x/sys/cpu` (primary); klauspost/cpuid behind interface |
| Quantization | Custom fused kernels (no Go library exists — verified negative); Gonum as test oracle |
| Vulkan | bbredesen/go-vk (primary, PoC-verified on Windows both GPUs); christerso/vulkan-go rejected (Linux-only loader) |
| GGUF | abrander/gguf behind Faust validation wrapper |
| ONNX | `google.golang.org/protobuf` + Faust-generated bindings from canonical `onnx.proto` |
| Safetensors | Custom reader (~200 lines stdlib Go) with sharding + dtype reject-lists |
| mmap | edsrzf/mmap-go behind `mmapx` (zero-copy tensor views) |
| FFI | purego default; CGO only if Phase-0 benchmark proves ≥2× at row granularity |
| Memory | Custom arena (Go `arena` experiment rejected) + bounded tensor pool; GC stays on; `SetMemoryLimit` always set |
| FFT | Gonum `dsp/fourier` (correct ≤1e-9 vs naive DFT, 0 allocs) |
| Media | FFmpeg/ffprobe subprocess (GPL stays out of the process) |
| Tokenizers | Custom HF/SP/GGUF readers; tiktoken-go with offline loader |

---

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — full engineering blueprint (20 deliverables, Phases 0–9).
- [`phase.md`](phase.md) — phase tracker (completed + pending).
- [`docs/contract.md`](docs/contract.md) — shared Phase-0/1 contract (pins, coding rules, build tags, benchmark schema).
- [`docs/research/`](docs/research/) — R1–R4 verified evidence (SIMD/quant, Vulkan, formats, FFI/memory/media).
- [`docs/PHASE0-GATE.md`](docs/PHASE0-GATE.md) — Phase 0 gate decisions.

---

## Contributing / status

Faust is early-stage (Phase 1 in progress). Contributions welcome, but please read
`docs/contract.md` (coding rules, import boundaries, build tags) and `ARCHITECTURE.md` §4
(package ownership) before touching code. Every kernel must ship a scalar oracle + fuzz/race/bench.
No pickle loading in-process, ever.

---

## License

To be determined. Dependency licenses are recorded in `ARCHITECTURE.md` §16–17 (all candidate
libraries are MIT/Apache-2.0/BSD-3-Clause; FFmpeg is subprocess-only GPL/LGPL).
