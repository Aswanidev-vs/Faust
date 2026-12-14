```
███████╗ █████╗ ██╗   ██╗ ███████╗ ████████╗
██╔════╝██╔══██╗██║   ██║ ██╔════╝ ╚══██╔══╝
█████╗  ███████║██║   ██║ ███████╗    ██║
██╔══╝  ██╔══██║██║   ██║ ╚════██║    ██║
██║     ██║  ██║╚██████╔╝ ███████║    ██║
╚═╝     ╚═╝  ╚═╝ ╚═════╝  ╚══════╝    ╚═╝
```

# Faust — High-Performance Go Inference Engine

Faust is an independent, Go-primary inference engine targeting Go 1.27.1+, providing a modular,
extensible architecture
— not a wrapper around any existing runtime. The objective is to build an independent execution
runtime, tensor engine, memory manager, kernel system, and hardware abstraction layer.

- **Primary GPU backend:** Vulkan (optional accelerator; CPU backend is the unconditional baseline).
- **Supported model ecosystems:** GGUF, ONNX, Safetensors (+ Hugging Face `config.json`).
- **Target platforms:** Windows, Linux, macOS · AMD64, ARM64 (WASM builds possible).

> Status: **Phases 0–3 complete** (CPU decode on GGUF/Safetensors, public API, KV cache, sampling);
> Phases 4–8 partially landed (SIMD/quant kernels, Vulkan device manager, ONNX frontend, audio +
> media, prefix-sharing forks); Phase 9 in progress. See [`phase.md`](phase.md) for the tracker and
> [`ARCHITECTURE.md`](ARCHITECTURE.md) for the blueprint.

## Quick start

```go
eng, err := faust.Open(faust.WithMemoryBudget(1 << 30))
m, err := eng.LoadModel(ctx, "tiny.gguf")
s, err := m.NewSession(faust.WithContextLength(2048),
    faust.WithSampling(faust.Sampling{Temperature: 0.8, TopK: 40, TopP: 0.95, Seed: 1}))
err = s.Generate(ctx, "Once upon a time", func(tok faust.Token) error {
    fmt.Print(tok.Text)
    return nil
})
```

Weights currently decode to F32 at load (quantized residency lands with the Phase 4 kernels).
`Sampling{Temperature: 0}` is greedy and fully deterministic; a non-zero `Seed` makes stochastic
sampling reproducible. One `Session` per goroutine: sessions are isolated, the `Model` is shared.
`Session.Fork` shares the KV prefix copy-on-write for branching continuations.

---

## Is it really pure Go? (CGO / FFI status)

The default CPU engine is **pure Go, CGO-free**: `go list` reports zero cgo files in the
main module and `CGO_ENABLED=0 go build ./...` succeeds on windows/linux/darwin, amd64/arm64.
The only external deps in the default binary are pure-Go (`cobra`, `pflag`, `mousetrap`,
`mmap-go`, `x/sys`, `gonum`, `protobuf`, `abrander/gguf`).

- `purego` is used only by the optional Vulkan binding on platforms without CGO, behind
  `-tags faust_vulkan`; the default build never imports it.
- `faust_native` (purego/CGO accelerators) is a reserved tag with no implementation yet.
- `poc/ffi` is a **throwaway benchmark module** (own `go.mod`) that measured CGO vs purego
  in Phase 0; it never ships.
- `CGO_ENABLED=1` appears only in CI's `-race` job, because the race detector needs cgo.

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

## Prompting

The library API runs models on raw text. For chat models such as LFM3, callers using
`Session.Generate` must wrap input in the model's chat template. The CLI detects LFM3 and
applies the single-turn ChatML template automatically; an explicit template is preserved.
A minimal LFM3 user turn looks like:

```text
<|startoftext|><|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
<think>
```

Omit `--prompt` in a terminal to enter one line after the `> ` prompt. Use `--think=false`
to disable reasoning (emits an empty thinking block) and `--verbose` to print diagnostics.
Sampling flags (`--temp`, `--top-k`, `--top-p`, `--seed`) control generation as usual.

- **Memory:** GC stays on; a soft `SetMemoryLimit` (plus `GOGC=200` when a budget is set)
  bounds the heap. Weights are mmap'd (outside the heap limit, bounded by Faust itself),
  activations come from a cap-bounded arena and a hard-capped tensor pool, and the KV cache
  is block-paged with refcounted copy-on-write sharing (`Session.Fork`). Arena over-cap,
  pool overflow and double-return are errors, never panics or unbounded growth.
- **Zero-alloc hot paths:** every scalar kernel asserts `AllocsPerRun == 0`, as do the graph
  executor, the Go-tier quantized kernels and the decode `Run` loop. The optional native
  (purego `SyscallN`) tier allows exactly 1 alloc per matvec for its argument slice.
- **Performance:** measured on this host (Ryzen 5 5600H, 1024×1024 MatVec): scalar
  2.01 ms → SIMD dot 0.71 ms (2.8×) → SIMD+4-worker 0.36 ms (5.6×). Quantized decode uses
  llama.cpp-style integer vec_dot kernels (activations quantized once to Q8_0/Q8_K int8
  blocks, weights dotted via AVX2 `maddubs` — see `internal/quant/q8act.go` and
  `internal/native/csrc/faustkern.c`, build with `make native`): Q4_0 7680×2048 matvec
  3.63 ms → 1.76 ms single-thread, 0.53 ms at 8 workers; end-to-end on the bundled
  LFM3-1.7B-Q4_0: 2.2 tok/s → 13.2 tok/s decode at default settings (pure-Go fallback:
  1.3 tok/s). No Faust-vs-llama.cpp B11 claim is made until that harness archives a run
  against the external binary (see `phase.md`).
- **GPU offload (optional, Vulkan):** build with `-tags faust_vulkan` (needs a C toolchain
  for the go-vk binding) and run with `--gpu-layers N` (`-1` = last layers fitting the
  VRAM budget, output matrix included; weights stay mmap'd on CPU and get a device-local
  copy). Measured on this host's GTX 1650: decode ~11 tok/s vs CPU ~15–27 tok/s, prompt
  processing ~17 vs ~15–31 tok/s — i.e. offload is currently **not** a throughput win here
  (per-matvec submit overhead + ALU-bound in-shader unpack; activations are device-local
  with host staging copies, weights are uploaded packed). It is the correct plumbing for
  stronger GPUs and future graph-batched submission; CPU remains the default placement.
- **Goroutines:** the engine has exactly one spawn site (parallel MatVec row split), and
  every worker is joined before return; goleak runs in the kernel package's `TestMain`, so
  any leak fails the suite. Sessions are not goroutine-safe by design: one `Session` per
  goroutine, shared read-only `Model`.
- **Runtime tuning (llama.cpp-style knobs):** allocation and execution can be tailored per
  deployment. Library: `faust.WithMemoryBudget(bytes)`, `faust.WithGCPercent(p)`,
  `faust.WithContextLength(n)`, `faust.WithThreads(n)`, `faust.WithKVBlockTokens(n)`.
  CLI: `faust run model.gguf --threads 8 --block-tokens 16 --context 4096
  --memory-budget 2147483648 --gc-percent 200`. Tuning never changes generated tokens
  (invariant-tested); the thread default is all logical CPUs capped at 16 (like
  llama.cpp's decode threadpool), GC always on.
- **Don't know what to pick?** `faust tune model.gguf` prints the machine/model facts,
  estimates KV-cache and scratch sizes for a context, and ends with a ready-to-paste
  `faust run` flag line. Every number is either from the model metadata or a labeled
  heuristic (`--ram-gb N` adds a budget sanity check).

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
├── models/                     adapters: llama, qwen, mistral, gemma, …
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

# Make targets: build | build-cli | run | devices | inspect | test | test-race
#               test-simd | bench | bench-b11 | vulkan | test-vulkan | clean
make build-cli            # bin/faust.exe + bin/faust-bench.exe
make run ARGS=version     # go run ./cmd/faust <ARGS>
make run ARGS="run tiny.gguf --prompt hello --max-new 16 --temp 0"
make devices              # CPU + Vulkan devices
make inspect MODEL=tiny.gguf
make bench                # kernel microbenchmarks
make bench-b11 MODEL=tiny.gguf

# Run tests
go test ./...

# With experimental SIMD (required for kern SIMD tiers)
GOEXPERIMENT=simd go test ./internal/kern/...

# CLI (Cobra: version, devices, inspect, run)
go run ./cmd/faust version
go run ./cmd/faust devices --json
go run ./cmd/faust inspect tiny.gguf --names
go run ./cmd/faust run tiny.gguf --prompt "Once upon a time" --max-new 16 --temp 0
go run ./cmd/faust run LFM3-1.7B-QAD-Q4_0.gguf --threads 8 --block-tokens 16 --context 4096 --think=false --verbose

# Benchmarks: kernel microbenchmarks + B11 end-to-end harness
go test ./internal/kern -bench=. -benchmem
go run ./cmd/faust-bench -model tiny.gguf -reps 3 -out b11.json

# Experimental SIMD tier differential tests
GOEXPERIMENT=simd go test ./internal/kern/...

# Vulkan device enumeration (hardware-dependent)
go run -tags faust_vulkan ./cmd/faust devices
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

Faust is mid-stage (Phases 0–3 complete, later phases partial). Contributions welcome, but please read
`docs/contract.md` (coding rules, import boundaries, build tags) and `ARCHITECTURE.md` §4
(package ownership) before touching code. Every kernel must ship a scalar oracle + fuzz/race/bench.
No pickle loading in-process, ever.

---

## License

To be determined. Dependency licenses are recorded in `ARCHITECTURE.md` §16–17 (all candidate
libraries are MIT/Apache-2.0/BSD-3-Clause; FFmpeg is subprocess-only GPL/LGPL).
