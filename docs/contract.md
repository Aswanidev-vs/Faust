# Faust — Shared Phase-0/1 Contract

> THE shared contract for all Phase-0/1 agents. Source of truth for layout,
> ownership, and conventions. Derived from `ARCHITECTURE.md` §4 (layout),
> §14 (benchmarks), §16–17 (pins). Where this file and ARCH disagree, ARCH
> wins; report the drift, don't silently diverge.

- **Status:** Phase 0 scaffold. CPU backend is the unconditional baseline;
  Vulkan is optional and PoC-gated (ARCH §9, gate P1–P10 in `poc/vulkan/`).
- **Module:** `faust` · **Go:** 1.27 (host go1.27.5 windows/amd64).

## 1. Module layout (ARCH §4)

| Path | Owner (Phase 0/1) | Notes |
|---|---|---|
| `faust.go` (root `package faust`) | session-agent | Public SDK only later; not created in Phase 0 scaffold |
| `go.mod` / `go.sum` | scaffold-agent (Phase 0) | Pins below; `go mod tidy` after creation |
| `tools.go` (build tag `tools`) | scaffold-agent | Blank-import pin file; remove per-dep as real imports land |
| `cmd/faust/` | scaffold-agent, then cli-agent | `version`, `devices` subcommands; later inspect/run |
| `cmd/faust-bench/` | bench-agent | §14 harness runner (B1–B11); stub in Phase 0 |
| `cmd/faust-convert/` | format-agent | Offline `.pt`/`.bin` → Safetensors/GGUF; pickle never in-process |
| `internal/hw/` | scaffold-agent, then hw-agent | HAL: enumeration + capability probe; stub in Phase 0 |
| `internal/cpufeat/` | cpu-agent | Wraps `golang.org/x/sys/cpu` behind interface |
| `internal/tensor/`, `internal/ir/`, `internal/ir/opt/`, `internal/plan/` | core-agent | Tensor/IR/planner |
| `internal/kern/` | kern-agent (owns tier files) | Registry + scalar oracle first; SIMD tiers per §7.2 |
| `internal/quant/` | kern-agent | GGML block registry, fused kernels |
| `internal/memarena/`, `internal/tensorpool/`, `internal/mmapx/` | mem-agent | §8 memory manager |
| `internal/format/ggufx/` | format-agent | Validation wrapper over `abrander/gguf` |
| `internal/format/onnxfront/`, `internal/format/onnxproto/` | format-agent | Protobuf + generated bindings |
| `internal/format/safetensors/`, `internal/format/hfconfig/` | format-agent | Custom reader + stdlib json config |
| `internal/tokenizer/` | format-agent | HF json / SentencePiece / GGUF KVs |
| `internal/kvcache/`, `internal/session/` | core-agent | §11 runtime |
| `internal/vkbackend/` | vulkan-agent | Only importer of Vulkan bindings; PoC-gated |
| `internal/native/` | kern-agent | Only importer of purego/CGO |
| `internal/media/`, `internal/audio/`, `internal/vision/` | media-agent | FFmpeg subprocess boundary; stdlib image |
| `internal/bench/` | bench-agent | llama.cpp comparison harness (§14) |
| `models/llama|qwen|mistral|gemma/` | core-agent | Model adapters (§11) |
| `testdata/` | fixture owner per format | Tiny fixtures + fuzz seeds |
| `poc/simd/`, `poc/vulkan/` | poc-agents | Throwaway PoCs; conclusions promote to `docs/`, code does not ship |
| `docs/contract.md` | scaffold-agent (this file) | Amend only with parent coordination |

Directories are created by the owning agent when its first file lands; the
layout above is the reservation. **No two agents edit the same file.**
Disjoint ownership per row. If your change needs another owner's file, stop
and report — the parent sequences it.

## 2. Pinned dependencies (ARCH §16–17, resolved 2026-12-10 host)

Exact tags where they exist (`go get <mod>@<tag>`); untagged libraries pinned
by commit via `@latest` pseudo-version. Re-verify at adoption — pins age.

| Module | Version | Source |
|---|---|---|
| `golang.org/x/sys` | v0.51.0 | tag |
| `github.com/ebitengine/purego` | v0.11.3 | tag |
| `github.com/edsrzf/mmap-go` | v1.2.0 | tag |
| `google.golang.org/protobuf` | v1.36.12 | tag (stable; v1.37.0-rc.1 exists, not adopted) |
| `gonum.org/v1/gonum` | v0.17.0 | tag |
| `github.com/bbredesen/go-vk` | v1.4.366-0.4.0 | tag (Vulkan fallback primary) |
| `github.com/christerso/vulkan-go` | v0.0.0-20260618152204-bff25e5b7646 | **NO tags** — pin commit `bff25e5b7646` in `poc/vulkan/christerso/go.mod` only; rejected as primary (ARCH §9.1), not a main-module dependency |
| `github.com/abrander/gguf` | v0.0.0-20261020084301-b2659dbc8957 | **NO tags** — pin commit `b2659dbc8957` |

Not pinned in Phase 0 (add only with a benchmark/PoC decision): `klauspost/cpuid/v2`,
`gpustack/gguf-parser-go`, `pkoukk/tiktoken-go`, `daulet/tokenizers`,
`eliben/go-sentencepiece`, `u2takey/ffmpeg-go`.

## 3. Coding rules

1. **gofmt everything.** CI fmt-check is blocking. `go vet ./...` clean.
2. **Scalar-oracle-first.** Every kernel ships a plain-Go scalar implementation
   (the oracle); SIMD/Vulkan/native tiers are differential-tested against it.
   No kernel merges without its scalar tier and test.
3. **No hot-path allocations in `internal/kern`.** Kernels write into
   caller-provided arena/pool buffers; assert `testing.AllocsPerRun == 0` on
   hot paths (ARCH §7.4, §8). Allocation policy lives in `internal/memarena` /
   `internal/tensorpool`, never ad-hoc `make` in kernels.
4. **`unsafe` quarantine.** Only inside `internal/kern` leaf files,
   `internal/memarena`/`mmapx` boundaries, `internal/native`,
   `internal/vkbackend` (ARCH §15). Nowhere else. Public API (`package faust`)
   is safe by construction: no `unsafe`, no raw mapped slices escape `Close`.
5. **Import boundaries (CI-enforced later, ARCH §4):** only `internal/native`
   imports purego/CGO; only `internal/kern` leaves import `simd`/`archsimd`;
   only `internal/vkbackend` imports Vulkan bindings; only `internal/format/*`
   imports format libraries.
6. **Untrusted input = parsers.** Cap before allocate, overflow-check in u64
   before slicing, fuzz every parser (ARCH §15). No pickle loading in-process,
   ever; sniff and reject pickle magic.
7. **GC stays on** (ARCH §8): never `SetGCPercent(-1)` in production paths; a
   soft `debug.SetMemoryLimit` budget is always set. `sync.Pool` is scratch
   `[]byte` only, never owning tensors. Native handles released by explicit
   `Close()`; `runtime.AddCleanup` net only, never finalizers.
8. **No invented facts.** Unknown stays `unknown` and routes to a PoC/benchmark
   gate (ARCH §1 honesty rule). Performance claims need a committed harness run
   + archived JSON (§14).

## 4. Build tags & experiments

| Tag / knob | Meaning |
|---|---|
| `faust_vulkan` | Vulkan backend (`internal/vkbackend`). Default build must compile and run CPU-only. |
| `faust_native` | purego/CGO accelerators (`internal/native`). |
| `faust_daulet` | CGO tokenizer fallback (test oracle; §6.5). |
| `tools` | Pin-file only (`tools.go`); never in shipped builds. |
| `GOEXPERIMENT=simd` | Gates `simd`/`archsimd` imports inside `internal/kern` only. Experimental, no Go 1 compat promise (ARCH §7.1). Scalar tier must build/pass without it. |

## 5. Benchmark JSON schema (ARCH §14)

Every `faust-bench` / harness run emits one JSON document. Machine profile is
mandatory — a result without it is not comparable.

```json
{
  "machine": {
    "cpu": "…model…",
    "ram_gb": 0,
    "gpu": "…name/driver…",
    "os": "windows/amd64",
    "go": "go1.27.5",
    "git_sha": "…"
  },
  "bench": "B1",
  "results": {
    "load_ms": 0, "ttft_ms": 0,
    "prompt_tok_per_s": 0, "gen_tok_per_s": 0,
    "inter_token_ms_p50": 0,
    "peak_rss_mb": 0, "peak_vram_mb": 0,
    "cpu_pct": 0, "gpu_pct": 0,
    "gc_runs": 0, "alloc_mb_per_tok": 0
  },
  "reps": 3,
  "median": true
}
```

Rules: ≥3 reps, median reported, warm-up excluded, raw JSON archived next to
the harness output. Phase-0 list: **B1** CGO-vs-purego overhead · **B2** purego
callback round-trip · **B3** Q8_0 dot Go-SIMD vs purego→C vs CGO→C · **B4**
arena vs `make`+GC · **B5** tensor-pool vs `sync.Pool` · **B6** Gonum FFT vs
Faust FFT · **B7** resampler vs FFmpeg CLI · **B8** GC sweep under load ·
**B9** stdlib image vs preprocessing kernel · **B10** mmap vs `os.ReadFile` ·
**B11** end-to-end vs llama.cpp. All `needs-benchmark` until measured.

## 6. Commit convention

```
phaseN(scope): summary          # scope = kern|vk|format|mem|bench|hw|cli|docs…
```

Body lists **verified facts only** (with source tag/commit where relevant)
and **test evidence** (commands run + results). Example:

```
phase0(scaffold): module faust + pinned deps + stubs

Verified: go1.27.5 windows/amd64; christerso/vulkan-go + abrander/gguf
untagged — pinned commits (contract §2). Host GPUs GTX 1650 (Vulkan
1.4.357) + AMD Radeon (1.3.260); no glslc/slangc yet.
Evidence: go build ./... ok; go vet ./... ok; go run ./cmd/faust devices
exits 0.
```

## 7. Build & test entry points

`make fmt|vet|test|test-race|bench-p0|vulkan-p0` (Makefile, Windows-first) or
`scripts/build.ps1 <target>` when `make` is absent. CI: fmt-check, vet,
`test` (CGO on), `test-race` on windows-latest + ubuntu-latest amd64,
Go 1.27.x (`.github/workflows/ci.yml`). arm64 and `GOEXPERIMENT=simd` jobs
are TODO comments there — not faked.
