# Faust Research Documents

Evidence base for [`../../ARCHITECTURE.md`](../../ARCHITECTURE.md) (link: `../ARCHITECTURE.md` if read from repo root — see note below). Each report tags every library fact **verified** (with source) or `unknown` / `needs-benchmark`; nothing unverified is asserted downstream.

| File | Scope | Key decisions extracted into ARCHITECTURE.md |
|---|---|---|
| [R1-cpu-simd-quant.md](R1-cpu-simd-quant.md) | CPU SIMD (`simd`/`archsimd`), feature detection, quantization layouts/kernels, matrix baselines | `GOEXPERIMENT=simd` + scalar fallback; `x/sys/cpu` primary detection; custom fused quant kernels (no Go lib exists); Gonum oracle-only; Gorgonia rejected |
| [R2-vulkan.md](R2-vulkan.md) | Vulkan bindings, shader toolchain, VMA, fallback binding, platform caveats, PoC gate P1–P10 | `christerso/vulkan-go` primary-conditional (Linux-loader caveat); `bbredesen/go-vk` fallback; Slang `slangc`; Faust-owned VMA suballocator; P1–P10 gate |
| [R3-model-formats.md](R3-model-formats.md) | GGUF/ONNX/Safetensors parsers, mmap, tokenizers, HF `config.json`, security notes | `abrander/gguf` behind validation wrapper; protobuf + Faust-generated ONNX bindings; custom Safetensors reader; `edsrzf/mmap-go`; custom tokenizers + offline `pkoukk/tiktoken-go` |
| [R4-ffi-memory-media.md](R4-ffi-memory-media.md) | FFI (CGO/purego/asm), GC/arena strategy, CPU detection, audio/image/video, testing, Phase-0 benchmark list B1–B11 | purego-vs-CGO benchmark decision (B1–B3); custom arena (`arena` experiment rejected); `SetMemoryLimit` GC strategy; Gonum FFT primary-pending (B6); FFmpeg subprocess for media |

**Synthesis:** [ARCHITECTURE.md](../../ARCHITECTURE.md) — 20 sections mirroring PRD §13 (`prd.md` at repo root), with §16 consolidating the R1–R4 §4D comparison tables and §19 Phases 0–9 carrying per-phase deliverables/dependencies/challenges/testing/exit criteria/deferred features.

> Path note: from this file (`docs/research/README.md`), the architecture doc is at `../../ARCHITECTURE.md`. If your viewer resolves `../ARCHITECTURE.md` from `docs/`, that also lands on the repo-root file.
