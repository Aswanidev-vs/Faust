# Phase 0 Gate — Decisions Recorded

Date: 2026-12-10 · Host: go1.27.5 windows/amd64, Ryzen 5 5600H, GTX 1650 + AMD Radeon
Evidence: `poc/simd/RESULTS.md`, `poc/ffi/RESULTS.md`, `poc/misc/RESULTS.md`,
`poc/vulkan/RESULTS-bbredesen.md`, `poc/vulkan/christerso/RESULTS.md`

## Exit criteria (ARCH §19 Phase 0) — status

| Criterion | Verdict |
|---|---|
| Vulkan verdict recorded | ✅ **bbredesen/go-vk = PRIMARY** (P1/P3/P6 PASS on Windows, both real GPUs incl. compute dispatch+readback). christerso/vulkan-go REJECTED as primary: does not compile on Windows (undefined purego.Dlopen); Linux-only loader. Linux/lavapipe PASS noted; fork cost not justified vs working bbredesen. macOS/MoltenVK = unknown (P8 deferred to Phase 5 CI). |
| B1–B3 numbers archived | ✅ FFI: purego empty-call 4.4× CGO cost; FFI wins only ≥row granularity. Default purego; CGO per-kernel ≥2× proof required. |
| B6 FFT decided | ✅ Gonum `dsp/fourier` adopted (correct ≤1e-9 vs naive DFT, 0 allocs; RealFFT 2× faster). |
| SIMD horizontal-reduce / arch decide | ✅ Portable `simd` lacks int8 widening MAC → Q8_0 needs archsimd Int8x32 (Phase 4). Float dot via portable simd 4.8×, MatVec 2.8× measured. |
| BF16/F16 CPU path decided | Deferred to Phase 4 SIMD tier work (blockers unchanged); scalar F32 baseline Phase 1–3. |
| Pins re-verified w/ SPDX | ✅ docs/contract.md §2 (exact tags/commits). GOMLX investigated → rejected-as-runtime, optional 2nd oracle (ARCH §16.2). |

## Carried into Phase 1

- `tensorpool` must beat channel cost (846 ns) — mutex/slice stack design, own bench.
- bbredesen pNext-by-value quirk → Phase 5 device manager handles (read return values).
- B11 (Faust-vs-llama.cpp e2e) deferred to Phase 3 harness (no Faust engine yet).
- B7 resampler bench deferred to Phase 7 (FFmpeg verdict already expected-reject).
- `-count=3` median rerun required before quoting any Phase-0 number externally.
