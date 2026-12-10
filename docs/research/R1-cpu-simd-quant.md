# R1 — CPU SIMD, Feature Detection, Quantization & Matrix Baselines

Faust (PRD `G:\Faust\prd.md` §§1, 4D, 5). Research date: 2026-12-10 (local host clock).
Local toolchain: **go1.27.5 windows/amd64** (`go version`).

**Honesty convention (PRD §4D/E):** every fact below is tagged **Verified** (with source)
or **`unknown`** / **PRD-stated** / **unverified**. No versions, dates, licenses, benchmarks,
or APIs are guessed. A cell left `unknown` was not verified in this pass.

## 0. Sources actually used

| Source | What was obtained | IDs / commands |
|---|---|---|
| Context7 `resolve-library-id` + `query-docs` (called for real) | Go `/golang/go`; Gonum `/gonum/gonum`; cpuid `/klauspost/cpuid`; x/sys `/golang/sys`; llama.cpp `/ggml-org/llama.cpp`; Gorgonia `/gorgonia/gorgonia` | see §1–§4 verified facts |
| Local GOROOT `go doc` (with `GOEXPERIMENT=simd`) | full `simd` + `simd/archsimd` API surface on go1.27.5 win/amd64 | `go doc simd`, `go doc simd.Float32s`, `go doc simd.Int8s`, `go doc simd/archsimd.Float32x8`, `go doc simd/archsimd.X86Features`, `go doc simd/archsimd.ARM64Features`, `go doc internal/cpu` |
| Local PoC build/run | experiment gate + cross-compile matrix (below) | temp module in `%TEMP%\faustpoc`, `workdir` set explicitly |
| `gh api` (official repos) | latest release tag/date + SPDX license for gonum, cpuid, x/sys, gorgonia, llama.cpp | §4 tables |
| webfetch official raw file | `ggml/src/ggml-common.h` block structs (authoritative quant layouts) | https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-common.h |

**Context7 misses (explicit):**
- No Go-native GGUF quant-kernel library was resolved: `gguf-go` and `llama.cpp ggml GGUF` queries returned only the Rust `/infinitensor/gguf` and C++ `/ggml-org/llama.cpp`. No Go GGUF *compute* library is claimed.
- Context7 Go SIMD docs were thin (generated API dumps from `api/go1.28.txt`, `_gen/README.md`); the **local `go doc` on go1.27.5 is the primary verified API source** for §1.
- `gh api repos/golang/sys/releases/latest` → 404 (x/sys publishes tags, not GitHub releases); latest tag used instead.

---

## 1. Go experimental SIMD — `simd` + `simd/archsimd`

### 1.1 Verified facts

**Existence & gating (Verified, local go1.27.5):**
- Both packages exist under `$GOROOT/src/simd/` and `$GOROOT/src/simd/archsimd/` on go1.27.5.
- Files carry `//go:build goexperiment.simd`. Without it: `go doc simd` → *"cannot find main module"* (cwd artifact) and `go doc simd/archsimd` → *"build constraints exclude all Go files"*.
- PoC: without `GOEXPERIMENT=simd`, `go run` fails with `build constraints exclude all Go files in .../src/simd` (+ `archsimd`, `simd/internal/bridge`). **⇒ `GOEXPERIMENT=simd` is required to build any importer.** (Verified.)
- `grep -c simd $GOROOT/api/go1.27.txt` → **0**: `simd` is **not** in the stable Go 1.27 API file. Context7 surfaced methods from `api/go1.28.txt` (master), i.e. the API is still moving post-1.27. **Stability: experimental, explicitly "not subject to the Go 1 compatibility promise"** (`archsimd/doc.go`, Verified verbatim). PRD §1's "targeting Go 1.27.1+" is satisfied for *presence*, not for stability.

**Portable package `simd` (Verified, `go doc simd` + `src/simd/doc.go`):**
- Vector-size-agnostic types: `Float32s/Float64s`, `Int8s/16s/32s/64s`, `Uint8s/16s/32s/64s`, masks `Mask8s/16s/32s/64s`. Vector length ≥128 bits, uniform within a run; runtime width via `VectorBitSize() int`.
- Load/store: `Load<T>s([]T)`, `Load<T>sPart([]T) (T,int)` (zero-fill tail, returns count), `Broadcast<T>s(x)`, `Store([]T)`, `StorePart([]T) int`.
- Ops (per type, verified on `Float32s`/`Int8s`): unary `Abs/Neg/Not/Sqrt`, binary `Add/Sub/Mul/Div/And/Or/Xor/Max/Min`, saturating `AddSaturated/SubSaturated` (int8), comparisons → masks (`Equal/Greater/...`), ternary **`MulAdd(y,z)` = FMA**, `IfElse(mask,y)`, **`Masked(mask)`** (zero lanes under mask), conversions (`ConvertToFloat32`, `ToBits`, `ToMask`/`Mask→Ints`), `ToArch() any` + `Float32sFromArch[T]` bridges to `archsimd`.
- Helpers: `Emulated() bool`, `HasHardwareCarrylessMultiply() bool`.
- Doc-declared BUGs (verbatim): reflection calls won't work; SIMD var initializers don't work; modified names in traces. **Risk: treat as pre-release.**

**Architecture package `simd/archsimd` (Verified, `go doc` + `doc.go`):**
- Concrete register types per width: amd64 128/256/512-bit (`Float32x4/x8/x16`, `Float64x2/x4/x8`, `Int8x16/x32/x64`, …, masks `Mask8x16/...`), arm64 NEON 128-bit (`Float32x4`, `Int8x16`, … — same type names, narrower set), wasm 128-bit (`types_wasm.go`: `Int8x16`, `Uint64x2`, …).
- Ops map to intrinsics: `Add/Sub/Mul/Div`, **`MulAdd` (+ `MulAddEvenSubOdd/OddSubEven`, `AddOddSubEven`, `ConcatAddPairsGrouped`) for FMA/dot**, comparisons→masks, `Permute/ConcatPermute/Expand/Compress`, `GetLo/GetHi/SetLo/SetHi`, conversions `ConvertTo*`, `As<T>` bitcasts, `Ceil/Floor/Round(+Scaled)`, `Reciprocal/ReciprocalSqrt`, `IsNaN`, masked store `StoreArrayMasked`, **`Masked(mask)` + `Merge(y,mask)` (masked ops verified)**, `Compress/Expand` (AVX512).
- **No named `DotProduct` method was found** in the verified `simd`/`archsimd` surface (`go doc simd.Float32s`, `Int8s`, `Float32x8` listings). Dot products must be built from `Mul`+`Add`-trees / `MulAdd` + horizontal reduce (`ReduceMax/Min` seen on wasm `Uint64x2` via Context7; float horizontal-add name **unknown** — must confirm per-arch in PoC). Integer dot via `MulAdd`+widening conversions is possible but not a single intrinsic. (Gap vs PRD §1 "quantized dot products": feasible, not turnkey.)
- Feature vars: `archsimd.X86` (`AVX/AVX2/AVX512/FMA/AVXVNNI/AVX512VNNI/...`, 18 methods verified) and `archsimd.ARM64` (only `PMULL()` in go1.27.5 doc — **arm64 feature surface is minimal**). `ClearAVXUpperBits()` exists.
- **Doc discrepancy:** `archsimd/doc.go` says *"It currently supports AMD64"* while `types_arm64.go`/`types_wasm.go` and Context7 `_gen/README.md` show arm64-NEON/SVE/wasm targets. Cross-compile PoC (below) built for arm64+wasm, so codegen exists; the doc sentence is stale/aspirational. **Treat amd64 as the only fully-documented target; arm64/wasm APIs = partially verified.**

**GOARCH/GOOS matrix — PoC (Verified, go1.27.5, host win/amd64, AVX2+FMA, no AVX512):**
- Run output: `VectorBitSize=256, Emulated=false, AVX2=true, AVX512=false, FMA=true`. ⇒ portable `simd` picks 256-bit here; **width is runtime-dependent — kernels must not hard-code lanes.**
- Cross-compiles with `GOEXPERIMENT=simd`: `linux/amd64` ✓, `linux/arm64` ✓, `js/wasm` ✓ (all produced binaries). Runtime behaviour on arm64/wasm = **unknown** (not executed).
- Targets per Context7 (`_gen/README.md`): *amd64, arm64 NEON, arm64 SVE (feature, not GOARCH), wasm* — "four targets". SVE runtime gating = **unknown**.

**Handwritten Go asm comparison (Verified from toolchain facts; perf numbers `unknown`):**
- Go asm (`TEXT` + `VZEROUPPER` etc.) needs no experiment flag, works on stable Go, but is per-GOARCH, untyped, and must hand-roll CPUID/OSXSAVE dispatch. `archsimd` gives typed intrinsics + compiler pattern-fusion (doc: *"Add followed by Masked may be optimized to a masked add"*) and a portable layer. asm remains the fallback only where `archsimd` lacks an instruction (e.g. AMX, specific VNNI forms — availability **unknown** per-op in 1.27.5; check `ops_amd64.go` in PoC).
- Gonum-style asm (see §4) is mature but float32/64 BLAS-shaped, no quant kernels.

### 1.2 Table — SIMD candidates (PRD §4D)

| Library | License | Latest release | Maintenance | Docs/Context7 | Perf evidence | Safety | Platform | CGO | Limitations | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **`simd` + `simd/archsimd`** (Go std, exp.) | BSD-3-Clause (Go LICENSE, Verified) | go1.27.5 local; API still in `api/go1.28.txt` master (Context7) | Active upstream (Go team); **experimental, no compat promise** | Context7 `/golang/go` thin dumps; **local `go doc` authoritative** | `unknown` — no Faust-relevant benchmarks verified; PoC only proves build/run | No unsafe needed for portable layer; `archsimd` values not for heap/aggregates (doc); BUG list above | amd64 full; arm64 NEON/SVE beta; wasm 128-bit (cross-compile Verified, runtime `unknown`) | No | Requires `GOEXPERIMENT=simd`; no turnkey dot; arm64 feature surface tiny (PMULL only); width varies at runtime | **PRIMARY (with scalar fallback + asm escape hatch)** |
| Handwritten Go asm (`internal/cpubind`-style, cf. Faust custom) | n/a (own code) | n/a | Faust-owned | n/a | `unknown` until PoC vs llama.cpp kernels | Highest risk: raw registers, must self-detect OS support | amd64/arm64 hand-written per arch | No | Per-arch duplication; maintenance burden | **Fallback where archsimd lacks instruction** |
| Gonum `blas/mat` asm kernels | BSD-3-Clause (gh SPDX Verified) | v0.17.0, 2026-01-10 (gh Verified) | Active–moderate | Context7 `/gonum/gonum` (3862 snippets, High) | `unknown` for Faust quant workloads (no verified numbers) | Pure Go + opt-out asm; `safe/noasm` tags exist (Context7 README) | amd64/arm64 (blas/float64 focus) | No (opt-in C BLAS possible, not used) | Dense float32/64 only; no GGUF quant, no F16/BF16 kernels | **Reference/oracle only (§4)** |

---

## 2. CPU feature detection

| Library | License | Latest release | Maintenance | Docs/Context7 | Perf evidence | Safety | Platform | CGO | Limitations | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **`internal/cpu`** (stdlib) | BSD-3-Clause | ships with Go 1.27.5 | Go team, active | `go doc internal/cpu` locally; **not importable by user code** (internal rule; verified it is `internal/cpu`, and `archsimd/cpu.go` is the sanctioned wrapper using `cpu.X86.HasAVX` etc.) | n/a | n/a | all Go arches | No | Importable only inside stdlib | **Rejected for direct use; use via `archsimd.X86/ARM64` or x/sys mirror** |
| **`golang.org/x/sys/cpu`** | BSD-3-Clause (gh SPDX Verified) | latest tag **v0.51.0** (gh `tags[0]` Verified; no GitHub *releases* — 404) | Active (Go team subrepo) | Context7 `/golang/sys` (5498 snippets, High): `cpu.X86.HasAVX2/HasAVX512F/HasAMX*`, `cpu.ARM64.HasNEON-equivalents (HasASIMD/HasSVE/HasI8MM/…)` | n/a | Flags set in `init()`, OS-checked (XMM/YMM for AVX) — Context7 `cpu.go` doc Verified | amd64/arm64/other; GODEBUG `cpu.<feat>=on|off` override (Context7) | No | Bool-var API (no `Has()` inline); arm64 flags coarse vs cpuid | **PRIMARY detection (stable, no experiment needed)** |
| **`github.com/klauspost/cpuid/v2`** | MIT (gh SPDX Verified) | **v2.4.2, 2026-11-03** (gh Verified) | Active (frequent releases; Context7 describes x86/ARM64/RISC-V) | Context7 `/klauspost/cpuid` (320 snippets, High): `CPU.Has(AVX2)`, `HasAll`, `X64Level()`, AMX/AVX512BF16/AVX10 flags table | `unknown` (no verified Faust numbers) | Pure Go CPUID; hypervisor caveat documented (Context7 README) | x86/arm64/riscv; richer µarch string/level than x/sys | No | Third-party dependency; feature-ID churn across versions | **ALTERNATIVE** — use if Faust needs AMX/AVX10/X64-level detail x/sys lacks |
| `archsimd.X86`/`ARM64` (see §1) | BSD-3-Clause | go1.27.5 | Go team | local `go doc` Verified | n/a | n/a | amd64 (18 feats) / arm64 (PMULL only) | No | Tied to experiment; thin on arm64 | Adjunct inside SIMD code only |

**Recommendation:** feature detection = `golang.org/x/sys/cpu` (primary, stable) + `archsimd.X86` checks at SIMD call sites; add `klauspost/cpuid` only behind an internal interface if AMX/AVX10 gating proves necessary. Never depend on `internal/cpu` directly.

---

## 3. Quantization formats & kernels

### 3.1 Verified block layouts (llama.cpp `ggml-common.h`, webfetch + Context7 `/ggml-org/llama.cpp`)

`QK` = values/block; `ggml_half` = fp16 scale. Sizes below are `sizeof(block)` from the header's `static_assert`s (Verified).

| Type | Values/block | Bytes/block | Layout (header fields, in order) | Notes |
|---|---|---|---|---|
| F32 | — | 4/elem | raw `float` | no block |
| F16 | — | 2/elem | raw `ggml_half` | conversion needed in Go (no std F16 kernel type verified) |
| BF16 | — | 2/elem | raw bfloat16 | Go std has no BF16 vector type in verified `simd` surface → scalar/convert path; support = **unknown**, PoC item |
| Q8_0 | 32 | **34** | `d: f16` + `qs[32]: i8` | `x = d*q` |
| Q4_0 | 32 | **18** | `d: f16` + `qs[16]: u8 nibbles` | low nibble first |
| Q4_1 | 32 | **20** | `d,m: f16×2` + `qs[16]` | `x = d*q + m` |
| Q5_0 | 32 | **22** | `d: f16` + `qh[4]` (5th bits) + `qs[16]` | |
| Q5_1 | 32 | **24** | `d,m: f16×2` + `qh[4]` + `qs[16]` | |
| Q8_1 | 32 | **36** | `d,s: f16×2` + `qs[32]: i8` | activation-side (sums) |
| Q4_K | 256 (super) | **144** | `d,dmin: f16×2` + `scales[12]` (6-bit ×8 sub-blocks of 32) + `qs[128]` nibbles | `x = d*sc*q − dmin*m` per sub-block |
| Q5_K | 256 | **176** | `d,dmin` + `scales[12]` + `qh[32]` + `qs[128]` | |
| Q6_K | 256 | **210** | `ql[128]` + `qh[64]` + signed `scales[16]` (8-bit) + `d: f16` | `x = d*sc*q` |
| Q8_K | 256 | **292** | `d: f32` + `qs[256]: i8` + `bsums[16]: i16` | intermediate/dot only, not stored weights |
| IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M, IQ4_NL/XS | 256 (IQ4_NL: 32) | header-defined (e.g. IQ2_XXS 66 B; IQ4_NL 18 B) | codebooks (`*_grid`, `ksigns*` tables) + packed scales | Verify per-type in registry; tables are large — vendor from ggml header under its license (MIT, gh SPDX Verified for llama.cpp) |

llama.cpp release at research time: **v1.1.1, 2026-12-04** (gh Verified) — header fetched from `master`; pin a tag before vendoring tables.

**Reference compute behaviour (PRD-stated + Context7-verified snippets):**
- PRD §1 mandates *fused* dequant+MatVec on compressed weights, not full-tensor dequantize-first. Context7 llama.cpp kernels confirm the pattern: Q8 activations (`block_q8_1` with `s = d*Σq`) dotted against dequantized-on-the-fly weight vectors (`ggml_q5k_pair_preloaded_f32_vector4`, Q8_1 activation reuse in Snapdragon/HRX docs). Faust should mirror: **quantize activations to Q8_1 per 32-block, then integer/float dot per weight block, applying `(d, m)` scales analytically** rather than materializing F32 weights.
- Exact llama.cpp vec-dot instruction selection (AVX512-VNNI vs F32 fallback thresholds) = **unknown** in this pass — read `ggml/src/ggml-cpu/arch/x86/quants.c` during PoC, do not guess.

**Go library check (Verified negative):** Context7 resolved **no Go library implementing GGUF quant kernels**. Hits were Rust (`/infinitensor/gguf`) and C++ (`/ggml-org/llama.cpp`, `/ggml-org/ggml`). ⇒ Faust quant kernels are **custom** (PRD §4G). GGUF *parsing* in Go is R2's scope; kernel layouts above are the contract it must expose.

### 3.2 Table — quant strategy candidates

| Candidate | License | Latest release | Maintenance | Docs/Context7 | Perf evidence | Safety | Platform | CGO | Limitations | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **Faust custom fused kernels** (archsimd + scalar) | own (BSD-style recommended) | n/a | Faust-owned | this doc + ggml header | `unknown` — PoC vs llama.cpp required (PRD §9) | Bounds-checked scalar oracle; unsafe only in kernel leaves | amd64/arm64/wasm via §1 tiers | No | Must write Q4_0/Q8_0/Q4_K/Q5_K/Q6_K + IQ registry from scratch | **PRIMARY** |
| Dequantize-to-F32 then Gonum MatMul | BSD-3-Clause | v0.17.0 (2026-01-10) | Active–moderate | Context7 `/gonum/gonum` | `unknown` | Safe Go | all | No | Memory blow-up (4–8×), violates PRD §1 fused requirement; slow decode path | Rejected for hot path; oracle only |
| CGO llama.cpp/ggml kernels | MIT (llama.cpp, gh Verified) | v1.1.1 (2026-12-04) | Active | Context7 `/ggml-org/llama.cpp` | llama.cpp-tuned (numbers `unknown` here) | Native memory risk; PRD prefers Go-primary, isolated FFI only | per-backend | **Yes** | Contradicts §1/§4F hierarchy; build complexity | Rejected as primary; possible PoC measuring stick |

---

## 4. Matrix/tensor baselines (correctness reference only)

| Library | License | Latest release | Maintenance | Docs/Context7 | Perf evidence | Safety | Platform | CGO | Limitations | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **Gonum** (`gonum.org/v1/gonum/mat`, `blas/gonum`) | BSD-3-Clause (Gonum License; some MIT/BSD third-party — Context7 README Verified; gh SPDX `BSD-3-Clause`) | **v0.17.0, 2026-01-10** (gh Verified) | Active–moderate | Context7 `/gonum/gonum`, High, 3862 snippets | `unknown` for Faust sizes | `safe`/`noasm`/`bounds` tags (Context7 Verified); pure-Go default | amd64/arm64; float32/64 BLAS only | No (opt-in) | No quant/F16/BF16 tensor execution; interface-heavy `mat.Matrix` | **Correctness oracle (tests/PoC), not runtime dependency** |
| **Gorgonia** (`gorgonia.org/gorgonia`) | Apache-2.0 variant (SPDX `Apache-2.0` gh; Context7 notes commercial-profit clause for non-contributors — **flag for legal review if ever adopted**) | **v0.9.18, 2023-12-03** (gh Verified) | **Low/stale** (no release in ~3 y at research date) | Context7 `/gorgonia/gorgonia`, High, 663 snippets; README claims "comparable to PyTorch/TF CPU" — **unverified marketing, not evidence** | `unknown` | Depends on gonum + CUDA (`cu`) paths; graph overhead | CPU + optional CUDA | Optional (CUDA) | Training-oriented autodiff graph; no GGUF/quant path; stale | **Rejected** (staleness + license nuance + autodiff weight) |

Context7 Gonum facts used: `blas/gonum` is a pure-Go float32/64 BLAS; packages build without special tags; asm is opt-out (`noasm` disables). No Gonum SIMD-quant API exists in the queried docs.

---

## 5. Recommendation summary

- **SIMD:** primary = portable `simd` + `archsimd` behind `GOEXPERIMENT=simd`, with **mandatory scalar fallbacks** and hand-asm only where an intrinsic is missing. Accept experimental-API churn risk explicitly (pin Go 1.27.x; re-verify against `api/go1.28.txt` drift).
- **Detection:** `golang.org/x/sys/cpu` primary; `klauspost/cpuid` alternative; `internal/cpu` never direct.
- **Quant:** custom Faust fused kernels + registry (§3.1 layouts); Gonum as test oracle; no CGO llama.cpp dependency.
- **Matrix:** Gonum oracle only; Gorgonia rejected.

## 6. Custom Faust components (API sketch)

```go
// internal/cpufeat — wraps x/sys/cpu (+ optional cpuid), never internal/cpu
type Features struct{ AVX2, AVX512F, AVX512VNNI, FMA, SVE, I8MM bool }
func Detect() Features

// internal/kern — dispatcher: scalar always present; SIMD tiers selected by Features
// Build-tagged impls: kern_scalar.go (all arches), kern_amd64.go, kern_arm64.go, kern_wasm.go
func MatVecF32(dst, w []float32, x []float32)                 // w row-major
func MatVecQ8_0(dst []float32, w []byte, x []float32, rows, cols int) // fused, cols%32==0
func DotQ8xQ8(w, x []byte) float32                            // Q8_0×Q8_1 style dot

// internal/quant — registry keyed by GGUF type id (R2 loader supplies ids)
type Block interface{ N() int; Bytes() int }                  // N values, stored bytes
type Kernel func(dst, x []float32, w []byte)                   // fused block-row dot
var Registry = map[uint32]struct{ Block; Kernel; Dequant func(dst []float32, w []byte) }{
  // Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, IQ* (staged)
}
```

Ownership rules: kernels take raw `[]byte` views over mmap'd weights (no copy), never retain `archsimd` values across calls, validate `len` multiples at the registry boundary, scalar oracle = reference for every SIMD tier (fuzz + `go test -race`).

## 7. Risks & Phase-0 PoC questions

1. **API churn:** `simd` absent from `api/go1.27.txt`, present in master `api/go1.28.txt`. PoC: freeze go1.27.5, diff `go doc` surface at upgrade; isolate all `archsimd` types in `internal/kern` impl files.
2. **Dot-product shape:** no verified `Dot` intrinsic. PoC: benchmark `MulAdd`+reduce vs hand asm vs scalar for Q8_0×Q8_1 at cols=32..4096; confirm horizontal-reduce method names per arch.
3. **arm64 reality:** `ARM64Features` exposes only `PMULL()` in 1.27.5; NEON types exist. PoC on real arm64 hardware: SVE detection source? NEON `MulAdd` codegen quality? Fallback cost?
4. **BF16/F16:** no verified vector types. PoC: convert-via-`Uint16s` bit tricks vs scalar; decide whether F16 weights even hit CPU hot path.
5. **VNNI/AMX:** `AVX512VNNI`/`AVXVNNI` flags exist; `archsimd` VPDPBUSD-class ops = **unknown**. PoC: grep `ops_amd64.go`; if absent, asm kernel or F32-dot fallback decision.
6. **Width variance:** `VectorBitSize()` was 256 here; 512-bit parts change blocking. PoC: multi-accumulator unrolling parameterized by measured width, benchmarked at 128/256/512.
7. **IQ codebooks:** vendor tables from a pinned llama.cpp tag (MIT); license-file attribution; table size vs binary cost.
8. **Perf gate (PRD §9):** every kernel ships with scalar-oracle correctness tests + benchmarks vs llama.cpp same-model/same-quant before claiming wins. All perf numbers in this doc are deliberately `unknown`.

## 8. Explicit unknowns (do not promote without verification)

Latest-release dates for toolchains beyond go1.27.5; arm64/wasm SIMD runtime behaviour; SVE gating; F16/BF16 `simd` types; named dot-product/horizontal-add APIs; VPDPBUSD availability; x/sys/cpu next tag date; cpuid/Gonum/Gorgonia perf on Faust shapes; legal reading of Gorgonia's Apache variant; llama.cpp per-arch kernel-selection thresholds.
