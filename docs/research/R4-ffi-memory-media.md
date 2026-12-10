# R4 — FFI, Memory/GC, CPU Detection, Audio/Image/Video, Testing

Research agent R4 for the Faust Go inference engine. Sources: PRD (`G:\Faust\prd.md` §1, §4, §7, §9), local Go 1.27.5 toolchain documentation (`go doc`, `$GOROOT/src`), Context7 MCP, and GitHub API / pkg.go.dev cross-checks. Items marked **unknown** were not verified; items marked **needs-benchmark** require Phase-0 measurement — no numbers are invented.

PRD constraints honored throughout:
- No per-goroutine GC disable exists in Go (§1: "Do not assume that Go provides a per-goroutine GC disable mechanism... remains safe under memory pressure and does not create unbounded memory growth").
- Media decoding stays outside the engine core (§7: "Keep video decoding, media handling and inference execution as separate subsystems").
- FFI overhead must be benchmarked, not assumed (§1: "Do not assume FFI automatically eliminates CGO overhead. Benchmark transition costs...").
- Custom-library discipline (§4G): missing functionality gets a Faust-owned package with tests/fuzz/benchmarks, not a forced dependency.

---

## 1. FFI / Native Integration

### 1.1 Verified facts

**CGO (local `go doc -all cmd/cgo`, Go 1.27.5):**
- C code is imported via the pseudo-package `"C"` with a preamble comment (`// #include <...>` + `import "C"`). Preamble may contain C declarations/definitions; `#cgo` directives set `CFLAGS/CPPFLAGS/CXXFLAGS/LDFLAGS`.
- Requires a C toolchain at build time (external `cc`/`gcc`/`clang`). Cross-compilation and `CGO_ENABLED=0` static binaries are unavailable for cgo packages.
- CGO transitions have documented cost drivers (from Go runtime/cgo behavior, not benchmarked here): goroutine → OS thread pinning for calls that block, `runtime/cgocall` enter/exit, pointer-passing restrictions (Go pointers containing Go pointers cannot be passed to C unless via `runtime.Pinner` / unsafe rules), and loss of some optimizations. **Actual transition latency: needs-benchmark.**

**purego `/ebitengine/purego` (Context7-verified; latest release v0.11.3 via GitHub API; license Apache-2.0 via GitHub API):**
- CGO-free dynamic loading: `Dlopen(path, mode) (uintptr, error)` loads a shared library/bundle, `Dlsym` resolves symbols, `RegisterLibFunc(&fn, handle, "name")` installs a Go-callable wrapper matching the C calling convention, `RegisterFunc(fptr, cfn uintptr)` registers by raw address.
- Callbacks: `NewCallback(fn any) uintptr` converts a Go func into a C-callable pointer. **Hard cap:** registry holds `maxCB = 2000` callbacks; every call allocates a new slot even for the same func (leaks slots in loops — e.g. qsort comparators must be created once and reused).
- Type mapping (Context7): `string→char*`, `bool→_Bool`, ints→fixed-width C ints, `float32/64→float/double`, `struct→struct` (only on amd64/arm64/loong64/ppc64le and android/darwin/ios/linux/windows; **not** in Windows callbacks), `func→C function` (via NewCallback), `unsafe.Pointer/*T→void*`, `[]T→void*` (data pointer).
- Variadic `...any` as last arg is expanded as a slice cast — **not** true C variadic.
- String rules: non-NUL-terminated strings are copied into purego-managed memory valid only for the call; NUL-terminated strings are passed without copy (caller keeps alive); returned `char*` assigned to Go `string` is copied and never freed by purego.
- Struct field alignment is **not** re-done by purego — caller must match C layout manually (padding fields / `structs.HostLayout`).
- purego is CGO-free for the call path, but **callbacks on some platforms route through `syscall.NewCallback`** (Windows stdcall) which internally uses runtime trampolines. "CGO-free" ≠ "zero overhead": each call still marshals args into registers/stack via assembly stubs. **Transition overhead: needs-benchmark.**

**pureffi `/unxed/pureffi` (Context7 resolve only):** described as a CGO-free FFI drop-in for purego built on goffi to avoid linker conflicts. 21 snippets — documentation coverage far thinner than purego (303 snippets). **Not query-verified; treat as unknown for API detail.**

**Go assembly (`$GOROOT/src/simd`, `runtime` asm):** Go 1.27.5 ships `simd`/`simd/archsimd` experimental packages (verified locally: `ls $GOROOT/src/simd` shows `archsimd/`, `doc.go`, `dummy.s`). Hand-written assembly gives full control but requires per-arch maintenance, no compiler safety, and interacts poorly with GC pointer rules. PRD §1: "Evaluate Go assembly only when SIMD APIs cannot deliver sufficient performance."

**System APIs directly:** `syscall`/`golang.org/x/sys` function pointers (e.g. Windows `GetProcAddress`) are effectively a hand-rolled purego for a single OS — viable for Vulkan loader calls (see R1/R2 Vulkan research) but duplicates purego's cross-platform callback machinery.

### 1.2 What is known vs. needs-benchmark

| Claim | Status |
|---|---|
| CGO requires C toolchain; breaks CGO_ENABLED=0 builds | Verified (go doc cmd/cgo) |
| purego loads libs without CGO via Dlopen/RegisterLibFunc | Verified (Context7 /ebitengine/purego) |
| purego callback cap = 2000, slots never freed | Verified (Context7) |
| purego struct args unsupported on Windows callbacks | Verified (Context7) |
| CGO call overhead (ns/call) on Faust target hardware | **needs-benchmark** |
| purego call overhead vs CGO on same kernel | **needs-benchmark** |
| Assembly stub marshaling cost for purego | **needs-benchmark** |
| Whether FFI to a C kernel beats Go SIMD for matvec/dot | **needs-benchmark** (kernel-dependent) |

### 1.3 Comparison table (§4D fields)

| Field | CGO | purego | Go assembly | Direct syscall/x/sys |
|---|---|---|---|---|
| Library | stdlib `cmd/cgo` | `github.com/ebitengine/purego` | toolchain asm | `syscall`, `golang.org/x/sys/*` |
| Language | go + C preamble | go | asm + go stubs | go |
| License | BSD-3-Clause (Go) | Apache-2.0 (GitHub API-verified) | BSD-3-Clause (Go) | BSD-3-Clause |
| Latest release | Go 1.27.5 (local) | v0.11.3 (GitHub API) | Go 1.27.5 | x/sys v0.51.0 (pkg.go.dev) |
| Maintenance | Active | Active (pushed 2026-12-08, GitHub API) | Active | Active |
| Documentation | Go doc + "C? Go? Cgo!" | Context7 /ebitengine/purego, 303 snippets, High reputation | Go asm docs, Plan 9 asm specifics | Context7 /golang/sys, High |
| Performance | needs-benchmark | needs-benchmark | needs-benchmark (fastest ceiling, highest maintenance) | needs-benchmark |
| Safety | Pointer rules enforced by runtime checker; C bugs crash process | Panics on bad signatures; no runtime pointer checking — caller responsibility | No safety; manual stack/registers | OS-boundary only |
| Platform support | All GOOS/GOARCH with C toolchain | amd64/arm64/loong64/ppc64le structs; callback arch limits on Linux | Per-arch hand-written | Per-OS |
| CGO | Required + C toolchain | **CGO-free** dynamic loading | No CGO | No CGO |
| Limitations | Build friction, cross-compile pain, thread pinning | 2000-callback cap; no struct alignment help; variadic is fake; Windows callback struct ban | Maintenance burden; no compiler help | Duplicates purego per-OS |
| Verdict | **Alternative** — for static-linked kernels where build env is controlled | **Recommended primary** for optional native accelerators / Vulkan loader probing | **Rejected as default**; reserved for proven hotspots after SIMD benchmark | **Alternative** for single-OS system calls |

---

## 2. Memory / GC

### 2.1 Verified facts (local Go 1.27.5, `go doc runtime/debug` unless noted)

- **`SetGCPercent(percent int) int`** — sets GC target % (default from `GOGC`, or 100). `SetGCPercent(-1)` effectively disables GC *unless* the memory limit is reached. Setting may be reduced by the runtime to respect a memory limit. There is **no per-goroutine or per-phase setting** — it is process-global. (Matches PRD framing: "Do not assume that Go provides a per-goroutine GC disable mechanism.")
- **`SetMemoryLimit(limit int64) int64`** — soft limit in bytes; runtime adjusts GC frequency and returns memory to the OS more aggressively to respect it. **Respected even when GC is disabled** (`GOGC=off` / `SetGCPercent(-1)`). Limit = `MemStats.Sys - MemStats.HeapReleased`. Initial value: `math.MaxInt64` unless `GOMEMLIMIT` env set. `GOMEMLIMIT` accepts `B/KiB/MiB/GiB/TiB` suffixes. A limit below live heap causes near-continuous GC (application still progresses). Excluded from the limit: binary itself, kernel memory, C-allocated memory, and `syscall.Mmap` memory (not runtime-managed).
- **`runtime.SetFinalizer`** (in `runtime`, **not** `runtime/debug` — verified: `go doc runtime/debug.SetFinalizer` → "no symbol"): finalizer runs in a separate goroutine at arbitrary time after object unreachable; no guarantee of running before exit; cyclic structures with finalizers may never be collected. Docs advise: "New Go code should consider using AddCleanup instead, which is much less error-prone."
- **`runtime.AddCleanup[T,S]`** (Go 1.24+): attaches cleanup to `*T` with an `arg S`; multiple cleanups allowed; no ordering guarantee; cleanups run concurrently with user goroutines and each other; panics if `arg == ptr`. Prefer for native-handle release (mmap unmap, Vulkan buffer free) over finalizers.
- **`sync.Pool`**: items "may be removed automatically at any time without notification"; purpose is caching temporary objects to relieve GC. Suitable for shared temporary buffers (fmt pattern); **unsuitable** for free lists owned by a short-lived object ("more efficient to have such objects implement their own free list"). Must not be copied after first use. Pitfall for Faust: pool-held tensor buffers can vanish at any GC, so a pool is a *cache*, never an ownership mechanism — and pooled `[]byte` slabs retained across sessions count against memory-limit accounting only while on the Go heap.
- **Arena experiment status (local source inspection):** `$GOROOT/src/arena/arena.go` exists with build tag `//go:build goexperiment.arenas`. `go env GOEXPERIMENT` is empty (unset) on this Go 1.27.5 install — i.e. **arenas are NOT enabled by default and require `GOEXPERIMENT=arenas` at toolchain build**. The package doc itself warns: allocations are best "on the order of MiB"; use-after-free is possible (mitigated by deferred region reuse until GC proves safety, but a valid implementation may just allocate normally); `Arena` must never be used concurrently; freed arena memory must not be accessed. **Verdict: rejected as a production dependency** — experimental, opt-in toolchain flag, correctness caveats in its own docs. Faust must build its own arena instead (§7.1).
- **`syscall.Mmap`**: exists on Linux (`GOOS=linux go doc syscall.Mmap` verified; **absent on Windows** — `go doc syscall.Mmap` on windows/amd64 → "no symbol"). Cross-platform mmap therefore needs `golang.org/x/sys/unix` (Unix) + `x/sys/windows` (`MapViewOfFile` etc.) or a library — **verify exact Windows API in implementation phase; do not assume parity**. mmap'd memory is **excluded from GOMEMLIMIT accounting** (see SetMemoryLimit docs) — Faust must bound mmap growth itself (§2.2).
- **Finalizers vs AddCleanup for arenas:** neither is appropriate for *zero-GC-pressure* slab reuse; use explicit `Free()`/`Reset()` with `runtime.KeepAlive` guards only where the arena API already requires it, plus AddCleanup as a last-resort safety net for native handles.

### 2.2 Custom arena/pool design constraints

1. **No per-goroutine GC disable** (PRD §1, verified above): hot inference paths avoid GC by *not allocating*, not by disabling GC. `SetGCPercent(-1)` is process-wide and still bounded by `SetMemoryLimit` — using it as a "fast path" risks unbounded growth in long-lived servers and OOM under pressure. Faust strategy (§8) keeps GC onwith a raised/memory-limited config and eliminates allocations on the hot path.
2. **Slab ownership is explicit**: an `Arena` owns its backing `[]byte` (Go heap) or mmap region; tensors are non-owning views (`TensorView`) valid only until `Arena.Reset()`/`Free()`. Reset is bulk-invalidate — document use-after-reset as a contract violation caught by generation counters in debug builds.
3. **Alignment**: allocations aligned to 64B (cache line) by default; SIMD kernels may request 32/64B alignment. Padding waste is bounded and accounted in arena stats.
4. **No pointers from arena into Go heap objects that outlive the arena** unless the arena block is pinned for the view's lifetime (document; enforce via types: arena returns `[]byte`-backed views, not `*T`).
5. **mmap arenas** (model weights, read-only): zero-copy views into the file; host page cache pressure is outside GOMEMLIMIT, so Faust caps total mapped bytes per session/model and unmaps on Close (AddCleanup safety net).
6. **sync.Pool is only for scratch byte buffers**, never for owning tensors; pool items must tolerate silent eviction (re-zero on Get, never assume retention).

### 2.3 Comparison table (§4D)

| Field | stdlib runtime/debug + sync.Pool | arena experiment (`GOEXPERIMENT=arenas`) | x/sys mmap + custom arena |
|---|---|---|---|
| Library | Go stdlib | stdlib `arena` (experimental) | `golang.org/x/sys/unix|windows` + Faust code |
| Language | go | go | go |
| License | BSD-3-Clause | BSD-3-Clause | BSD-3-Clause (x/sys) |
| Latest release | Go 1.27.5 | Go 1.27.5 (disabled by default) | x/sys v0.51.0 |
| Maintenance | Active | Active but experimental | Active |
| Documentation | `go doc runtime/debug` (local-verified) | `$GOROOT/src/arena` doc comments | x/sys docs |
| Performance | Baseline GC; pool reduces alloc rate | needs-benchmark | needs-benchmark (zero-copy wins for weights) |
| Safety | Safe; pool eviction silent | Own docs warn use-after-free possible | unsafe by design; bounded by Faust rules §2.2 |
| Platform support | All | All (with toolchain flag) | mmap differs per OS; Windows via x/sys/windows |
| CGO | None | None | None |
| Limitations | No manual lifetime control | Requires non-default toolchain build; MiB-scale guidance; not concurrent | Cross-platform mmap surface differs; excluded from GOMEMLIMIT |
| Verdict | **Recommended** (GC control + pooling) | **Rejected** (opt-in toolchain experiment) | **Recommended** for weight mapping; custom arena on top |

---

## 3. CPU Detection (brief — depth in R1)

**`golang.org/x/sys/cpu` (Context7 `/golang/sys`; pkg.go.dev v0.51.0, BSD-3-Clause, Published Dec 2 2026):**

- Package-level vars: `X86`, `ARM64`, `ARM`, `Loong64`, `PPC64`, `RISCV64`, `S390X`, `MIPS64X`, `Initialized`, const `IsBigEndian`, type `CacheLinePad`.
- `X86` fields verified via pkg.go.dev include `HasAVX`, `HasAVX2`, `HasAVX512F/BW/CD/VL/DQ/IFMA/VBMI/VBMI2/BITALG/BF16`, `HasAMXTile/Int8/BF16`, `HasFMA`, `HasF16C`, `HasAES`, `HasBMI1/2`, `HasSSE41/42`, `HasAVXVNNI`, `HasAVXVNNIInt8`. Note: `HasAVX/HasAVX2` are only set if the OS supports XMM/YMM registers (XSAVE check) — correct behavior for dispatch.
- `ARM64` includes `HasASIMD`, `HasASIMDHP`, `HasSVE`, `HasSVE2`, `HasASIMDRDM`, `HasI8MM`, `HasFP16`-family (`HasFPHP`), `HasSHA512`, `HasSM3/SM4`.
- False-sharing caveat: feature structs are padded (`CacheLinePad`); on non-matching GOARCH all flags are false.
- Local note: `go doc golang.org/x/sys/cpu` without a module resolves to the **vendored** copy (`vendor/golang.org/x/sys/cpu`) — Faust should depend on the module version pinned in `go.mod`.

| Field | Value |
|---|---|
| Library | `golang.org/x/sys/cpu` |
| License | BSD-3-Clause (pkg.go.dev-verified) |
| Latest release | v0.51.0 shown on pkg.go.dev; **not** confirmed as absolute latest (page warns "not in the latest version") — pin at implementation time |
| Maintenance | Active (Go team) |
| Documentation | Context7 /golang/sys + pkg.go.dev |
| Performance | Init-time only; negligible |
| Safety | Safe; read-only vars after init |
| Platform support | amd64, arm64, arm, loong64, riscv64, mips64x, ppc64, s390x |
| CGO | None |
| Limitations | Feature bits only — no topology/core-count/cache-size reporting (use `runtime.NumCPU` + OS APIs for topology) |
| Verdict | **Recommended** (sole dependency for dispatch) |

---

## 4. Audio (FFT, Resampling, Whisper Preprocessing)

### 4.1 Verified facts

- **No FFT in the Go standard library** (verified: `go list std | grep fourier` → empty). PRD hierarchy (§4F) therefore requires a library or custom code.
- **Gonum `/gonum/gonum` (Context7-resolved; latest release v0.17.0 via GitHub API; license BSD-3-Clause via GitHub API; pushed 2026-11-17):** Context7 queries for "dsp fourier FFT" returned only install instructions — **documentation coverage for the FFT package via Context7 is effectively absent** (honest limitation, not a claim of absence). Cross-check via GitHub API confirmed the package exists: `contents/dsp/fourier` contains `fourier.go`, `quarter.go`, `radix24.go`, `sincos.go` (mixed-radix FFT with radix-2/3/4 kernels). Related Gonum DSP packages (window functions, filters) exist under `dsp/` per the `contents/dsp` listing (`fourier/`, `transform/`, `window/` directories seen locally in `$GOROOT/src` listing is Go's own tree — Gonum layout confirmed only for `dsp/fourier`). Gonum's full numeric surface (BLAS/LAPACK/mat/stats) is large; Faust should import only `gonum.org/v1/gonum/dsp/fourier` (+ window) and accept the module pin. **FFT performance vs custom Cooley–Tukey: needs-benchmark.**
- **Whisper preprocessing needs** (mel spectrogram: STFT → power spectrum → mel filterbank → log): all steps are plain `math` operations (window, FFT, matrix multiply). No stdlib FFT exists, so the choice is Gonum `dsp/fourier` or a Faust-owned FFT. Given Whisper's fixed 400-sample hop / 80-or-128 mel bins, a power-of-two FFT (512/1024) with a Hann window suffices; radices needed are 2/3/4-ish — within Gonum's verified file layout. Streaming STFT state (overlap buffer) is Faust code regardless.
- **Resampling — Gomplerate `/zeozeozeo/gomplerate` (Context7-queried; license Unlicense via GitHub API; pushed 2025-04-04):** API verified: `gomplerate.NewResampler(channels, fromRate, toRate int)`, `ResampleFloat64([]float64)`, `ResampleInt16` (converts via float64). **Critical limitations verified from source snippets:** (1) cubic-spline interpolation only — **no anti-aliasing/low-pass filter**, so downsampling will alias; (2) **stateless** — no streaming/partial-buffer support, requires ≥16 samples/channel, drops the last 16 samples equivalent (`len-16`); (3) `Resampler` struct holds config only. Suitable for offline whole-buffer 44.1k→16k in a pinch, **unsuitable** for streaming Whisper ingestion. Verdict: **rejected as primary**; keep as a documented fallback only.
- **Rust resamplers (Rubato, fast-audio-resampler) appeared in Context7 results for "resample" but are not Go libraries** — excluded per PRD language requirement.
- **FFmpeg `aresample` via CLI** (see §5): Sinc-based, streaming, production-grade. For streaming audio this is the pragmatic primary (subprocess outside engine core, per PRD §7 separation).

### 4.2 Comparison table (§4D)

| Field | Gonum `dsp/fourier` | Gomplerate | FFmpeg CLI `aresample` | Custom Faust FFT/resampler |
|---|---|---|---|---|
| Library | `gonum.org/v1/gonum/dsp/fourier` | `github.com/zeozeozeo/gomplerate` | ffmpeg binary (subprocess) | Faust internal |
| Language | go | go | go (exec) / C binary | go |
| License | BSD-3-Clause (verified) | Unlicense (verified) | GPL/LGPL (FFmpeg — subprocess, not linked) | Faust |
| Latest release | Gonum v0.17.0 (verified) | unknown (no release verified) | unknown | — |
| Maintenance | Active (pushed 2026-11-17) | Low (pushed 2025-04-04; small scope) | Active | Faust-owned |
| Documentation | Context7 poor for FFT; pkg docs exist (needs Phase-0 read) | Context7: README + source verified | FFmpeg docs (Context7 /websites/ffmpeg_documentation) | Faust docs |
| Performance | needs-benchmark | needs-benchmark (spline is cheap; quality low) | Excellent (native) | needs-benchmark |
| Safety | Pure Go, safe | Pure Go, safe | Subprocess isolation |/tested per §4G |
| Platform support | All Go platforms | All Go platforms | Wherever ffmpeg installed | All Go platforms |
| CGO | None | None | None (subprocess) | None |
| Limitations | Context7 FFT docs thin; API must be re-verified at pin time | Stateless, no anti-aliasing, drops tail samples | External binary dependency; streaming IPC design needed | Must implement windowed-sinc or FFT-Conv resampler + streaming state |
| Verdict | **Recommended primary for FFT** (verify API in Phase 0) | **Rejected** (streaming/quality) | **Recommended primary for streaming resample** | **Recommended** for offline fixed-rate path if Gonum API disappoints |

**Decision:** FFT via Gonum `dsp/fourier` (Phase-0 must verify exact API — Context7 could not surface it; fall back to Faust FFT if the API is awkward). Resampling: FFmpeg CLI for streaming; Faust custom windowed-sinc only if offline pure-Go is required. Gomplerate rejected (documented aliasing + stateless).

---

## 5. Image / Video

### 5.1 Verified facts

- **Stdlib image:** `image/png`, `image/jpeg`, `image/gif` exist (verified: `ls $GOROOT/src/image` → `color, draw, gif, jpeg, png` + `Decode/Encode` API via `go doc image/jpeg`, `go doc image/png`). **WebP is NOT in the standard library** (verified: no `webp` under `$GOROOT/src/image`, `go list std | grep webp` → empty). Vision preprocessing (resize/center-crop/normalize) has no stdlib equivalent beyond `image/draw` scaling — interpolation quality/speed: **needs-benchmark**; a Faust preprocessing kernel on tensors is likely required anyway.
| Field | stdlib image | `u2takey/ffmpeg-go` | Direct ffmpeg/ffprobe CLI |
|---|---|---|---|
| Library | `image/{png,jpeg,gif}` | `github.com/u2takey/ffmpeg-go` | `os/exec` → `ffmpeg`/`ffprobe` binaries |
| License | BSD-3-Clause | Apache-2.0 (GitHub API-verified) | FFmpeg GPL/LGPL — subprocess only, never linked |
| Latest release | Go 1.27.5 | unknown (not verified) | unknown |
| Maintenance | Active | Moderate (Context7 High reputation; activity unverified) | Active |
| Documentation | Go doc (verified) | Context7 `/u2takey/ffmpeg-go`, 503 snippets, High | FFmpeg docs |
| Performance | Pure Go decoders; needs-benchmark | Subprocess-bound; needs-benchmark | Native decode; needs-benchmark |
| Safety | Pure Go; malformed input → errors | Subprocess; JSON probe parsing | Subprocess isolation; timeout via context (go-verified probe API) |
| Platform support | All | All (binary must exist on PATH) | All (binary must exist) |
| CGO | None | None | None |
| Limitations | No WebP, no AVIF/HEIC, no video | Fluent API surface large; still just a CLI wrapper | Must manage binary discovery, version drift, stderr parsing |
| Verdict | **Recommended** for PNG/JPEG/GIF stills | **Alternative** — fluent DAG API if pipeline complexity grows | **Recommended primary** for video/audio decode (thin Faust wrapper, per §7 separation) |

### 5.2 Notes

- ffmpeg-go API verified via Context7: `ProbeWithTimeoutExec(fileName, timeout, KwArgs)`, `ProbeWithTimeout`, `ProbeReader(r io.Reader, kwargs...)` spawning `ffprobe` with `context.WithTimeout` support — timeout handling is built in, which Faust requires for untrusted media. The fluent `Input/Output` stream API exists but was not deeply queried; Phase 0 should verify the frame-extraction path (pipe raw frames out) before adopting the wrapper vs. a thin Faust exec wrapper.
- **Decoding stays out of the engine core** (PRD §7): a `media` package (separate from tensor engine) owns subprocess lifecycle; it hands Faust decoded `[]float32` PCM / frames. No FFmpeg libraries are linked into the engine — GPL surface stays at process boundary.
- **WebP**: unknown/unverified as a pure-Go option in this pass; route WebP through FFmpeg CLI. Do not add a WebP dependency without a dedicated check.

---

## 6. Testing (§9 + PRD testing requirements)

### 6.1 Verified facts (local Go 1.27.5)

- **`testing` package:** `type F` (fuzz target) verified via `go doc testing.F` — `FuzzTest` with seed corpus (`F.Add`, `testdata/fuzz/<Name>`). Standard `go test`, `go test -run/-bench/-fuzz/-race` flags verified present. Benchmarks (`testing.B`, `b.N`, `-benchmem`) are stdlib.
- **Race detector:** `-race` is a documented test flag (verified in `go help testflag` output mentioning `-race` atomic mode). Race builds require CGO-enabled toolchain on most platforms — **this conflicts with purego's CGO-free build**: race-tested binaries are built *with* CGO even if production builds are CGO-free. CI must test both configurations. (Flag combination verified as documented behavior; exact platform matrix: unknown — verify in Phase 0 CI setup.)
- **llama.cpp comparison harness is custom** (no such tool exists in Go stdlib or candidates): Faust must build it as a Faust-owned component (§7.4) implementing PRD §9 methodology — identical weights/quant/context/batch/hardware/sampling/offload; measure load time, TTFT, prompt-processing tok/s, generation tok/s, inter-token latency, peak RSS/VRAM, CPU/GPU util, alloc rate, GC activity, concurrent-session scaling. llama.cpp is invoked as an external binary (subprocess), outputs parsed into a common JSON schema.

### 6.2 Comparison table (§4D)

| Field | stdlib testing (+ race/fuzz) | Custom Faust harness |
|---|---|---|
| Library | `testing`, `runtime/race` | Faust internal `bench/` package |
| License | BSD-3-Clause | Faust |
| Latest release | Go 1.27.5 | — |
| Maintenance | Active | Faust-owned |
| Documentation | Go doc (verified) | Faust docs |
| Performance | N/A (tooling) | N/A |
| Safety | Race detector catches data races, not FFI/native faults | Must isolate native crashes per-process where needed |
| Platform support | All (race: CGO platforms) | All |
| CGO | Race builds need CGO toolchain | Harness itself CGO-free; spawns llama.cpp binary |
| Limitations | No cross-engine (llama.cpp) orchestration | Must implement metrics parsing/diffing |
| Verdict | **Recommended primary** for unit/fuzz/bench/race | **Recommended** (custom, required by §9) |

---

## 7. Custom Faust Components (API Sketches + Safety Rules)

All sketches are *proposed APIs* (not verified against any library — Faust-owned code). Rules are normative for implementation.

### 7.1 Arena allocator (`internal/memarena`)

```go
package memarena

// Arena owns one []byte slab (heap) or one mmap region. All allocations are
// bulk-freed by Reset/Free. Views are valid only until Reset.
type Arena struct{ /* slab, off, gen, stats */ }

func New(capHint int) *Arena                  // Go-heap slab, grows to next pow2
func NewMapped(size int64) (*Arena, error)    // mmap-backed (x/sys), read-only weights
func (a *Arena) Alloc(n int, align int) []byte // aligned sub-slice; panics if > remaining
func (a *Arena) Bytes() []byte                // whole slab as []byte (weights, currently 0..len)
func (a *Arena) Reset()                       // invalidate all views, gen++
func (a *Arena) Free()                        // release slab / unmap; idempotent
func (a *Arena) Stats() Stats                 // {Cap, Used, HighWater int64}
```

Safety rules:
1. Views returned by `Alloc`/`Bytes` are borrowed; holding them past `Reset`/`Free` is a contract violation — debug builds check `gen` and panic with a clear message.
2. Never store Go pointers inside arena memory unless the pointee outlives the arena (weights are raw bytes → fine; tensor metadata lives outside).
3. `Alloc` never returns overlapping live ranges; alignment padding counts against `Used`.
4. `Free` is idempotent and registers a `runtime.AddCleanup` safety net only for mmap arenas (unmap on GC if Close forgotten) — never for correctness on the hot path.
5. Growth: heap arenas grow by doubling up to a per-session cap; exceeding the cap returns an error (never silent unbounded growth — PRD §8).

### 7.2 Tensor pool (`internal/tensorpool`)

```go
package tensorpool

// Pool recycles fixed-shape intermediate tensor buffers per session.
// NOT safe for cross-session sharing; NOT for model weights.
type Pool struct{ /* map[Shape]chan []float32, cap limits */ }

func New(maxPerShape int) *Pool
func (p *Pool) Get(shape Shape, dt DType) []float32   // zeroed or dirty? — Get returns ZEROED slice
func (p *Pool) Put(shape Shape, dt DType, buf []float32) // drops if pool full (bounded!)
func (p *Pool) Drain() // return everything (session close)
```

Safety rules:
1. `Put` when pool is full **drops** the buffer (GC reclaims) — pool size is a hard cap, so worst-case retained memory is bounded by configuration, not by load. This is the property `sync.Pool` does NOT give (hence: do not use sync.Pool for tensors).
2. `Get` always returns a zeroed buffer of exactly the requested shape/dtype; recycled buffers are re-zeroed on Get (cost accounted in benchmarks) — callers must not assume contents survive Put.
3. Shapes are value keys (`struct{Dims [4]int; Dt DType}`); no allocation on the Get/Put fast path after warm-up (preallocated channels).
4. One Pool per session; concurrent use within a session is mutex-free via channels, but a buffer must never be Put twice (debug assertion via generation tag in debug builds).

### 7.3 FFI boundary (`internal/native`)

```go
package native

// Kernel is the ONLY place purego/CGO imports may appear (enforced by
// import restrictions in CI). Everything else is pure Go interfaces.
type DotQ8_0 func(dst []float32, q []byte, x []float32, n int) // example

type Backend interface {
    DotQ8_0(dst []float32, q []byte, x []float32, n int)
    // ...other native kernels, each with a pure-Go fallback
}

func Load(libPath string) (Backend, error) // purego Dlopen; falls back to Go impl on error
```

Safety rules:
1. purego is the default mechanism (CGO-free, cross-compile friendly). CGO is permitted only behind this package and only if a Phase-0 benchmark proves a kernel needs it; build tags keep the rest of Faust CGO-free.
2. Every native kernel has a pure-Go reference implementation used in tests (differential testing) and as fallback when the .so/.dll is absent.
3. Callbacks: create once at init, store the `uintptr`; never create callbacks in loops (2000-slot cap, Context7-verified).
4. Structs crossing the boundary must be hand-laid-out to match C; add `var _ = unsafe.Sizeof(...)` compile-time asserts.
5. No Go pointers stored into C-owned memory beyond the call duration; C never retains Go pointers after return.
6. Library search: explicit path or env-configured dir only — never implicitly trust CWD/PATH (supply-chain hygiene).

### 7.4 Benchmark harness (`bench/` + `cmd/faust-bench`)

```go
package bench

type Case struct {
    Model, Quant string
    CtxLen, Batch int
    Prompt string
    Sampling SamplingParams
    Offload string // "cpu" | "vulkan" | "mixed"
}
type Result struct {
    LoadMs          float64 `json:"load_ms"`
    TTFTMs          float64 `json:"ttft_ms"`
    PromptTokPerS   float64 `json:"prompt_tok_s"`
    GenTokPerS      float64 `json:"gen_tok_s"`
    InterTokenMsP50 float64 `json:"itl_p50_ms"`
    PeakRSSMB       float64 `json:"peak_rss_mb"`
    PeakVRAMMB      float64 `json:"peak_vram_mb"`
    CpuPct          float64 `json:"cpu_pct"`
    GpuPct          float64 `json:"gpu_pct"`
    GcRuns          int64   `json:"gc_runs"`
    AllocMBPerTok   float64 `json:"alloc_mb_per_tok"`
}
type Engine interface { Run(c Case) (Result, error) } // Faust and llama.cpp adapters
```

Safety/methodology rules (PRD §9): fixed machine profile recorded in every run (CPU model, RAM, GPU/driver, OS, Go/llama.cpp versions, git SHAs); identical weights/quant/ctx/batch per comparison; ≥3 repetitions with median reported; warm-up run excluded; raw JSON archived per run for auditability; kernel-level microbenchmarks (`testing.B`) live next to kernels, end-to-end comparisons live in the harness.

---

## 8. Golang GC Strategy (safe under pressure, bounded growth)

1. **GC stays ON.** No `SetGCPercent(-1)` in production paths. Raise the target moderately (e.g. `GOGC=200` via env or `debug.SetGCPercent(200)`) *only* combined with a memory limit — the limit is always respected (verified: "The memory limit is always respected by the Go runtime"), which makes the system safe under pressure by construction.
2. **Always set a soft memory limit** sized to the deployment budget (weights live in mmap — *outside* the limit — so the limit covers runtime heap: activations, KV cache metadata, tokenizer, buffers): `debug.SetMemoryLimit(budget)` at startup, overridable by `GOMEMLIMIT`. If the limit is below live heap, GC runs near-continuously but the process still progresses (verified doc behavior) — degraded, not deadlocked. Faust must additionally *shed load* (reject new sessions) before that point.
3. **Hot path allocates nothing.** Inference kernels write into arena slabs / tensor-pool buffers (§7.1–7.2); per-token allocations are limited to small metadata. Verification: `testing.AllocsPerRun` assertions in kernel tests + `runtime.MemStats` checks in bench harness.
4. **Bounded retention everywhere:** tensor pool hard cap (§7.2), arena per-session cap (§7.1), mmap total per model capped (§2.2), sync.Pool only for scratch `[]byte` (evictable by GC — acceptable precisely because eviction is safe there).
5. **Native handles:** release via explicit `Close()`; `runtime.AddCleanup` as safety net for mmap/Vulkan handles, **not** finalizers (verified guidance: "New Go code should consider using AddCleanup instead"). Never depend on either for prompt reclamation — they are backstops.
6. **Observability:** expose `runtime.MemStats` + `/memory/classes/total:bytes` delta in the bench harness and a debug endpoint; alert when heap approaches the soft limit. Track GC runs/alloc rate per PRD §9 metrics.
7. **Race/CI:** `-race` builds (CGO toolchain) in CI even though release builds are CGO-free; fuzz GGUF/Safetensors/ONNX parsers and arena bounds (§4G requirements).

### Phase-0 benchmark list (all **needs-benchmark** — no numbers claimed)

| # | Benchmark | Decides |
|---|---|---|
| B1 | CGO call overhead (empty func, pointer args) vs purego same signature | FFI mechanism (§1) |
| B2 | purego callback round-trip cost; callback creation in loop → cap behavior | callback-heavy designs |
| B3 | Q8_0 dot: Go SIMD vs purego→C kernel vs CGO→C kernel, same data | whether native kernels are worth it at all |
| B4 | Arena slab alloc+Reset vs `make([]byte)`+GC, 1 MiB–64 MiB blocks | arena viability + growth policy |
| B5 | Tensor pool Get/Put vs sync.Pool vs fresh alloc (allocs/op, ns/op) | pooling design (§7.2) |
| B6 | Gonum `dsp/fourier` FFT 512/1024/4096 vs Faust FFT sketch vs naive DFT | FFT choice (§4) |
| B7 | Gomplerate vs FFmpeg-CLI resample 48k→16k (quality: SNR vs reference; latency) | resampler (expect Gomplerate rejection confirmed) |
| B8 | `SetGCPercent`/`SetMemoryLimit` sweep under synthetic token-generation load (GC pause %, throughput) | GC config (§8) |
| B9 | stdlib JPEG/PNG decode + draw-scale vs tensor preprocessing kernel | image path (§5) |
| B10 | mmap weight reads (page-fault cost first-token) vs `os.ReadFile` | loader strategy |
| B11 | End-to-end Faust-vs-llama.cpp on one small GGUF (harness bring-up) | §9 methodology |

---

## 9. Primary Picks Summary

| Subsystem | Primary | Rejected (reason) |
|---|---|---|
| FFI (optional native kernels) | **purego** (CGO-free, Context7-verified API; callback cap documented) | CGO as default (build friction; keep as benchmark-justified alternative); hand asm (maintenance; SIMD first per PRD); pureffi (docs too thin — unknown) |
| GC control | **stdlib `runtime/debug`** (SetGCPercent/SetMemoryLimit; memory limit always respected) | `SetGCPercent(-1)` hot-path hacks (unbounded growth risk); finalizers (deprecated guidance → AddCleanup) |
| Arena | **Custom Faust arena** on Go slabs + mmap weights | stdlib `arena` experiment (requires `GOEXPERIMENT=arenas`; own docs warn use-after-free) |
| Tensor pooling | **Custom bounded pool** (§7.2) | `sync.Pool` for tensors (silent eviction; unbounded retention) — OK for scratch bytes only |
| CPU detection | **`golang.org/x/sys/cpu`** (verified feature vars incl. AVX-512/AMX/SVE2/I8MM) | — (R1 owns depth) |
| FFT | **Gonum `dsp/fourier`** (exists — GitHub-verified; Context7 FFT docs thin → Phase-0 API check) | Stdlib (no FFT exists — verified) |
| Resampling | **FFmpeg CLI** (streaming) / custom Faust sinc (offline option) | Gomplerate (stateless, no anti-aliasing, drops tail — source-verified) |
| Image stills | **stdlib `image/png|jpeg|gif`** | WebP pure-Go: unknown — route via FFmpeg |
| Video/audio decode | **FFmpeg/ffprobe CLI subprocess** behind `media` package (optional fluent wrapper: ffmpeg-go) | Linking FFmpeg libs (GPL + PRD §7 separation) |
| Testing | **stdlib testing/fuzz/race/bench** + custom llama.cpp harness (§7.4) | — |

## Verification trail

- Local Go 1.27.5: `go version`, `go doc runtime/debug.SetGCPercent`, `go doc runtime/debug.SetMemoryLimit`, `go doc runtime.SetFinalizer`, `go doc runtime.AddCleanup`, `go doc sync.Pool`, `$GOROOT/src/arena/arena.go` (build tag `goexperiment.arenas`), `$GOROOT/src/simd` listing, `$GOROOT/src/image` listing, `go list std | grep fourier/webp` (empty), `GOOS=linux go doc syscall.Mmap`.
- Context7 (actually called): resolve `purego` → `/ebitengine/purego`, query → Dlopen/RegisterFunc/NewCallback limits; resolve `gonum` → `/gonum/gonum`, query FFT → install docs only (thin); resolve `golang.org/x/sys/cpu` → `/golang/sys`; resolve `ffmpeg-go` → `/u2takey/ffmpeg-go`, query → Probe API; resolve `resample` → `/zeozeozeo/gomplerate`, query → source-level limitations.
- GitHub API: gonum license BSD-3-Clause, latest v0.17.0, pushed 2026-11-17, `dsp/fourier` file listing; purego license Apache-2.0, latest v0.11.3, pushed 2026-12-08; ffmpeg-go license Apache-2.0; gomplerate license Unlicense, pushed 2025-04-04.
- pkg.go.dev: `golang.org/x/sys/cpu` v0.51.0 — X86/ARM64 feature fields, BSD-3-Clause, Dec 2 2026.
- Unknown (not verified anywhere above): purego/CGO numeric overheads, FFT/library performance numbers, ffmpeg-go latest release, x/sys absolute latest version, Gomplerate release history, WebP pure-Go options, `-race` platform matrix details. All transition/performance questions are routed to the Phase-0 benchmark list (§8).
