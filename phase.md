# Faust — Phase Tracker

Project: high-performance Go inference engine (PRD: `prd.md`, blueprint: `ARCHITECTURE.md`).
Module: `faust` · Go 1.27.5 (host: windows/amd64, Ryzen 5 5600H, GTX 1650 + AMD Radeon).
Status convention: ✅ done · 🔄 in progress · ⏳ pending · ❌ blocked/rejected.

---

## 0. Done — architecture & research (commit `cae541e`)

- PRD (944 lines) analyzed via 4 parallel Context7 research agents.
- `ARCHITECTURE.md` (20/20 PRD §13 deliverables + 2 appendices).
- `docs/research/R1`–`R4` (1,449 lines) of verified evidence; `docs/research/README.md`.
- All facts tagged verified/unknown; no invented numbers.

Key decisions: bbredesen/go-vk (primary-conditional), christerso/vulkan-go, abrander/gguf, protobuf+generated ONNX bindings, custom Safetensors reader, edsrzf/mmap-go, custom tokenizers, purego default FFI, custom arena (Go arena experiment rejected), Gonum oracle/FFT, FFmpeg subprocess for media, GOMLX rejected as runtime (optional 2nd oracle).

---

## 1. Done — Phase 0: Feasibility, PoCs, benchmarks

### 1.1 Scaffold (commit `5079a1b`) ✅
- `go.mod`/`go.sum` pins (x/sys v0.51.0, purego v0.11.3, mmap-go v1.2.0, protobuf v1.36.12, gonum v0.17.0, christerso pseudo-version, abrander pseudo-version).
- `docs/contract.md` (shared Phase-0/1 contract, pins, coding rules, build tags, benchmark JSON schema, commit convention).
- `Makefile` + `scripts/build.ps1`, `.github/workflows/ci.yml` (Windows+Linux, amd64).
- `cmd/faust` (version/devices stubs), `cmd/faust-bench` stub, `internal/hw` stub, `tools.go`, `poc/README.md`.
- Verified: `go build ./...`, `go vet ./...`, `faust devices/version` run.

### 1.2 SIMD PoC (commit `867f0a8`) ✅ — `poc/simd/`
- `GOEXPERIMENT=simd` required on go1.27.5; build fails without it (verified).
- Portable `simd`: dot 4096 scalar 3724 ns/op → 875.8 ns/op (~4.3x); archsimd 777.4 (~4.8x).
- MatVec 1024×1024: scalar 0.771 ms → simd 0.276 ms (2.8x).
- Q8_0: scalar 6645 ns/op, simd 8738 ns/op (slower — portable simd lacks int8 widening MAC; archsimd Int8x32 needed in Phase 4).
- Cross-compile: linux/arm64 and js/wasm both exit 0 (compile-only; runtime unknown).
- Feature matrix: AVX/AVX2/FMA true; AVX512 false; VectorBitSize 256; Emulated false.

### 1.3 FFI benchmarks B1–B3 (commit `33d85fd`) ✅ — `poc/ffi/`
- B1 empty call: Go 0.26 ns, CGO 28.7 ns, purego 127.5 ns (purego 4.4× CGO).
- B2 callback ×100: CGO 9.45 µs, purego 9.76 µs; 2000-slot cap (R4-verified) → create once at init.
- B3 Q8_0 dot: scalar wins at n=32 (87 ns vs 208 CGO / 754 purego); C wins at n=4096 (2046 ns vs 10,974 scalar).
- Decision: dispatch FFI per-row/matvec, never per-block; default purego, CGO only if ≥2× at row granularity.

### 1.4 Vulkan PoC P1–P10 (commit `8ed77c4`) ✅ — `poc/vulkan/`
- bbredesen/go-vk (primary): P1/P3/P6 PASS on Windows, both GPUs (GTX 1650 + AMD Radeon). Compute dispatch + readback verified (`c[0..3]=[0 3 6 9]`, 1024 floats correct).
- christerso/vulkan-go (rejected primary): does not compile on Windows (undefined purego.Dlopen; loader Linux-only). PASS on Linux/lavapipe (WSL2).
- Decision: bbredesen = PRIMARY Vulkan binding. Subgroup/timeline = hardware-supported (vulkaninfo), but binding pNext-by-value quirk means Phase 5 must read return values.
- Shared `add.spv` (vec4 add, push-constant count) compiled with glslangValidator 11:16.1.0.

### 1.5 Misc benchmarks B4–B10 (commit `8ed77c4`) ✅ — `poc/misc/`
- B4 arena: 1.3/1.4/1.5 ns/op, 0 allocs vs make 85 µs/2.23 ms/7.47 ms. Custom arena confirmed.
- B5 pool: bounded channel 846 ns vs sync.Pool 41 ns → Phase 1 uses mutex+slice stack.
- B6 FFT: Gonum adopted (correct ≤1e-9 vs naive DFT, 0 allocs; RealFFT 2× faster than complex FFT).
- B8 GC: GOGC 100→18.1 ms, 200→8.6 ms, 400→8.8 ms; SetMemoryLimit always respected.
- B9 image: stdlib PNG 9.5 ms, JPEG 8.3 ms → viable for Phase 7.
- B10 mmap: first-touch 120.5 ms (2227 MB/s) vs ReadFile 193.1 ms (1390 MB/s, 256 MiB alloc) → mmap confirmed.
- `poc/benchdata/machine.json` (Ryzen 5 5600H, 13 GiB, GTX 1650 + AMD Radeon, gcc 15.2).

### 1.6 Phase 0 gate (commit `33d85fd`) ✅ — `docs/PHASE0-GATE.md`
- bbredesen = PRIMARY Vulkan; christerso rejected.
- Gonum FFT adopted.
- Default FFI = purego; CGO only with ≥2× row-granularity proof.
- GOMLX investigated → rejected as runtime (optional 2nd oracle).

---

## 2. Done — Phase 1: Core tensor engine (partial)

### 2.1 CPU features (commit `28ef2e0`) ✅ — `internal/cpufeat/`, `internal/hw/`
- x/sys/cpu v0.51.0 detection: AVX/AVX2/AVX512F/AVX512BW/FMA3/AVXVNNI/SSE42/NEON/SVE2.
- Host: AVX2=true, AVX512=false, FMA3=true (matches poc/simd).
- Detector seam for future klauspost/cpuid.
- hw.Info() signature preserved; Model from env or "unknown".

### 2.2 Core types (commit `68dc215`) ✅ — `internal/tensor/`, `internal/ir/`, `internal/ir/opt/`
- tensor: DType (F32..Q6_K), Shape with overflow-checked Numel, Tensor struct, Validate, F32s (copy-based, Phase 1), Contiguous.
- ir: OpID (10 ops), Value, Node, Graph, Validate (topological, no shadows).
- opt: ShapePropagate (MatVec/MatMul/Add/Mul/RMSNorm/LayerNorm/Softmax/RoPE/SiLU/GELU), DeadCodeElim with renumbering.
- All tests pass.

### 2.3 Memory (commit `3058253`) ✅ — `internal/memarena/`, `internal/tensorpool/`, `internal/mmapx/`
- memarena: Arena with Alloc/Bytes/Reset/Free/Gen/Stats; cap-exceeded error (never panic/unbounded); 64B alignment.
- tensorpool: bounded pool with mutex+slice stack (Phase-0 lesson applied); Get/Put/Stats/Len; -race clean.
- mmapx: edsrzf/mmap-go wrapper with size guard, Linux madvise, Close ownership, AddCleanup safety net.
- All tests pass (-race clean).

### 2.4 Scalar kernels ✅ — `internal/kern/`
- 10 scalar kernels (MatVec, MatMul, Add, Mul, RMSNorm, LayerNorm, Softmax, RoPE, SiLU, GELU) over `[]float32`; exact GELU via `math.Erf`; length/shape errors wrap `ErrShape`, no happy-path allocs or panics.
- `types.go` (`Attrs`, `KernelFunc`), `registry.go` (10 default ops registered at init), `exec.go` (IR interpreter: shape propagation, precomputed attrs, fixed arg scratch).
- `internal/plan/`: CPU placements + liveness-based scratch offsets with overflow guards (Phase 2 dependency).
- `internal/hw/vulkan.go`: binding-free Vulkan probe facade (`RegisterVulkanProbe`/`VulkanDevices`), defensive copies, race-clean; no Vulkan imports.
- Tests: independent float64 oracle per kernel + `AllocsPerRun==0` per kernel; executor error paths + 0-alloc `Run`; Gonum-oracle graph demos (MatMul→Softmax, MatVec→SiLU→GELU); planner liveness/overflow; hw probe concurrency.
- `poc/simd` files now carry `//go:build goexperiment.simd`, matching their documented gate; default `go vet ./...`/`go test ./...` are green.

---

## 3. Done — Phase 1 completion

- [x] 2.4 internal/kern scalar kernels + registry + Exec.
- [x] Plan package (internal/plan) — placement/buffer planning (Phase 2 dependency).
- [x] hw Vulkan probe facade (internal/hw device enumeration shared by CPU/Vulkan).
- [x] Exit criteria (ARCH §19 Phase 1): all 10 §7-priority ops have scalar kernels + oracle tests; 0 allocs/run after warm-up; arena cap-exceed/double-Put error under test (P1.3); CPU-only graph execution demo matches Gonum oracle.
- Evidence: `gofmt -l .` empty; `go vet ./...` clean; `go test ./... -count=1` all packages ok; `go test -race ./internal/... -count=1` all ok; `GOEXPERIMENT=simd go test ./poc/simd/...` ok.

---

## 4. Done — Phase 2: GGUF + Safetensors

- [x] `internal/format/ggufx` validation wrapper over abrander/gguf (header count caps before library alloc, offset/alignment checks, GGML→DType/QuantInfo mapping). Tensor bytes are sliced from `internal/mmapx` mappings because the library's own mmap is Unix-only — verified finding, `Bytes()` returns `ErrUnsupported` on Windows.
- [x] Custom Safetensors reader + sharding (`internal/format/safetensors`, stdlib only): 100 MiB header cap, duplicate-key scan, overlap/offset checks, dtype reject-list (F4/F6/F8/C64/F64 recognized-then-refused), `weight_map` resolution with path-traversal rejection.
- [x] `internal/format/hfconfig` (stdlib encoding/json, explicit presence/type checks, HF defaults).
- [x] `internal/mmapx` integration for weight residency (ggufx).
- [x] Tokenizer stack (`internal/tokenizer`): GGUF KV builder, HF tokenizer.json subset, SentencePiece `.model` wire reader, bounded BPE encode/decode. (Offline tiktoken ranks: not implemented — no counting use case yet; tracked as open issue.)
- [x] First architecture adapter `models/llama`: layer-0 RMSNorm→MatVec(Q)→SiLU IR from GGUF/Safetensors+config (full transformer is Phase 3).
- [x] Fuzz harnesses for all parsers (`FuzzGGUFHeader`, `FuzzOpen`, `FuzzFromSentencePiece`, `FuzzFromHFJSON`).
- [x] Exit criteria: tiny GGUF + sharded Safetensors load to identical IR (deep-equal test); pickle magic rejected at sniffing (`format.Sniff`/`ErrPickle`); adapter graph runs on the Phase 1 executor vs a float64 hand oracle with 0 allocs/run.
- [ ] ≥10 min/target fuzz soaks: 5 s smoke runs passed per target at this gate; long soaks run as CI soak jobs (open issue).
- Evidence: `gofmt -l .` empty; `go vet ./...` clean; `go test ./... -count=1` all packages ok; `go test -race ./internal/format/... ./internal/tokenizer/... ./models/... -count=1` ok; fuzz smoke (5 s/target) PASS ×3.

---

## 5. Done — Phase 3: Basic LLM inference

- [x] Transformer execution (decode loop; prefill is token-by-token in this scalar phase), attention MHA/GQA (`kern.Attention`), RoPE, RMSNorm, KV cache v1 (block-paged `internal/kvcache`).
- [x] Sampling algorithms (greedy, temperature, top-k, top-p, seeded RNG), streaming generation (callback).
- [x] `faust` public API v1 (`faust.go`: Engine/Model/Session/Generate/GenerateText/Reset/Close, functional options).
- [x] `internal/session` lifecycle, cancellation (`context.Context` between steps), concurrency contract (one Session per goroutine; shared read-only Model).
- [x] `internal/kvcache` blocks + prefix sharing (`Fork` with refcounted blocks and copy-on-write).
- [x] Golden-output tests vs an independent float64 reference implementation (greedy, fixed seed) + seeded-sampling reproducibility.
- [x] B11 harness bring-up (`internal/bench` + `cmd/faust-bench`, JSON schema per contract §5). llama.cpp comparison run and archived JSON remain open (needs the external binary + real model).
- [x] Exit criteria: end-to-end streaming on a tiny GGUF (CPU-only, CGO-free); token-for-token match vs float64 oracle; sessions isolated under `-race`.
- Evidence: `gofmt -l .` empty; `go vet ./...` clean; `go test ./... -count=1` all packages ok; `go test -race . ./internal/session/... ./internal/kvcache/... -count=1` ok.
- Known limits: F32 weights only (quantized kernels are Phase 4); KV gather is per-layer scratch copy; single-sequence decode (batching is Phase 8).

---

## 6. Partial — Phase 4: CPU performance optimization

- [x] Portable SIMD tier (`dot_simd.go`, `//go:build goexperiment.simd`) with runtime dispatch; scalar stays the oracle. Measured MatVec 1024²: scalar 2.01 ms → SIMD dot 0.71 ms (2.8×).
- [x] Fused Q8_0 MatVec (`internal/quant`): 0 allocs, differential-tested vs dequantize-then-scalar; block registry + layout validation. Other GGML types still pending.
- [x] Cache-aware k-blocked MatMul (`MatMulBlocked`, 256³ = 13.3 ms) and multithreaded MatVec (`MatVecParallel`, 4 workers 0.58 ms vs 2.01 ms scalar = 3.5×; SIMD+parallel 0.36 ms = 5.6×). Parallel path allocates 9 objects/call (per-call goroutines) → explicit API, not the default.
- [x] GC config from B8 applied in `faust.Open` when a budget is set: `SetGCPercent(200)` + `SetMemoryLimit` (GC always on).
- [ ] archsimd Int8x32 for Q8_0 (portable simd lacks int8 widening MAC; Phase-0 finding) and remaining quant types (Q4_0…Q6_K).
- [x] llama.cpp-style integer vec_dot for Q4_0/Q8_0/Q6_K (2026-12-14): activations quantized once per matvec to Q8_0/Q8_K int8 blocks, weights dotted with AVX2 maddubs/madd in `internal/native/csrc/faustkern.c` (purego SyscallN, `make native`; Go integer tier in `internal/quant/q8act.go` is the identical-spec fallback). Measured on Ryzen 5 5600H: Q4_0 7680×2048 3.63→1.76 ms (1 thread), Q6_K 2048² 1.33→0.35 ms; LFM3-1.7B end-to-end decode 2.2→13.2 tok/s at defaults (session default threads is now NumCPU capped at 16). MatMul prefill for Q8_0/Q6_K no longer dequantizes whole matrices to F32 per call.
- [ ] Tiled GEMM prefill (llama.cpp llamafile sgemm analogue), persistent threadpool, and in-place KV attention (no per-token Gather copy) — the remaining decode/prefill gaps vs llama.cpp.
- [ ] Per-worker scratch pool to make multithreaded execution allocation-free, then adopt it in the runtime behind a measured threshold.
- [ ] FFI decision: B3 measured scalar wins at n=32 and C wins at n=4096 (phase.md §1.3); no row-granularity ≥2× CGO proof yet → stay pure-Go, revisit with fused kernels.
- [ ] Exit criteria: SIMD tier correctness vs scalar oracle ✅ (differential tests in both builds); quant kernels beat dequantize-then-Gonum on allocation counters ✅ (Q8_0: 0 allocs vs dequant temp); 0 hot-path allocs/token ⏳ (parallel path pending pool).

---

## 7. Partial — Phase 5: Vulkan backend

- [x] Device manager v1 (`internal/vkbackend`, `faust_vulkan` tag): instance creation, physical-device enumeration, API/driver version reporting, registered into `hw`; `faust devices` reports real GPUs (verified on host: AMD Radeon 1.3.260 + GTX 1650 1.4.357). Feature/limit probe is PoC-verified (`poc/vulkan`) but not yet in vkbackend.
- [x] GPU offload path (2026-12-14, parallel agents + DeepSeek review): device manager with lazy init + discrete-first selection, 85%-of-device-local-heap budget minus live bytes, per-weight device-local buffers (packed upload via staging, 4-byte-padded ranges), descriptor pool with freed sets, persistent device-local activation/output buffers with host staging copies in the same command buffer, one fence (2 s timeout → dead-device CPU fallback). Session placement: `Model.OffloadGPULayers` (last N / all fitting, output matrix included, rollback on error), `faust.WithGPUOffloadLayers`, CLI `--gpu-layers`. Registration single-sourced in `faust_vulkan.go` (tag-gated).
- [x] SPIR-V shaders via glslangValidator (`internal/vkbackend/shaders/`, `make shaders`): quantized MatVec + prefill MatMul (all tokens per dispatch) for Q4_0/Q6_K, word-load unpack (4 values/thread), workgroup-per-row reduction. Verified vs dequant oracle on GTX 1650.
- [ ] Suballocator (VMA-lite), pipeline cache, command/queue scheduler (whole-graph batching), tiled GEMM, remaining GPU kernels (attention, softmax, RMSNorm, RoPE, fused transformer ops).
- [ ] Hybrid CPU/GPU scheduler (cost model, §9.4). Measured on GTX 1650: GPU decode ~11 tok/s vs CPU ~15–27, prefill ~17 vs ~15–31 tok/s (thermal variance) — offload is opt-in only until graph-batched submission + subgroup kernels land; CPU stays the placement default.
- [ ] macOS/MoltenVK matrix (P8) — subgroup/timeline/float16/push-constant limits.
- [ ] Exit criteria: compute dispatch+readback on real GPU; placement wins only where measured; graceful CPU fallback.

---

## 8. Partial — Phase 6: ONNX frontend

- [x] Protobuf-generated `onnx.proto` bindings (`internal/format/onnxproto/`, protoc 29.3 + protoc-gen-go v1.36.12 matching the pinned runtime; source vendored with regeneration docs).
- [x] ONNX frontend (`internal/format/onnxfront`): size-capped unmarshal → ir_version/opset validation → lowering to IR with propagated shapes. Supported: MatMul, Gemm (incl. transB on initializers and materialized C bias), Add, Mul, Softmax (last axis), LayerNormalization, RMSNormalization, Relu, Gelu (exact), Identity aliasing, Constant.
- [x] Supported-op/opset/dtype matrix (`SupportedMatrix()`, cross-checked against the live kernel registry in tests). Unsupported ops (Conv, Reshape, Transpose, Gather, ReduceMean, Div, Sub, Erf, Sigmoid, Attention) are import errors, never silent.
- [x] Exit criteria: MatMul→Relu→Softmax and Gemm(transB+bias) graphs import and execute on CPU matching hand oracles; symbolic dims, FLOAT16 weights, new opsets, and foreign domains rejected at import.
- [ ] Constant folding, graph simplification, backend partitioning (optimizer passes exist; ONNX-specific folding pending).
- [ ] Movement ops (Reshape/Transpose/Gather) and broader dtype coverage (F16/BF16) with the Phase 4/7 kernel work.

---

## 9. Partial — Phase 7: Audio, image, video

- [x] Audio front-half (`internal/audio`): periodic Hann window, STFT power spectra (Gonum FFT plan reused), HTK mel filterbank + log-mel; differential test vs a naive DFT oracle and a 440 Hz peak-bin test.
- [x] Media decode via FFmpeg/ffprobe subprocess (`internal/media`): context-bounded probe + f32le PCM decode with a pipe-enforced sample cap; verified against a generated WAV on this host's FFmpeg.
- [ ] Audio back-half: resampling decision (FFmpeg aresample vs windowed-sinc), Whisper-class encoder wiring.
- [ ] Image/vision: preprocessing kernels, convolution, ViT, VAE, diffusion components (stdlib decode is B9-viable).
- [ ] Video: frame processing, temporal attention, 3D convolution, spatial/temporal ops.
- [ ] Exit criteria: multimodal inference on shared runtime; media decode stays out-of-process (decode boundary done).

---

## 10. Partial — Phase 8: Advanced inference

- [x] Paged KV cache (Phase 3 `internal/kvcache`) + prefix sharing primitive: `Session.Fork` shares blocks copy-on-write; child/parent streams verified identical to the unfurled baseline under `-race`.
- [ ] Continuous batching, hash-keyed prefix cache reuse, quantized KV cache.
- [ ] Speculative decoding.
- [ ] Operator fusion, graph execution caching.
- [ ] Multi-device execution where practical.
- [ ] Exit criteria: throughput improvement measured on B11 harness; correctness maintained (fork correctness ✅; throughput pending).

---

## 11. In progress — Phase 9: Production readiness

- [x] Cross-platform builds verified locally: linux/arm64, darwin/arm64, windows/arm64, linux/amd64 all build CGO-free; CI gains a cross-compile matrix and a GOEXPERIMENT=simd kern job (`.github/workflows/ci.yml`).
- [x] Fuzz soak on this host: ggufx 60 s (6.4M execs), safetensors + both tokenizer targets 15 s each — zero panics. (24 h runs are CI-campaign work, not a local gate.)
- [x] Dependency audit: `go mod verify` clean; every module pinned (ARCH §17); no runtime network fetches.
- [x] Documentation: README quick start + current status; phase tracker; contract; research notes.
- [ ] Performance regression testing (needs archived B11 baselines on stable hardware).
- [ ] Packaging + stable API (no release process or v1.0 freeze yet).
- [ ] Exit criteria: all tests pass on all target platforms (arm64 runtime matrix pending); fuzz runs (24 h) zero panics; API frozen at v1.0.

---

## 12. Architecture deliverables status (PRD §13)

| # | Deliverable | Status |
|---|---|---|
| 1 | Executive overview | ✅ ARCH §1 |
| 2 | Architectural design & subsystems | ✅ ARCH §2 |
| 3 | System architecture diagram | ✅ ARCH §3 (mermaid) |
| 4 | Module & package structure | ✅ ARCH §4 |
| 5 | Tensor & graph IR design | ✅ ARCH §5 (implemented: tensor/IR/opt/kern executor/plan) |
| 6 | GGUF/ONNX/Safetensors import arch | ✅ ARCH §6 (GGUF+Safetensors implemented; ONNX is Phase 6) |
| 7 | CPU kernel & SIMD strategy | ✅ ARCH §7 (scalar tier implemented; SIMD tiers are Phase 4) |
| 8 | Memory allocation & GC strategy | ✅ ARCH §8 (implemented) |
| 9 | Vulkan backend architecture | ✅ ARCH §9 (not yet implemented) |
| 10 | FFI & native integration strategy | ✅ ARCH §10 (decided) |
| 11 | LLM inference architecture | ✅ ARCH §11 (decode loop + KV cache implemented; batching is Phase 8) |
| 12 | Audio/image/video support arch | ✅ ARCH §12 (not yet implemented) |
| 13 | Public Go API design | ✅ ARCH §13 (not yet implemented) |
| 14 | Benchmarking methodology & goals | ✅ ARCH §14 (Phase 0 measured) |
| 15 | Security & memory-safety considerations | ✅ ARCH §15 |
| 16 | Dependency discovery & comparison report | ✅ ARCH §16 |
| 17 | Selected library & tech stack (versions) | ✅ ARCH §17 |
| 18 | Custom Faust library development specs | ✅ ARCH §18 |
| 19 | Phased implementation roadmap | ✅ ARCH §19 (Phases 0–9) |
| 20 | Technical risks, bottlenecks, mitigation | ✅ ARCH §20 |

---

## 13. Git history summary

| Commit | Phase | Scope |
|---|---|---|
| `cae541e` | Docs | Architecture + R1–R4 research |
| `5079a1b` | P0 | Scaffold (module, contract, CI, CLI stubs) |
| `8ed77c4` | P0 | Bench (B4–B10) + machine profile + bbredesen Vulkan P1/P3/P6 |
| `867f0a8` | P0 | SIMD PoC (GOEXPERIMENT=simd) + GOMLX decision |
| `33d85fd` | P0 | FFI B1–B3 + christerso BLOCKED + gate decisions |
| `28ef2e0` | P1 | cpufeat + hw probe |
| `68dc215` | P1 | tensor + IR + optimizer skeleton |
| `3058253` | P1 | memarena + tensorpool + mmapx |
| `ff6b517` | P1 | scalar kernels + registry + exec + plan + hw Vulkan facade + CI gate |
| `08afbd7` | P2 | ggufx + safetensors + hfconfig + tokenizer + llama adapter + mmapx residency |
| `b440d87` | P3 | public faust API + session decode + kvcache + attention + sampling + B11 harness |
| `80a24e7` | P4 | SIMD dot tier + Q8_0 fused kernel + parallel MatVec + blocked MatMul + GC config |
| `6a5a175` | P5 | vkbackend device manager (faust_vulkan) + hw probe wiring |
| `5f90cde` | P7 | audio STFT/mel (Gonum FFT) + FFmpeg media boundary |
| `ecd6665` | P6 | onnxproto bindings + onnxfront lowering + Relu op |
| `4608e7f` | P8 | Session.Fork prefix sharing (copy-on-write KV) |
| `44b1420` | P9 | cross-compile CI matrix + SIMD CI job + fuzz soaks + README quick start |

---

## 14. Open issues / known gaps

1. Phase-0 benchmark numbers are single-rep; rerun `-count=3` before quoting externally.
2. `ARCHITECTURE.md` §16.2 GOMLX entry added; verify table formatting.
3. Fuzz soaks ≥10 min/target not yet run (5 s smokes pass); schedule as CI soak jobs in Phase 9.
4. Offline tiktoken (vendored ranks + `SetBpeLoader`) not implemented; no counting use case in the current milestone.
5. LFM3-1.7B-QAD-Q4_0.gguf (arch `lfm3`, Q4_0): inspectable, not runnable. Discovered facts for the adapter: 24 layers, hidden 2048, 16 heads, per-layer kv-head array (0 = short-conv layer, 4 = attention), key/value len 128, sliding window 256 + pattern array, rope dim 128 (base 1e6, swa 1e4), shortconv l_cache 7, ffn 7680, ctx 262144, vocab 128000, token_embd Q6_K, tied output (no output.weight). Tensor names: blk.N.shortconv.{conv,in_proj,out_proj}, blk.N.attn_{q,k,v,output,gate,q_norm,k_norm}, blk.N.post_{attention,ffw}_norm. Remaining work: quantized session path (Q4_0 kernel exists) + lfm3 adapter.
6. abrander/gguf zero-copy `Bytes()` is Unix-only; ggufx slices tensor data from `mmapx` instead (Windows-verified). Revisit only if upstream adds a Windows mmap.

---

*Last updated: 2026-12-10 · Phases 0–3 complete (CPU decode runs on GGUF + Safetensors and matches the float64 oracle)*