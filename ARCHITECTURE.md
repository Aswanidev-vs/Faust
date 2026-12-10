# Faust Inference Engine — Architecture

> **Deliverable:** this document only. It is a design blueprint, not code.
> **Requirements source:** `prd.md` (944 lines). **Evidence base:** `docs/research/R1-cpu-simd-quant.md`, `R2-vulkan.md`, `R3-model-formats.md`, `R4-ffi-memory-media.md`. Facts about libraries are asserted only where R1–R4 tag them verified; research `unknown` / `needs-benchmark` markers are preserved. Numbers labelled **target** are design targets, not measurements.
>
> **Anchor constraints (non-negotiable invariants):**
> 1. CPU backend works fully without Vulkan; Vulkan is an optional accelerator, never a precondition.
> 2. No pickle loading in-process, ever. `.pt`/`.bin` conversion is an offline tool; pickle magic is rejected at format sniffing.
> 3. Majority of Faust is pure Go. Native code (CGO/purego/asm) is isolated behind internal interfaces and must earn its place by benchmark.
> 4. Safe public API: no `unsafe` leaks, no raw mapped slices past `Close`, explicit ownership/lifetimes everywhere.
> 5. Graph formats, weight formats, config, and tokenizers are distinct responsibilities (PRD §3).
> 6. No per-goroutine GC disable exists in Go; the GC strategy (§8) is process-global, memory-limited, and allocation-avoidant — safe under pressure, bounded growth.
> 7. Dependency hierarchy (PRD §4F): stdlib → stable Go library → wrapper → isolated native → custom Faust code. Custom code only where research shows no suitable library.
> 8. Performance claims require reproducible benchmarks (PRD §9). Every kernel ships a scalar oracle + fuzz/race/bench (§18).

---

## 1. Executive overview

Faust is an independent, Go-primary inference engine (PRD target Go 1.27.1+; research toolchain go1.27.5 windows/amd64) aiming to match or surpass llama.cpp on selected GGUF LLM workloads (PRD §1, §9) without being a wrapper around it or any other runtime. It supports three model ecosystems — GGUF, ONNX, Safetensors+config — through one tensor engine, one graph IR, and pluggable CPU/Vulkan backends (PRD §5).

**Positioning decisions (from R1–R4):**

- **LLM-first, multimodal-ready.** Phase 1–3 deliver a working decoder-only LLM path (Llama/Qwen/Mistral/Gemma-class, PRD §6) on the shared tensor runtime; audio/image/video reuse the same IR and backends (§12), with media decode kept outside the engine core (FFmpeg subprocess, R4).
- **CPU backend is the correctness and portability baseline.** Scalar kernels always exist; SIMD tiers (`simd`/`archsimd` behind `GOEXPERIMENT=simd`, R1) and Vulkan accelerate where dispatch proves them correct and faster. Nothing in the public API requires a GPU.
- **Vulkan is primary-conditional.** `christerso/vulkan-go` (purego, no CGO) is the primary candidate *only* if the R2 PoC gate P1–P10 passes — including a Windows/macOS loader fix, since its generated loader is Linux-only today (R2 §1.1, verified). `bbredesen/go-vk` is the fallback primary (Vulkan 1.0–1.4 coverage, MoltenVK-tested, but CGO + beta). A Faust-owned thin binding over `libvulkan` via purego is the scoped final fallback (R2 §5). Until PoC passes, Vulkan work is gated, not assumed.
- **Quantization is custom.** No Go library implements GGUF quant kernels (R1 §3.1 verified negative; Context7 found only Rust/C++). Faust writes fused dequant+dot kernels directly on compressed blocks (Q4_0/Q8_0/Q4_K/Q5_K/Q6_K first; IQ via registry), using Gonum only as a test oracle.
- **Formats:** `abrander/gguf` behind a Faust validation wrapper (R3); `google.golang.org/protobuf` + Faust-generated ONNX bindings (R3 — gonnx runtime and ORT wrappers rejected); custom Safetensors reader (R3 — format is ~200 lines of stdlib Go, and Faust needs sharding + dtype reject-lists no candidate provides); `edsrzf/mmap-go` behind a thin wrapper (R3).
- **FFI:** purego is the default mechanism for any optional native accelerator; CGO only if a Phase-0 benchmark (R4 B1–B3) proves it per-kernel. The Go `arena` experiment is **rejected** (requires non-default `GOEXPERIMENT=arenas`; own docs warn use-after-free) — Faust builds its own arena (R4).
- **Honesty rule.** Where R1–R4 leave a fact `unknown` (e.g. subgroup/timeline support in both Vulkan bindings, arm64 SIMD runtime behaviour, all FFI/FFT performance numbers), this document leaves it `unknown` and routes it to a PoC or benchmark gate. No version, date, license, API, or benchmark number appears here that is not in R1–R4.

**What success looks like (targets, not claims):** CPU-only GGUF LLM inference with zero-copy mmap weights; prompt processing and token generation with streaming; Vulkan offload that is measurably faster for large matmuls and falls back cleanly; ONNX import of transformer graphs with explicit unsupported-op errors (never silent partial execution); multimodal inference on the same runtime. §14 defines how each claim is measured against llama.cpp under identical conditions.

---

## 2. Architectural design and major subsystems

Faust is layered so that no subsystem depends on a concrete backend or a concrete format. The 13 PRD §5 components map to packages as follows (details §4, IR §5):

| PRD §5 component | Faust owner | Key responsibilities | Must not know about |
|---|---|---|---|
| Model Import Layer | `internal/format/*` (§6) | Parse GGUF/ONNX/Safetensors+config into IR; validation wrapper is the security boundary | Kernels, devices |
| Tensor Engine | `internal/tensor` | Dtype/shape/layout/stride value types, views, ownership, bounds | File formats (sees only validated tensors) |
| Unified IR | `internal/ir` (§5) | Graph, nodes, ops, quantized tensors, placement annotations | Backend APIs |
| Graph Optimizer | `internal/ir/opt` | Constant folding, fusion candidates, dead-node elimination, shape propagation | Device memory |
| Execution Planner | `internal/plan` | Placement (CPU/Vulkan), partition points, buffer/pipeline planning, cost hints | Kernel implementations |
| Kernel Registry | `internal/kern` (§7) | Op → kernel dispatch per backend/dtype/features; scalar oracle for every kernel | File formats |
| CPU Backend | `internal/kern`, `internal/cpufeat` | Scalar + SIMD tiers, feature detection, thread scratch | Vulkan types |
| Vulkan Backend | `internal/vkbackend` (§9) | Device, suballocator, descriptor pools, pipeline cache, scheduler | GGUF/ONNX types |
| Memory Manager | `internal/memarena`, `tensorpool` (§8) | Arenas, tensor pools, mmap arenas, budgets, GC config | Graph semantics |
| KV Cache Manager | `internal/kvcache` (§11) | Paged/block KV storage, prefix sharing, quantized KV (staged) | Tokenizers |
| Session Manager | `faust` (public pkg) + `internal/session` | Lifecycle, budgets, streaming, cancellation, concurrency rules | Kernel internals |
| Hardware Abstraction Layer | `internal/hw` | Device enumeration/capability probe shared by CPU/Vulkan dispatch | Model formats |
| Public Go API | `faust` root package (§13) | Safe, idiomatic facade; all implementation types private | Everything below |

**Interaction rules:**

1. Importers produce **only** IR + validated weight views. Weights stay mmap-backed `[]byte` (zero-copy); the planner decides residency (host vs device) — importers never copy weights to "native" Faust tensors unless a backend requires a layout conversion, and that conversion is planner-owned.
2. The optimizer is backend-agnostic and pure (graph → graph). Fusion decisions are annotations; the planner realizes them per backend.
3. Kernels are the only place `unsafe`/`archsimd` values may live, and only inside `internal/kern` leaf files (R1 ownership rules). Every kernel has a scalar reference with identical semantics; SIMD/Vulkan implementations are differential-tested against it.
4. The memory manager owns all allocation policy (arenas, pools, mmap caps, GPU suballocation). No other package calls `malloc`-equivalents or `make` on hot paths except through it.
5. `internal/native` (FFI boundary, §10) is the *only* package allowed CGO/purego imports; everything else sees pure-Go interfaces with a Go fallback per kernel.
6. Media decode (`internal/media`, §12) is a sibling subprocess boundary: it hands decoded PCM/frames to the tensor engine and never links FFmpeg (GPL stays outside the process).

**SIMD package placement decision:** all `simd`/`archsimd` code lives in `internal/kern` implementation files selected by build tags (`kern_scalar.go` baseline everywhere; `kern_amd64.go`, `kern_arm64.go`, `kern_wasm.go` tiers). `archsimd` values never cross a package boundary, are never stored in heap aggregates, and are never retained across calls (R1 §1.1 doc constraints). This isolates experimental-API churn (R1: absent from `api/go1.27.txt`, present in master `api/go1.28.txt`; "not subject to the Go 1 compatibility promise") to one package behind `GOEXPERIMENT=simd`.

---

## 3. System architecture diagram

```mermaid
flowchart TB
    subgraph PUB["Public SDK — package faust (§13)"]
        API["Engine / Session / Generate (streaming)"]
    end
    subgraph IMP["Model Import Layer (§6) — all input untrusted, all parsers fuzzed"]
        GGUF["ggufx wrapper<br/>abrander/gguf + validation"]
        ONNX["ONNX frontend<br/>protobuf + generated bindings"]
        ST["Safetensors reader (custom)<br/>+ config.json (stdlib json)"]
        TOK["Tokenizers (custom)<br/>HF json / SentencePiece / GGUF"]
    end
    subgraph CORE["Core runtime (§2, §5)"]
        IR["Unified IR: tensors, graph, ops, quantized types"]
        OPT["Graph optimizer<br/>fold · fuse · shape-propagate"]
        PLAN["Execution planner<br/>placement · partitioning · buffer plan"]
        KREG["Kernel registry"]
        MEM["Memory manager (§8)<br/>arena · tensorpool · mmapx · budgets"]
        KV["KV cache manager (§11)"]
        SES["Session manager<br/>lifecycle · streaming · cancel"]
    end
    subgraph CPU["CPU backend (§7) — always available"]
        DETECT["x/sys/cpu feature detection"]
        SCALAR["Scalar kernels (oracle, every op)"]
        SIMD["simd/archsimd tiers<br/>amd64 · arm64 · wasm"]
        NATIVE["internal/native: purego (default)<br/>CGO only if benchmark wins"]
    end
    subgraph VK["Vulkan backend (§9) — optional, PoC-gated"]
        DEV["Device manager + capability probe"]
        ALLOC["Faust suballocator (VMA-lite)"]
        PIPE["Pipeline cache (SPIR-V)"]
        VND["Compute kernels (Slang/glslc)"]
    end
    subgraph MEDIA["Media boundary (§12) — subprocess, outside core"]
        FF["ffmpeg/ffprobe CLI"]
        IMG["stdlib image (png/jpeg/gif)<br/>tensor preprocessing kernels"]
    end
    API --> SES
    SES --> PLAN
    GGUF --> IR; ONNX --> IR; ST --> IR; TOK --> SES
    IR --> OPT --> PLAN
    PLAN --> KREG
    KREG --> SCALAR; KREG --> SIMD; KREG --> VND
    DETECT --> SIMD
    NATIVE -.->|"optional native kernels"| KREG
    MEM --> SCALAR; MEM --> SIMD; MEM --> ALLOC
    KV --> MEM
    PLAN --> DEV
    DEV --> ALLOC; DEV --> PIPE; DEV --> VND
    FF -->|"PCM / frames"| SES
    IMG --> SES
```

**Reading the diagram:** data flows down the left (import → IR → optimize → plan → kernels); control flows from the public API through sessions into the planner. The CPU column is unconditional; the Vulkan column is entered only when `internal/hw` reports a usable device *and* the placement cost model says GPU wins for that op (PRD §2: never assume GPU is faster). The FFI box (`internal/native`) is dashed: it is an optional per-kernel accelerator behind the same interface as the Go implementation, never a separate execution path. Media enters as decoded tensors, never as engine-internal state.

```mermaid
flowchart LR
    subgraph LOAD["Load path (zero-copy)"]
        A["mmap file"] --> B["validated header<br/>caps + overflow checks"]
        B --> C["TensorView slices<br/>(borrowed)"]
        C --> D["IR weight refs"]
        D -->|"plan: device-local"| E["upload once<br/>suballocator slab"]
        D -->|"plan: host"| F["kernels read<br/>directly from mmap"]
    end
    subgraph GEN["Per-token path (zero hot-path allocs)"]
        G["arena slab / tensorpool buffers"] --> H["prefill / decode kernels"]
        H --> I["KV cache"]
        H --> J["sampler → token"]
        J --> K["stream callback"]
    end
```

---

## 4. Internal module and package structure

Repository layout (PRD §10). Module path is illustrative (`illustrative` — research does not pin it).

```
faust/                          module root; package faust = public SDK (§13)
├── faust.go                    Engine, Model, Session, options (only public surface)
├── go.mod                      pins: go 1.27.x; deps per §16/§17 (x/sys/cpu, protobuf, mmap-go, purego, vulkan binding, …)
├── internal/
│   ├── hw/                     HAL: device enumeration, capability probe (CPU feats + Vulkan caps)
│   ├── cpufeat/                wraps golang.org/x/sys/cpu (+ optional klauspost/cpuid behind interface)
│   ├── tensor/                 DType, Shape, Tensor/View, layouts, bounds validation
│   ├── ir/                     Graph, Node, Op registry types, quantized tensor metadata
│   │   └── opt/                constant folding, fusion annotation, shape propagation, DCE
│   ├── plan/                   placement, partitioning, buffer/pipeline planning, cost model
│   ├── kern/                   kernel registry + implementations (build-tagged tiers, §7)
│   │   ├── kern_scalar.go      baseline for every op (oracle)
│   │   ├── kern_amd64.go       archsimd tier (GOEXPERIMENT=simd)
│   │   ├── kern_arm64.go       NEON tier
│   │   └── kern_wasm.go        wasm tier (128-bit)
│   ├── quant/                  block registry (GGML type id → layout + fused kernel), §7
│   ├── memarena/               custom arena (heap slabs + mmap arenas), §8
│   ├── tensorpool/             bounded per-session tensor buffer pool, §8
│   ├── mmapx/                  edsrzf/mmap-go wrapper: size guard, Linux madvise, Close ownership
│   ├── format/
│   │   ├── ggufx/              validation wrapper over abrander/gguf (§6)
│   │   ├── onnxfront/          ONNX import: proto parse → IR, opset gate (§6)
│   │   ├── safetensors/        custom reader + sharding (§6)
│   │   ├── hfconfig/           config.json via stdlib encoding/json (§6)
│   │   └── onnxproto/          Faust-generated onnx.proto Go bindings (vendored, provenance recorded)
│   ├── tokenizer/              HF tokenizer.json reader, SentencePiece BPE, GGUF builder (§6, §11)
│   ├── kvcache/                KV blocks, prefix sharing, paged layout (§11)
│   ├── session/                session lifecycle, streaming, cancellation (behind faust pkg)
│   ├── vkbackend/              device manager, suballocator, descriptor pool, pipeline cache (§9)
│   ├── native/                 FFI boundary: purego loader + optional CGO kernels (§10)
│   ├── media/                  ffmpeg/ffprobe subprocess lifecycle (§12)
│   ├── audio/                  STFT/mel/FFT-preprocessing on tensor engine (§12)
│   ├── vision/                 image preprocessing kernels (§12)
│   └── bench/                  llama.cpp comparison harness (§14)
├── models/                     architecture adapters: llama, qwen, mistral, gemma, … (§11)
│   ├── llama/  qwen/  mistral/  gemma/
├── cmd/
│   ├── faust/                  CLI: inspect model, run inference, list devices
│   ├── faust-convert/          offline .pt/.bin → Safetensors/GGUF converter (pickle never in-process)
│   └── faust-bench/            benchmark runner (§14)
├── testdata/                   fixture models (tiny GGUF/ONNX/Safetensors), fuzz seeds
└── docs/research/              R1–R4 evidence documents (this architecture cites them)
```

**Boundary rules (enforced by import restrictions in CI, per R4 §7.3):**

- Only `internal/native` may import purego/CGO. Only `internal/kern` leaf files may import `simd`/`archsimd`. Only `internal/vkbackend` may import the Vulkan binding. Only `internal/format/*` may import format libraries. `faust` (public) imports only `internal/session` + `internal/hw` facades — no format/kernel types leak.
- `internal/*` packages that need standalone life (PRD §10: safetensors reader, memarena, tensorpool, quant registry) are designed as near-leaf packages with no Faust-internal imports, so they can be extracted to their own modules later (§18). Extracting requires the §4G gate: unit + fuzz + race + bench + docs.
- Build tags: `faust_vulkan` (optional Vulkan backend; default build must compile and run CPU-only), `faust_native` (purego/CGO accelerators), `faust_daulet` (CGO tokenizer fallback, §6). `GOEXPERIMENT=simd` gates `simd`/`archsimd` imports inside `kern` only.

---

## 5. Unified tensor and graph IR design

One IR for all importers (PRD §5). Formats differ in *how* they populate the IR, never in execution semantics.

### 5.1 Tensor type

```go
// illustrative — internal/tensor. Design sketch, not a verified API.
type DType uint8

const (
    F32 DType = iota
    F16
    BF16
    I8; I16; I32; I64
    U8; U16; U32; U64
    Bool
    // Quantized weight dtypes carry GGML block identity (R1 §3.1 layouts).
    Q8_0; Q4_0; Q4_1; Q5_0; Q5_1; Q4_K; Q5_K; Q6_K
    // IQ* family joins via the quant registry (§18), not new DType constants.
)

type Shape []int64 // row-major dims; -1 / dynamic = symbolic (ONNX), resolved by planner

type Tensor struct {
    DType   DType
    Shape   Shape
    Stride  []int64   // nil = contiguous row-major (the fast path everywhere)
    // Storage is a borrowed view; lifetime = owning arena/model handle (§8).
    Data    []byte
    Quant   *QuantInfo // non-nil iff quantized weights: GGML type id, block params
    Device  DeviceID   // CPU | VulkanIndex; placement hint, refined by planner
    Name    string     // source tensor name (provenance/debugging; not semantics)
}
```

Rules:

- **Views, not copies.** `Data` is a slice into an mmap region or arena slab, bounded-checked at IR construction (shape×dtype size == `len(Data)`, overflow-checked u64 multiplication — R3 §8 rule applies to every importer). Quantized tensors keep compressed `[]byte`; kernels consume blocks directly (PRD §1 fused requirement, R1 §3.1 pattern: quantize activations to Q8_1-style blocks, dot per weight block applying `(d, m)` scales analytically).
- **Layouts:** contiguous row-major is the only layout kernels must handle at v1. Transposed/strided views exist in the type (ONNX imports need them) but the planner materializes a contiguous copy when a kernel lacks a strided variant — explicitly, in the buffer plan, never silently inside a kernel.
- **Dynamic shapes** (ONNX, variable batch/seq) are represented as symbolic dims (`Dim` = fixed value or named symbol); shape propagation (§2 optimizer) resolves or defers to the planner, which either binds them per-session or returns an explicit unsupported-shape error. Faust never claims full ONNX compatibility because the parser loaded (PRD §3).
- **Ownership:** every `Tensor` records its owner (model handle or arena generation). `Close`/`Reset` invalidates views; debug builds check generation counters (R4 §2.2). Public API never exposes `Tensor` — it exposes streams of tokens/results (§13).

### 5.2 Graph and operators

```go
// illustrative — internal/ir.
type Node struct {
    Op     OpID          // registry key: MatMul, Attention, RMSNorm, RoPE, …
    Inputs []TensorRef   // by index into Graph.Values
    Attrs  map[string]any // op attributes (axes, eps, rope params) — typed per-op in registry
    Output TensorRef
}

type Graph struct {
    Values []ValueInfo   // name, dtype, shape (possibly symbolic), initializer ref
    Nodes  []Node        // topological order (importers guarantee; optimizer re-validates)
    Inputs, Outputs []TensorRef
    Opset  OpsetInfo     // source opset/ir_version recorded for honesty (§6)
}
```

- **Op registry** (`internal/ir` + `internal/kern`): each op declares input/output dtype+shape rules, required attributes, and which backends implement it (CPU always; Vulkan optional). An op with no CPU kernel is an import error, not a runtime surprise. Custom ops (PRD §5) register through the same table — there is no second extension mechanism.
- **Quantized tensors in the graph:** a `MatMul` node whose weight input has `Quant != nil` dispatches to the fused quant kernel for that GGML type (registry in §7/§18). Dequantize-to-F32 is available only as an explicit planner choice (e.g. Vulkan upload path where a shader needs it, or a CPU kernel gap) — never as the default semantics.
- **Optimizer passes (backend-agnostic, pure):** constant folding (initializers only), dead-node elimination, shape propagation, and *fusion annotation* (candidate fused patterns: `RMSNorm+MatVec`, `Attention+RoPE`, `SiLU+Mul`). The planner decides per backend whether annotated fusion is profitable; fusion is never semantically required — every fused kernel must equal its unfused composition under differential test (§7).
- **Device placement annotations:** nodes carry no device. The planner (§2) assigns devices and inserts `Copy`/upload nodes for cross-device edges, with buffer-plan entries sized from propagated shapes. Same graph + different devices = same IR, different plan.

---

## 6. GGUF, ONNX and Safetensors import architecture

Faust treats the three ecosystems as three *frontends* onto one IR. Each frontend is a validation boundary first and a parser second: malformed input is untrusted (R3 §8), size-capped before allocation, overflow-checked before slicing, and fuzzed (§18).

### 6.1 GGUF — `abrander/gguf` behind `internal/format/ggufx`

**Decision (R3 §1.5):** primary = `github.com/abrander/gguf` (MIT, no tagged releases — pin by commit) behind Faust's own validation wrapper; `gpustack/gguf-parser-go` (MIT, v0.30.0 verified) is the metadata oracle/tooling reference, not the load path (it structurally excludes tensor data). Full-custom reader is the documented fallback if the maintainer stalls — the wrapper API is the swap point.

Why abrander: it returns mmap-backed zero-copy `Data` slices (the exact shape Faust kernels and `mmapx` consume), reads GGUF v1–3, carries the complete current GGML enum (0–42 incl. IQ/TQ/MXFP4/NVFP4), and is the only candidate with Linux `Madvise` built in (R3 §4.4).

`ggufx` adds what no library provides: count caps (`MaxTensors`, `MaxMetadata`, `MaxNameLen`) enforced *before* trusting header counts, per-tensor `offset+size ≤ fileLen` overflow checks, `general.alignment` sanity (power of two, ≤ 64 KiB), unknown GGML type → error, non-empty `general.architecture`, split-file completeness, and the GGML→Faust `DType`/`QuantInfo` mapping. GPustack's trait table (`BlockSize/TypeSize/Quantized` per GGML type) is the cross-check oracle in tests (R3 §1.3).

**Validated facts used (R3 §1.4):** file layout = magic `"GGUF"`, `version u32`, `tensor_count u64`, `metadata_kv_count u64`, KVs, tensor infos (name, `ndim`, dims, GGML type, offset), padding, data; `Data` slices are read-only and invalid after `Reader.Close` — Faust ties tensor lifetimes to the model handle accordingly (§5.1 rule, §15).

### 6.2 ONNX — protobuf substrate + Faust-generated bindings

**Decision (R3 §2.5):** primary = `google.golang.org/protobuf` (BSD-3-Clause; latest stable tag verified v1.36.12, v1.37.0-rc.1 latest tag — pin at adoption) + Faust-generated Go structs from canonical `onnx.proto` (`onnx/onnx`, VERSION_NUMBER 1.25.0 verified; the repo ships no Go bindings). Parsing uses `proto.UnmarshalOptions{DiscardUnknown: true}` with a framework-level size cap before unmarshal (Context7-verified `MaxSize` semantics; default 4 MiB via protodelim — Faust sets its own model-size-aware cap). `ir_version`/`opset_import` are validated explicitly; nodes bind to the highest imported opset (schema fact, R3 §2.3).

Rejected (R3 §2.5): **gonnx runtime** (opset-13 ceiling, MPL-2.0, gorgonia backend, last release Jan 2024) — Faust needs the frontend, not a competing executor; its vendored `onnx.proto3.pb.go` is only evidence generated bindings build. **yalue/onnxruntime_go** (Context7-verified MIT wrapper, tag v1.38.0) — CGO + per-platform shared library + provider coupling contradicts the independent-runtime objective; acceptable only as a test conformance oracle, never linked into shipped binaries.

Supported-operator honesty (PRD §3): the ONNX frontend publishes an explicit supported-op/opset/dtype matrix (§17); unsupported ops, opsets, dynamic-shape cases, or external-data paths that escape the model directory (no `../` traversal, R3 §8) are import errors. Graph partitioning (PRD §3) = planner splits at unsupported-op boundaries only when a CPU kernel exists for the op; otherwise the model is rejected. Constant folding/simplification run in the shared optimizer (§5.2), not in the frontend.

### 6.3 Safetensors + config — custom reader

**Decision (R3 §3.5):** primary = custom Faust reader (~200 lines stdlib Go) in `internal/format/safetensors`; `nlpodyssey/safetensors` (BSD-2-Clause, dormant since 2025-02-09, untagged) is the behavioral/validation model (its verified `maxHeaderSize = 100_000_000` cap, exact-end check, zero-copy `TensorView` pattern). `reiver/go-safetensors` rejected (unverified view API).

Format contract (verified, R3 §3.1): 8-byte LE header length `N`; `N` bytes JSON beginning with `{`; tensors `{"dtype","shape","data_offsets":[BEGIN,END]}` with offsets relative to post-header data, `END` one-past; `__metadata__` string→string only; sharded form via `model.safetensors.index.json` (`weight_map`: tensor→shard). Faust validation (fail-fast at `Open`): file ≥ 8 B; header ≤ 100 MiB cap and `8+headerLen ≤ len(data)`; header starts with `{`; `__metadata__` strings only; per-tensor `END ≥ BEGIN`, `END ≤ len(data)`, `END−BEGIN == ∏shape × dtypeSize` with u64 overflow checks; **dtype policy:** F32/F16/BF16/F64/I64/I32/I16/I8/U8/Bool accepted as data; F4/F6/F8/C64 variants → explicit "unsupported dtype" error unless a future adapter registers them (the canonical Rust enum spans these — Faust must recognize-and-reject, never assume F32-only); overlapping ranges and duplicate keys rejected (R3 §7.1). Sharding: `index.json` resolution + per-shard header parse + lazy shard access via a path-opening func — no candidate provides this; it is Faust-owned (§18).

Safetensors is a *weight container*, not a graph format (PRD §3): the reader yields validated weight views; the architecture adapter (§11) combines them with `config.json` (stdlib `encoding/json` into `map[string]json.RawMessage`, explicit presence/type checks, loud errors — R3 §6: no schema-freezing library) to build the IR graph. `generation_config.json`/`special_tokens_map.json` follow the same stdlib rule.

### 6.4 Memory mapping — `edsrzf/mmap-go` behind `mmapx`

**Decision (R3 §4.5):** `github.com/edsrzf/mmap-go` v1.2.0 (BSD-3-Clause) behind `internal/mmapx`. It is the only candidate returning the mapped region *as* `[]byte`, which is the entire point of zero-copy tensor views. `golang.org/x/exp/mmap` rejected: `io.ReaderAt`-only surface forces a copy per tensor, and its experimental/no-compatibility-promise status makes it a poor multi-year foundation.

`mmapx` wrapper obligations (R3 §7.4): `len ≤ maxInt` file-size guard (32-bit `int` overflow on huge files), Linux `madvise` helper (`golang.org/x/sys/unix.Madvise`: `MADV_RANDOM` for streaming weights, `MADV_WILLNEED`/populate at load — mirroring abrander's `Data.Madvise`), explicit `Close`/`Unmap` ownership tied to model lifetime (never rely on the library finalizer for correctness; AddCleanup safety net only, §8), and `ErrUnsupported` degradation to `os.File` reads on exotic platforms.

### 6.5 Tokenizers (feeds §11)

**Decision (R3 §5.4): layered, custom-first.**

| Surface | Primary | Fallback/oracle | Rejected |
|---|---|---|---|
| HF `tokenizer.json` | Custom pure-Go inference reader (normalizer→pre-tokenizer→BPE/WordPiece/Unigram→post-processor subset; error on unsupported model/normalizer types) | `daulet/tokenizers` (MIT binding → Rust HF tokenizers) behind build-tag-isolated CGO package; conformance oracle in tests | `sugarme/tokenizer` (training-centric; unfinished ecosystem) |
| SentencePiece `.model` (BPE) | Custom reader over protobuf (§6.2 limits), byte-fallback | `eliben/go-sentencepiece` (Apache-2.0, Gemma-scoped, tested vs Python) for Gemma-family parity | — |
| SentencePiece Unigram | **Custom implementation required** — no pure-Go candidate verified (R3 §5.4) | daulet-CGO path | — |
| GGUF-embedded (`tokenizer.ggml.*`) | **Custom builder (mandatory)** — no candidate reads these KVs | — | — |
| OpenAI BPE counting | `pkoukk/tiktoken-go` (MIT, Context7-verified) with offline `SetBpeLoader` from vendored ranks; network fetch disabled in shipped builds | `tiktoken-go/tokenizer` (vocabs embedded; README-admitted special-token gaps) | Runtime dictionary download (supply-chain + offline-hostile) |

`daulet/tokenizers` is not primary because it forces CGO + per-platform `libtokenizers.a` into binaries Faust wants static/pure-Go, and its Windows prebuild is unverified (R3 §5.3). Tokenizer inputs are attacker-controlled: same size caps as parsers; BPE merge loops bounded proportionally to input length (R3 §8).

### 6.6 Additional ecosystems (PRD §3)

- HF `config.json`, `tokenizer.json`, SentencePiece `.model`, tokenizer configs, sharded checkpoints: covered above.
- PyTorch `.pt`/`.bin`: **never loaded in-process** (anchor constraint 2). `cmd/faust-convert` converts offline (Python → Safetensors/GGUF); format sniffing rejects pickle magic bytes before any parser runs (R3 §8).
- Other weight formats: new importers plug in as new `internal/format/*` packages producing IR; the IR/backend core must not change. A format with no importer and no oracle tests does not ship.

---

## 7. CPU kernel and SIMD strategy

### 7.1 Verified SIMD facts (R1 — local go1.27.5 `go doc`, PoC-verified)

- `simd` + `simd/archsimd` exist on go1.27.5 but require `GOEXPERIMENT=simd`; files carry `//go:build goexperiment.simd`. Absent from `api/go1.27.txt` (count 0); API still moving in master `api/go1.28.txt`. Doc verbatim: experimental, "not subject to the Go 1 compatibility promise". **Presence ≠ stability** — pin Go 1.27.x, isolate all usage in `internal/kern`, re-diff `go doc` at every upgrade.
- Portable `simd`: size-agnostic types (`Float32s`…, masks), `Load/LoadPart` (zero-fill tail + count), `Broadcast`, `Store/StorePart`, arithmetic, saturating int adds, comparisons→masks, `MulAdd` = FMA, `IfElse`, `Masked`, conversions, `ToArch()` bridges. `VectorBitSize()` is runtime-dependent (PoC host: 256-bit, AVX2+FMA, no AVX512, `Emulated()=false`) — **kernels must not hard-code lane counts**.
- `archsimd`: concrete widths per arch (amd64 128/256/512-bit; arm64 NEON 128-bit; wasm 128-bit). Verified ops include `MulAdd` (+ even/odd FMA variants), `Permute/ConcatPermute/Expand/Compress`, masked ops (`Masked` + `Merge`), conversions, `StoreArrayMasked`. **No named `DotProduct` method exists** in the verified surface — dot products are built from `MulAdd` trees + horizontal reduce; the float horizontal-add method name is `unknown` per-arch and is a PoC item (R1 §7.2). Integer dot via `MulAdd`+widening is possible, not turnkey.
- Feature gates: `archsimd.X86` (18 methods verified incl. AVX2/AVX512/FMA/AVXVNNI) vs `archsimd.ARM64` (only `PMULL()` in 1.27.5 doc — **arm64 feature surface is minimal**). `archsimd/doc.go` says "currently supports AMD64" while arm64/wasm type files exist and cross-compile (linux/arm64, js/wasm PoC ✓); runtime behaviour on arm64/wasm = `unknown`. Treat amd64 as the only fully documented target.
- Doc-declared BUGs (reflection, SIMD var initializers, trace names) — treat as pre-release; keep `archsimd` values out of heap aggregates and across calls (R1).

### 7.2 Kernel tiers and dispatch

Every op implements three tiers; dispatch is by `cpufeat.Detect()` at init (never per-call branching on the hot path):

| Tier | Implementation | When used | Obligation |
|---|---|---|---|
| 0 — Scalar | Plain Go loops, bounds-checked | Always (fallback + oracle) | Reference semantics; every other tier differential-tested against it |
| 1 — Portable `simd` | Size-agnostic vector code | `GOEXPERIMENT=simd` + feature present | Width-parameterized by `VectorBitSize()`; masked tails via `LoadPart` |
| 2 — `archsimd` | Concrete-width intrinsics per GOARCH | Measured win over tier 1 (benchmark §14) | Isolated in `kern_amd64.go`/`kern_arm64.go`; no cross-package leakage |
| 3 — Go asm | Hand-written `TEXT` stubs | **Only** where tiers 1–2 lack the instruction *and* a benchmark proves the gap matters (e.g. VPDPBUSD-class VNNI: availability `unknown` in 1.27.5 — PoC greps `ops_amd64.go`, R1 §7.5) | Per-GOARCH; own CPUID/OSXSAVE dispatch; highest maintenance (§20 risk R-4) |

Feature detection: **`golang.org/x/sys/cpu` primary** (stable, no experiment; latest tag v0.51.0 verified via gh; OS-checked XMM/YMM for AVX — correct dispatch semantics; R1 §2, R4 §3 field detail incl. `HasAVX512*`/`HasAMX*`/`HasSVE2`/`HasI8MM`). `klauspost/cpuid/v2` (MIT, v2.4.2 verified) is the alternative **only** if AMX/AVX10/X64-level detail proves necessary, behind the same `cpufeat` interface. `internal/cpu` is never imported directly (stdlib-internal; sanctioned access is via `archsimd.X86/ARM64` or the x/sys mirror). Topology (core count) comes from `runtime.NumCPU` + OS APIs — x/sys/cpu reports feature bits only (R4 §3).

### 7.3 Quantized kernels (custom, fused — PRD §1, R1 §3)

Verified block layouts (llama.cpp `ggml-common.h` `static_assert`s; vendoring tables requires pinning a tag — research-time master fetched; llama.cpp v1.1.1 2026-12-04 gh-verified):

| Type | Vals/block | B/block | Layout (header order) | Notes |
|---|---|---|---|---|
| Q8_0 | 32 | 34 | `d:f16` + `qs[32]:i8` | activation & weight pattern |
| Q4_0 | 32 | 18 | `d:f16` + `qs[16]` nibbles low-first | |
| Q4_1 | 32 | 20 | `d,m:f16×2` + `qs[16]` | `x=d*q+m` |
| Q5_0 / Q5_1 | 32 | 22 / 24 | `d` (+`m`) + `qh[4]` 5th-bits + `qs[16]` | |
| Q8_1 | 32 | 36 | `d,s:f16×2` + `qs[32]` | activation side (`s=d·Σq`) |
| Q4_K | 256 super | 144 | `d,dmin:f16×2` + `scales[12]` (6-bit×8 sub) + `qs[128]` | per-sub-block `(d·sc, dmin·m)` |
| Q5_K | 256 | 176 | `d,dmin` + scales + `qh[32]` + `qs[128]` | |
| Q6_K | 256 | 210 | `ql[128]`+`qh[64]`+signed `scales[16]`+`d:f16` | |
| Q8_K | 256 | 292 | `d:f32`+`qs[256]`+`bsums[16]:i16` | intermediate only, not stored |
| IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M, IQ4_NL/XS | 256 (IQ4_NL: 32) | header-defined (e.g. IQ2_XXS 66 B; IQ4_NL 18 B) | codebooks + packed scales | Verify per-type in registry; tables vendored from pinned tag under MIT (llama.cpp SPDX verified) |

Compute pattern (PRD §1 + R1 verified): quantize activations per 32-block to Q8_1-style (`s = d·Σq`), then integer/float dot per weight block on compressed bytes, applying `(d, m)` scales analytically — **never materialize F32 weights on the hot path**. Exact llama.cpp vec-dot instruction thresholds (AVX512-VNNI vs F32 fallback) = `unknown` — read `ggml-cpu/arch/x86/quants.c` in PoC, do not guess (R1 §3.1).

Registry shape (illustrative, `internal/quant`): keyed by GGML type id → `{Block layout, fused Kernel, Dequant}`; `Dequant` exists for non-hot paths (export, debug, Vulkan upload) and is *not* called by `MatVec`. IQ types join by registering codebook tables + kernels; unregistered type → explicit error at import, never silent fallback to F32.

Prioritized SIMD ops (PRD §1): MatMul, MatVec, quantized dot, attention, RMSNorm/LayerNorm, Softmax, RoPE, SiLU/GELU, quant/dequant, convolution. F16/BF16 note (R1 §7.4): no verified vector types in the `simd` surface — PoC decides convert-via-`Uint16s` bit tricks vs scalar; BF16 CPU support is `unknown` until then.

### 7.4 Ownership rules for kernels

Kernels take raw `[]byte` views over mmap'd weights (no copy), validate `len` multiples at the registry boundary, never retain `archsimd` values across calls, and write only into caller-provided arena/pool buffers (§8). Hot kernels allocate nothing (verified by `testing.AllocsPerRun` assertions, R4 §8.3).

---

## 8. Memory allocation and GC management strategy

**Facts (R4 §2, local go1.27.5 verified):** no per-goroutine/per-phase GC control exists. `SetGCPercent` is process-global (`-1` disables *unless* the memory limit is hit). `SetMemoryLimit` is a soft limit **always respected even with GC disabled**; limit = `Sys − HeapReleased`; `GOMEMLIMIT` accepts `B/KiB/MiB/GiB/TiB`; below-live-heap limits cause near-continuous GC but the process still progresses (degraded, not deadlocked). Excluded from the limit: binary, kernel memory, C allocations, and `syscall.Mmap` memory. `runtime.AddCleanup` (Go 1.24+) supersedes finalizers for native-handle release (concurrent, unordered, panics if `arg == ptr`). `sync.Pool` items may vanish at any GC without notice. Go `arena` experiment: requires `GOEXPERIMENT=arenas` (unset by default on 1.27.5); own docs warn use-after-free is possible → **rejected**; Faust builds its own arena (R4 §2.1).

**Strategy (R4 §8, normative):**

1. **GC stays on.** No `SetGCPercent(-1)` in production paths (unbounded-growth risk in long-lived servers). Optionally raise target moderately (e.g. `GOGC=200` via env or `SetGCPercent(200)`) *only* combined with a memory limit — the limit is always respected, making the system safe under pressure by construction.
2. **Always set a soft limit** sized to the deployment budget at startup (`debug.SetMemoryLimit(budget)`, overridable by `GOMEMLIMIT`). Weights live in mmap — *outside* the limit — so the limit covers runtime heap (activations, KV metadata, tokenizer, buffers). Faust sheds load (rejects new sessions) before the limit forces continuous GC.
3. **Hot path allocates nothing.** Kernels write into arena slabs / tensor-pool buffers; per-token allocations are small metadata only. Verified by `AllocsPerRun` kernel tests + `MemStats` checks in the bench harness. The way to "disable GC interference" is to not allocate, not to disable GC (PRD §1 honored literally).
4. **Bounded retention everywhere:** tensor-pool hard cap (excess `Put` drops the buffer for GC — worst-case retained memory is configuration-bounded, the property `sync.Pool` does *not* give); arena per-session cap (growth beyond cap → error, never silent unbounded growth); total mmap per model capped and unmapped on `Close` (mmap is outside `GOMEMLIMIT`, so Faust bounds it itself); `sync.Pool` **only** for scratch `[]byte` (eviction-safe there), never for owning tensors.
5. **Explicit lifetimes:** arena views valid only until `Reset`/`Free` (bulk-invalidate; generation counters catch use-after-reset in debug builds); never store Go pointers into arena memory unless the pointee outlives the arena (weights are raw bytes — fine; metadata lives outside); native handles released by explicit `Close()`, with `runtime.AddCleanup` as a mmap/Vulkan safety net only — never finalizers, never prompt-reclamation dependence.
6. **Alignment:** 64 B cache-line default; SIMD may request 32/64 B; padding counted in arena stats.
7. **Observability:** `runtime.MemStats` + GC runs + alloc rate in the bench harness (§14) and a debug endpoint; alert as heap approaches the soft limit.

**Components (illustrative sketches, R4 §7.1–7.2):** `internal/memarena` — `Arena{Alloc, Bytes, Reset, Free, Stats}`, heap slabs (pow2 growth to per-session cap) + `NewMapped` read-only weight arenas; `internal/tensorpool` — `Pool{Get(shape,dt) []float32 (zeroed), Put (drops when full), Drain}`, one per session, preallocated channels, no alloc on Get/Put fast path after warm-up, double-`Put` caught by debug generation tags. Memory planning (PRD §1): the planner (§5.2) precomputes peak arena/pool needs from propagated shapes; import-time weight residency is planned once, not per-token.

---

## 9. Vulkan backend architecture

**Status: conditional.** Vulkan is Faust's primary GPU backend by intent (PRD §2) but ships only behind the R2 PoC gate P1–P10 (§19 Phase 0/5). The CPU backend is complete without it. Nothing below assumes a binding capability that R2 did not verify; subgroup/timeline support is `unknown` for both candidates until P4/P5 probe it.

### 9.1 Binding decision (R2 §1, §8)

| Candidate | License | Latest | Maintenance | CGO | Vulkan | Verdict |
|---|---|---|---|---|---|---|
| `christerso/vulkan-go` | MIT (gh) | **No tags/releases** | Active code, unversioned (pushed 2026-06-18) | **None** (purego `dlopen`) | 1.0–1.3 constants, default 1.3 | **Primary-conditional** — only no-CGO, Context7-documented binding with verified `CreateBuffer`/descriptor/push-constant APIs; conditions §9.2 |
| `bbredesen/go-vk` | MIT (gh) | `v1.4.366-0.4.0` | Active (pushed 2026-10-25) | **Required** (C trampolines) | 1.0–1.4 (README table) | **Fallback primary** — best version coverage + MoltenVK-tested; becomes primary if christerso PoC fails compute/cross-platform |
| `vulkan-go/vulkan` | MIT (gh) | `unknown` (stale) | Low/abandoned (pushed 2023-08-05) | CGO-era | 1.1.88 (2018) | **Rejected** — predates timeline semaphores/modern subgroup Faust needs |
| `dominikh/go-vk` | `unknown` | `unknown` | Low | `unknown` | surface-only | **Rejected** — self-declared "not in a usable state" |
| `ebitengine/purego` | Apache-2.0 | v0.11.3 | Active (pushed 2026-12-08) | None (except Android) | n/a (loader primitive) | **Adopted regardless** as dynamic-loading primitive |
| `CmdBlock/vk`, `inetprocess/vktty` | — | — | — | — | — | **Rejected** — 404/nonexistent (verified) |

### 9.2 Critical caveats (verified, R2 §1.1/§6)

- **christerso loader is Linux-only as generated:** `vulkan/loader.go` tries only `libvulkan.so.1`/`libvulkan.so` via purego `Dlopen`. No `vulkan-1.dll`, no MoltenVK dylib path. Faust must patch/fork the loader (or own it, §9.5) for Windows/macOS even if the binding is adopted. Whether upstream intends cross-platform: `unknown`.
- **Compute pipeline creation is unverified for both candidates** (code-search hits only; christerso `CreateShaderModule([]byte)` is Context7-verified). P2 must dispatch a real compute kernel and read back correct results before any GPU kernel work.
- **Subgroups & timeline semaphores: `unknown` both.** P4/P5 probe `VkPhysicalDeviceSubgroupProperties`/`shaderSubgroup*` features and `VK_SEMAPHORE_TYPE_TIMELINE` directly. Soul of the scheduler design (§9.4) must not depend on either until probed.
- **macOS/MoltenVK:** bbredesen claims functional MoltenVK testing; christerso has no macOS path today. MoltenVK matrix (subgroups, timelines, float16, 128 B push-constant limits, `VK_KHR_portability_subset` enumeration) is `unknown` — P8 records unsupported features explicitly. Faust's path must be compute-only (no window/surface required).
- **Windows:** purego `Dlopen` unavailable → `golang.org/x/sys/windows.LoadLibrary`+`GetProcAddress` (Context7-verified guidance) or bbredesen's CGO trampoline path.

### 9.3 Subsystem design (Faust-owned regardless of binding, R2 §4)

| Component | Responsibility | Key rules |
|---|---|---|
| Device manager (`vkbackend`) | Instance/physical-device enumeration, feature+property probe (subgroup sizes, timeline semaphores, float16/int8 dot, limits incl. max push-constant size), logical device + queues | Probe at init; unsupported feature = recorded limitation, never assumed. Compute-only capable on all OSes |
| Memory suballocator (VMA-lite) | Per-heap slab pooling (buddy/TLSF over large buffers, e.g. 64 MiB slabs illustrative), alignment from `VkMemoryRequirements`, per-heap budget stats | Upstream VMA (C++, v3.5.0 MIT verified) is reference-only — not callable from pure-Go Faust; `vkngwrapper/arsenal` (MIT, 4★) too immature to adopt without audit (R2 §3). christerso `CreateBuffer` is 1:1 alloc+bind (no suballocation) → Faust suballocator is **required**. Host-visible staging ring separate from device-local weights; explicit `Free`, no finalizers |
| Descriptor pool | `VkDescriptorPool` lifecycle: acquire/release with generation gating on fence/timeline completion | Never recycle an in-flight set; reset-based recycling |
| Pipeline cache | SPIR-V + spec-const + device/driver key (SHA-256, R2 §2) → `VkPipelineCache` blob persisted under `~/.cache/faust/` (path illustrative) | No Go library verified to do this — custom (§18). Cold-start hit rate measured in P7 |
| Command/queue scheduler | Batch command-buffer recording per dispatch group, queue submission, barrier insertion, async execution | See §9.4 |

Per-op GPU kernels (PRD §2): MatMul, quantized MatMul, MatVec, attention, softmax, RMSNorm, RoPE, quant/dequant, convolution, elementwise, fused transformer ops. Priorities: operator fusion (planner annotations §5.2), minimized CPU↔GPU transfers (weights uploaded once into device-local slabs; activations stay resident across a fused region), efficient residency, async execution, batched submission, descriptor reuse, pipeline caching, subgroup ops *where probed-supported*, hardware specialization via specialization constants in the cache key.

### 9.4 Hybrid CPU/GPU scheduling (PRD §2)

The planner (§5.2) places each op using a cost model over: tensor size, device-memory availability, transfer overhead, estimated kernel cost (per-backend measured constants from §14 microbenchmarks — `unknown` until measured), tensor residency, probed hardware capabilities, synchronization overhead. **GPU is never assumed faster** — small/dequant-heavy ops default to CPU; placement decisions are recorded in the plan for debugging. Synchronization uses binary semaphores/fences unless P5 verifies timeline semaphores, in which case the scheduler may adopt them behind the same internal interface. Future backends (CUDA/Metal) implement the same backend interface (PRD §2) — the IR/planner core does not change.

### 9.5 Shader toolchain & fallback binding (R2 §2, §5)

- **Authoring:** Slang `slangc -target spirv` preferred (generics/modules/AD; Apache-2.0 WITH LLVM-exception verified; latest release `v2026.23.1` 2026-12-03 gh-verified; also compiles GLSL input). CI compiles GLSL sources with `glslc` (Vulkan SDK / `google/shaderc`; standalone `KhronosGroup/glslc` = 404 verified) and cross-checks with `glslangValidator` (`KhronosGroup/glslang`, SDK-tracking tags). Naga/wgpu rejected (Rust toolchain burden for Go).
- **Fallback (if PoC fails):** Faust-owned minimal binding over `libvulkan` via purego — generate structs/enums from `vk.xml` with a small `vkgen`-style tool (bbredesen's `vk-gen` MIT candidate reuse — license audit pending), binding only the ~40 commands Faust needs (loader, instance/device, memory, buffers, descriptors, compute, sync, push constants — R2 §5 table). Per-OS loader: Linux `libvulkan.so.1` (purego `Dlopen`), Windows `vulkan-1.dll` (`x/sys/windows`; purego `Dlopen` unavailable), macOS `libMoltenVK.dylib` (purego `Dlopen` on darwin). Effort = `unknown` until PoC measures generated-code size + ABI-layout risk (validation-layer ABI check mitigates; christerso's runtime-ABI-validation claim is author-stated, unverified by research).

### 9.6 PoC gate summary (full checklist §19 Phase 0)

P1 loader all-OS device list · P2 real compute dispatch+readback (glslc *and* slangc) · P3 push constants (128 B) · P4 subgroups · P5 timeline semaphores · P6 buffer write/readback + suballocator stress · P7 pipeline-cache persistence · P8 MoltenVK rerun · P9 licensing audit (pin exact versions/SPDX incl. transitive) · P10 maintenance decision (unversioned christerso → vendor/fork with Faust release process, or switch primary to bbredesen).

---

## 10. FFI and native integration strategy

**Decision (R4 §1): purego primary for optional native accelerators; CGO only behind `internal/native` and only if a Phase-0 benchmark proves a kernel needs it; Go asm rejected as default (SIMD first, PRD §1); direct `syscall`/`x/sys` only for single-OS system calls (e.g. the Windows Vulkan loader path).** All relative-performance claims are `needs-benchmark` (R4 B1–B3): CGO vs purego transition cost, purego callback round-trips, and whether *any* FFI kernel beats Go SIMD for matvec/dot are unaudited until measured on Faust hardware. FFI does not automatically eliminate CGO overhead (PRD §1) — purego marshals args via assembly stubs; "CGO-free" ≠ "zero overhead".

Verified facts (R4 §1.1): CGO needs a C toolchain at build time (no `CGO_ENABLED=0`, painful cross-compile; `runtime.Pinner`/pointer rules). purego (Apache-2.0, v0.11.3 verified): `Dlopen`/`Dlsym`/`RegisterLibFunc`/`RegisterFunc` are CGO-free; **callback registry cap = 2000, every call allocates a new slot** (create once at init, never in loops); struct args restricted (no struct alignment help — hand-layout with `structs.HostLayout`; **no struct args in Windows callbacks**); variadic is fake (slice expansion, not C variadic); non-NUL strings copied per call; callbacks on some platforms route through `syscall.NewCallback`. `unxed/pureffi` rejected: Context7 resolve-only, 21 snippets vs purego's 303 — API detail `unknown`.

**Boundary rules (normative, R4 §7.3):**

1. `internal/native` is the *only* package importing purego/CGO (CI import restriction). Everything else sees pure-Go interfaces; every native kernel has a pure-Go reference implementation used in differential tests and as fallback when the shared library is absent.
2. Callbacks created once at init and stored; never in loops (2000-slot cap). Structs crossing the boundary are hand-laid-out with `unsafe.Sizeof` compile-time asserts.
3. No Go pointers stored into C-owned memory beyond call duration; C never retains Go pointers after return.
4. Library search = explicit path or env-configured dir only — never CWD/PATH (supply-chain hygiene, R3 §8).
5. Vulkan loader calls (§9.5) use purego on Unix and `x/sys/windows` on Windows — same `internal/native` boundary, no second FFI mechanism.
6. Any kernel that exists in native form must pass the §14 gate: if the benchmark does not prove a win over the Go SIMD tier, the native kernel is deleted, not kept "just in case".

---

## 11. LLM inference architecture

LLM inference is the first fully functional use case (PRD §6), built entirely on the shared IR/runtime — no LLM-only execution engine.

### 11.1 Model adapters

Each architecture family (Llama, Qwen, Mistral, Gemma, other decoder-only transformers per PRD §6) is an adapter in `models/<family>/` that turns validated weights + config into the IR graph: embedding, per-layer RMSNorm → attention (MHA/GQA) → residual, RoPE position application, SwiGLU-class MLP, final norm + LM head. Adapters declare quantized-weight expectations (which GGML types their tensors carry) and KV requirements (layers, heads, head-dim, rope params). A new family = new adapter package + oracle tests against a reference implementation; core runtime unchanged (PRD §5 non-coupling rule).

### 11.2 Execution phases

- **Tokenization:** tokenizer (§6.5) encodes prompt → ids; special-token handling follows the model's pipeline (the `tiktoken-go/tokenizer` special-token gap is why it is not primary, R3 §5.4).
- **Prefill:** prompt tokens processed as a batched/parallel pass (MatMul-shaped kernels; Vulkan placement most valuable here, §9.4 cost model decides).
- **Decode:** autoregressive loop — per token: embedding lookup → layers (MatVec-shaped fused quant kernels on CPU; resident-weight matvecs on GPU) → sampler → stream token to caller (§13). Streaming is first-class: tokens leave via callback/channel as generated, never buffered to completion.
- **Sampling:** temperature/top-k/top-p/penalties per session config; sampling is CPU-side metadata work on the logits vector (small; hot-path allocation = one small buffer from the pool).

### 11.3 Attention and KV cache

Attention implements MHA and GQA with RoPE (PRD §6); flash-style online softmax where kernel shapes allow (kernel-internal choice, differential-tested). The KV cache manager (`internal/kvcache`) owns per-session KV storage in arena slabs: block-allocated (paged layout from the start — block size is an internal detail, illustrative default 16 tokens/block), prefix sharing, and quantized-KV as a staged feature (§19 Phase 8). Cache lifetime is session-scoped and generation-tagged (§8); cache blocks are never exposed outside the session. Multiple concurrent sessions share read-only weights (mmap views) but never mutable KV/arena state (PRD §6, §8 concurrency).

### 11.4 Advanced features (staged, PRD §6, §19 Phase 8)

Continuous batching, paged KV serving, speculative decoding, prefix caching, quantized KV cache, graph-execution caching, hybrid CPU/GPU execution (v1 form in §9.4). Each lands only with a benchmark case in §14 proving its target workload; none is in the Phase 1–3 critical path. Speculative decoding additionally requires a draft/verifier adapter pair — designed-for (sampler + KV are adapter-neutral) but explicitly deferred.

### 11.5 Prompt/robustness notes

Context-length, vocab, and rope limits come from model config (validated at load, §6.3 pattern) — never from caller-supplied overrides that exceed them. Malformed prompts (empty, oversized) error before allocation. Session cancellation (`context.Context`, §13) aborts between kernel launches; in-flight GPU work drains via fences (§9.3).

---

## 12. Audio, image and video support architecture

Faust is a general-purpose inference engine (PRD §7): audio/image/video models run on the same tensor engine, IR, planner, and backends. **Media decoding is a separate subsystem** (PRD §7, R4 §5): `internal/media` owns subprocess lifecycle and hands the engine decoded PCM/frames; FFmpeg libraries are never linked into the engine (GPL stays at the process boundary).

### 12.1 Audio (R4 §4)

Pipeline: decode (FFmpeg CLI subprocess → PCM) → resample → STFT → mel spectrogram → audio encoder (tensor engine) → downstream (ASR/LLM). Decisions:

| Need | Primary | Rejected / notes |
|---|---|---|
| FFT | **Gonum `dsp/fourier`** (BSD-3-Clause, v0.17.0 verified; mixed-radix 2/3/4 file layout GitHub-verified) | No stdlib FFT exists (verified empty). Context7 FFT docs thin → Phase-0 API verification (benchmark B6); Faust FFT fallback if awkward. Perf = `needs-benchmark` |
| Streaming resample | **FFmpeg CLI `aresample`** (sinc-based, streaming, subprocess outside core) | Gomplerate rejected: cubic-spline only, **no anti-aliasing**, stateless (≥16 samples, drops tail — source-verified) |
| Offline fixed-rate resample | Faust windowed-sinc (custom, §18) only if pure-Go offline path is required | — |
| Rust resamplers | — | Not Go; excluded |

Whisper-class needs (400-sample hop, 80/128 mel bins, power-of-two FFT 512/1024 + Hann window, plain-`math` mel filterbank + log) are all tensor-engine operations; streaming STFT overlap state is Faust code in `internal/audio`. FFT is the only new numeric dependency surface, imported narrowly (`gonum.org/v1/gonum/dsp/fourier` + window) — see §17 pinning note.

### 12.2 Image / vision (R4 §5)

| Need | Primary | Notes |
|---|---|---|
| PNG/JPEG/GIF decode | Stdlib `image/png|jpeg|gif` (verified present) | WebP **not** in stdlib (verified) → route via FFmpeg CLI; pure-Go WebP = `unknown`, no dependency without dedicated check |
| Resize/crop/normalize | Faust tensor preprocessing kernels (on `image/draw` scaling only as bootstrap) | Interpolation quality/speed = `needs-benchmark` (B9) |
| Optional fluent decode wrapper | `u2takey/ffmpeg-go` (Apache-2.0, Context7 High; `ProbeWithTimeout*` context-timeouts verified) | Alternative only if pipeline complexity grows; Phase 0 verifies raw-frame pipe-out before adopting vs thin exec wrapper. Release = `unknown` |

Vision transformers, VAEs, diffusion components, convolutions: shared tensor kernels (§7 CPU, §9 GPU), no vision-specific engine.

### 12.3 Video (R4 §5, PRD §7)

Decode via FFmpeg/ffprobe CLI subprocess behind `internal/media` (binary discovery, version-drift tolerance, stderr parsing, context-timeout kill). Frames stream to the engine as tensors; temporal attention / 3D-conv / video-transformer shapes are planner problems (§5.2) with large-activation warnings surfaced as budget errors (§8), not OOMs. Container parsing is never reimplemented in Go.

---

## 13. Public Go API design

Package `faust` (root). Idiomatic, safe, minimal: implementation types private; all errors wrapped with context; `context.Context` everywhere blocking; `Close` idempotent; safe for concurrent sessions on separate `Session` values, *not* safe for concurrent use of one `Session` (documented contract).

```go
// illustrative — API sketch. Field/method names are proposals, not verified APIs.
package faust

type Engine struct{ /* owns device probe, budgets, caches */ }
func Open(opts ...Option) (*Engine, error)          // probes CPU features + Vulkan (optional)
func (e *Engine) Devices() []DeviceInfo             // CPU always; Vulkan iff usable (§9 gate)
func (e *Engine) LoadModel(ctx context.Context, path string, opts ...LoadOption) (*Model, error)
func (m *Model) Close() error                        // unmaps weights; invalidates sessions
func (m *Model) NewSession(opts ...SessionOption) (*Session, error)

type Session struct{ /* arena, pool, KV, tokenizer — all private */ }
func (s *Session) Generate(ctx context.Context, prompt string, fn func(tok Token) error) error // streaming
func (s *Session) GenerateText(ctx context.Context, prompt string, maxNew int) (string, error) // convenience
func (s *Session) Run(ctx context.Context, in Input) (Output, error)  // multimodal (§12) — staged
func (s *Session) Close() error
```

Options (functional-options pattern): `WithBackend(BackendCPU|BackendAuto|BackendVulkan)`, `WithMemoryBudget(bytes)` (maps to `SetMemoryLimit`, §8), `WithContextLength(n)`, `WithSampling(...)`, `WithThreads(n)`. Defaults: CPU+auto-placement, budget from deployment default, model-declared context.

Guarantees: `LoadModel` validates fully before returning (format sniff → parsers → IR → plan feasibility); unsupported op/dtype/format = error at load, never mid-generation. `Generate` streams tokens via callback (caller may cancel via `ctx`); errors from the callback stop generation cleanly. No method returns `[]byte` views into mmap/arena storage — results are copied small values (tokens/text/embeddings) or caller-owned buffers via documented `Run` output shapes. GPU absence never errors (CPU fallback); Vulkan requested-but-unusable *does* error when explicitly forced (`BackendVulkan`), silently falls back under `BackendAuto` — both behaviors documented in `Devices()` output.

---

## 14. Benchmarking methodology and performance goals

**Methodology (PRD §9, R4 §6–7):** llama.cpp is the comparison target for GGUF LLM workloads, invoked as an external binary by the custom Faust harness (`internal/bench` + `cmd/faust-bench` — no stdlib tool exists). Identical weights, quantization, context, batch, hardware, sampling, and offloading configuration. Every run records the machine profile (CPU model, RAM, GPU/driver, OS, Go + llama.cpp versions, git SHAs); ≥3 repetitions, median reported, warm-up excluded, raw JSON archived.

**Metrics (PRD §9):** model load time · TTFT · prompt-processing tok/s · generation tok/s · inter-token latency (p50) · peak RSS · peak VRAM · CPU/GPU utilization · allocation rate · GC activity · concurrent-session scaling. Kernel microbenchmarks (`testing.B`, `b.N`, `-benchmem`) live next to kernels; end-to-end comparisons live in the harness. Result schema (illustrative, R4 §7.4): `LoadMs, TTFTMs, PromptTokPerS, GenTokPerS, InterTokenMsP50, PeakRSSMB, PeakVRAMMB, CpuPct, GpuPct, GcRuns, AllocMBPerTok`.

**Phase-0 benchmark list (all `needs-benchmark` — no numbers claimed anywhere in this document):**

| # | Benchmark | Decides |
|---|---|---|
| B1 | CGO empty-func/pointer-arg overhead vs purego same signature | FFI mechanism (§10) |
| B2 | purego callback round-trip; callback-in-loop → 2000-cap behavior | callback designs |
| B3 | Q8_0 dot: Go SIMD vs purego→C vs CGO→C, same data | whether native kernels exist at all |
| B4 | Arena slab alloc+Reset vs `make`+GC, 1–64 MiB | arena viability/growth (§8) |
| B5 | Tensor-pool Get/Put vs `sync.Pool` vs fresh alloc (allocs/op, ns/op) | pooling design |
| B6 | Gonum `dsp/fourier` 512/1024/4096 vs Faust FFT vs naive DFT | FFT choice (§12.1) |
| B7 | Gomplerate vs FFmpeg-CLI resample 48k→16k (SNR vs reference, latency) | resampler (expect rejection confirmed) |
| B8 | `SetGCPercent`/`SetMemoryLimit` sweep under synthetic generation load | GC config (§8) |
| B9 | Stdlib JPEG/PNG decode + draw-scale vs tensor preprocessing kernel | image path (§12.2) |
| B10 | mmap weight reads (first-token page-fault cost) vs `os.ReadFile` | loader strategy |
| B11 | End-to-end Faust-vs-llama.cpp, one small GGUF | harness bring-up |

**Performance goals (targets, not measurements):** (T1) scalar CPU path correctness-complete before any SIMD claim; (T2) fused quant MatVec beats dequantize-then-Gonum on memory traffic by construction (no F32 weight materialization — verified by allocation counters, not asserted speed); (T3) on the B11 harness workload, Faust targets parity with llama.cpp under identical conditions, with wins expected only where Faust-specific advantages apply (zero-copy mmap streaming, fused kernels, placement) — universal superiority is explicitly *not* claimed (PRD §9); (T4) zero hot-path allocations per token after warm-up (asserted in tests, §8); (T5) Vulkan placement wins only where the cost model + measured kernel constants say so (§9.4). Any public performance claim requires a committed harness run + archived JSON.

---

## 15. Security and memory-safety considerations

PRD §8 + R3 §8 + R4 §2. Performance never buys uncontrolled memory access.

**Threat model (in scope):** malformed/adversarial model files (GGUF, ONNX, Safetensors, tokenizer JSON/protobuf), malformed media, hostile configs, supply-chain drift. Out of scope: trusted local code execution by the application itself (Faust never executes model-supplied code — graphs are data, executed by Faust kernels only).

| Rule | Enforcement |
|---|---|
| **No pickle, ever** | Anchor constraint 2. Format sniffing rejects pickle magic before parsers run; `.pt`/`.bin` conversion is offline-only (`cmd/faust-convert`). Safetensors/GGUF/ONNX paths execute no model-supplied code |
| **Cap before allocate** | Every parser: size/count caps before allocation (Safetensors 100 MiB header cap; GGUF count caps; ONNX `MaxSize`-style bound + `RecursionLimit`; tokenizer input caps; BPE merge loops bounded ∝ input length). A panicking parser is still a DoS — validation precedes every slice |
| **Overflow-checked arithmetic** | Every `offset+size`, `∏dims × elemSize`, `8+headerLen` in u64 with overflow checks before slicing/indexing (all importers, §6) |
| **Range validation** | Ends ≤ buffer/file length; overlapping tensor ranges rejected (Safetensors); duplicate names/keys rejected; alignment sanity (GGUF); initializer + total-size budgets (ONNX); external-data paths confined to the model directory |
| **Explicit ownership** | Tensor views borrowed from mmap/arena with generation-tagged lifetimes (§5.1, §8); raw mapped slices never escape `Close`; writable `MAP_SHARED` mappings never used for weights (read-only only) |
| **`unsafe` quarantine** | Confined to `internal/kern` leaves, `internal/memarena`/`mmapx` boundaries, `internal/native`, `internal/vkbackend`. Public API is safe by construction. Minimize, don't normalize |
| **GPU lifetime** | Descriptor/buffer recycling gated on fence/timeline completion; explicit `Free`/`Close`, `AddCleanup` safety net only (never finalizers) |
| **Bounded growth** | Arena caps, pool hard caps, mmap-per-model caps, session admission control before memory-limit pressure (§8). Allocation failure = typed error, never panic/OOM-kill path |
| **Supply chain** | Pin every dep by version/commit (§16); no runtime network fetches (offline BPE loader mandatory, R3 §8); CGO quarantined behind build tags; `-race` CI builds (CGO toolchain) run even though release builds are CGO-free (R4 §6.1) |
| **Fuzzing** | Every parser + arena bounds + KV construction: `go test -fuzz` harnesses with seed corpora of valid-then-corrupted fixtures; assert error-or-clean-parse, never panic/OOB (R3 §7, §18) |

Testing matrix (PRD §8): buffer boundaries, allocator correctness, concurrent execution, lifetime violations (debug generation checks), leak detection (arena/pool stats assertions + `/memory` observation), malformed files, invalid shapes, GPU synchronization errors (P6 stress, §19).

---

## 16. Dependency discovery and comparison report

Consolidated from R1–R4 §4D tables. **Every license, version, and date below is as verified in R1–R4; `unknown` is preserved, never filled in.** "Pin" = at adoption time, re-verify against upstream (research-time values age).

### 16.1 Selected stack (primary per subsystem)

| Subsystem | Selected | License | Version (verified) | Notes |
|---|---|---|---|---|
| SIMD intrinsics | Go stdlib `simd`+`simd/archsimd` behind `GOEXPERIMENT=simd` | BSD-3-Clause (Go) | go1.27.5 local; API in master `api/go1.28.txt` | Experimental, no compat promise; scalar fallback mandatory (§7) |
| CPU detection | `golang.org/x/sys/cpu` | BSD-3-Clause | latest tag v0.51.0 (gh; no GitHub releases) | Primary dispatch source; `klauspost/cpuid/v2` v2.4.2 (MIT) alternative behind interface |
| Quant kernels | **Custom Faust fused kernels + registry** | Faust (BSD-style recommended) | — | No Go library exists (verified negative, R1 §3.1) |
| Matrix oracle (tests only) | Gonum `gonum.org/v1/gonum/mat`, `blas/gonum` | BSD-3-Clause | v0.17.0 (2026-01-10, gh) | Correctness reference, not runtime dep |
| Vulkan binding | `christerso/vulkan-go` **primary-conditional** (PoC P1–P10) | MIT | **No tags/releases** — pin by commit | Linux-only loader today; fork/vendor if unversioned at adoption (P10) |
| Vulkan fallback | `bbredesen/go-vk` | MIT | `v1.4.366-0.4.0` | CGO + beta; becomes primary if christerso PoC fails |
| Vulkan loader primitive | `ebitengine/purego` | Apache-2.0 | v0.11.3 | Also the §10 FFI default |
| Shader compile | Slang `slangc` (kernel authoring) + `glslc`/`glslangValidator` (CI) | Apache-2.0+LLVM-exc. / SDK | Slang `v2026.23.1`; others `unknown` (pin in CI) | Build-time only; ship SPIR-V |
| Vulkan memory | **Custom Faust suballocator (VMA-lite)** | Faust | — | Upstream VMA C++ reference-only; arsenal (4★) not adopted |
| GGUF parse | `abrander/gguf` behind `ggufx` validation wrapper | MIT | No tags — pin by commit | Oracle: `gpustack/gguf-parser-go` v0.30.0 (MIT) |
| ONNX parse | `google.golang.org/protobuf` + Faust-generated `onnx.proto` bindings | BSD-3-Clause | stable v1.36.12; latest tag v1.37.0-rc.1 | `onnx/onnx` schema VERSION_NUMBER 1.25.0 (Apache-2.0) |
| Safetensors | **Custom Faust reader** | Faust | — | Model: `nlpodyssey/safetensors` (BSD-2, dormant) |
| mmap | `edsrzf/mmap-go` behind `mmapx` | BSD-3-Clause | v1.2.0 | `x/exp/mmap` rejected (§6.4) |
| Tokenizers | Custom HF/SP/GGUF readers + `pkoukk/tiktoken-go` (offline loader) | MIT (tiktoken-go) | v0.1.8 | Oracle: `daulet/tokenizers` v1.27.0 (CGO-isolated); `eliben/go-sentencepiece` (Apache-2.0) for Gemma |
| Config | Go stdlib `encoding/json` | BSD-3-Clause | go1.27.5 | No schema library (§6.3) |
| GC/arena/pool | Stdlib `runtime/debug` + **custom arena/pool** | BSD-3-Clause / Faust | Go 1.27.5 | `arena` experiment rejected; `sync.Pool` scratch-only |
| FFT | Gonum `dsp/fourier` **primary-pending Phase-0 API verification** | BSD-3-Clause | v0.17.0 | Context7 FFT coverage thin; Faust FFT fallback |
| Resample (streaming) | FFmpeg CLI subprocess (`aresample`) | GPL/LGPL (subprocess, not linked) | `unknown` (binary) | Offline pure-Go option: custom windowed-sinc |
| Image stills | Stdlib `image/png|jpeg|gif` + Faust preprocessing kernels | BSD-3-Clause | Go 1.27.5 | WebP via FFmpeg |
| Video/audio decode | FFmpeg/ffprobe CLI behind `internal/media` | GPL/LGPL (subprocess) | `unknown` (binary) | Optional wrapper `u2takey/ffmpeg-go` Apache-2.0 (release `unknown`) |
| Testing | Stdlib `testing` (fuzz/race/bench) + custom llama.cpp harness | BSD-3-Clause / Faust | Go 1.27.5 | §14 |

### 16.2 Rejected alternatives (with reasons)

| Candidate | Subsystem | Reason (research-verified) |
|---|---|---|
| Gorgonia `gorgonia.org/gorgonia` | Matrix/tensor | Stale: v0.9.18 2023-12-03, ~3 y without release; Apache-variant license nuance flagged for legal; autodiff-training weight; no quant path (R1 §4) |
| CGO llama.cpp/ggml kernels | Quant | Contradicts Go-primary hierarchy (§4F); MIT v1.1.1 noted as PoC measuring stick only (R1 §3.2) |
| `vulkan-go/vulkan` (804★) | Vulkan | Vulkan 1.1.88 (2018), pushed 2023-08 — missing 1.2/1.3 core (R2 §1.3) |
| `dominikh/go-vk` | Vulkan | Self-declared unusable mirror; 3 surface extensions (R2 §1.3) |
| `CmdBlock/vk`, `inetprocess/vktty` | Vulkan | 404/nonexistent (verified) |
| Naga/wgpu (Go) | Shaders | Rust toolchain for zero Faust gain; Slang covers need (R2 §2) |
| Upstream VMA direct dep | GPU memory | C++ header-only; vendoring via CGO contradicts no-CGO primary path (R2 §3) |
| `vkngwrapper/arsenal` | GPU memory | "VMA port" at 4★, maturity `unknown` — reference only, audit required before any adoption (R2 §3) |
| gonnx runtime | ONNX exec | Opset-13 ceiling, MPL-2.0, gorgonia backend, Jan-2024 release (R3 §2.4) |
| `yalue/onnxruntime_go` | ONNX exec | CGO wrapper over ORT (MIT, tag v1.38.0 verified) — Faust must be an independent runtime; test-oracle only (R3 §2.5) |
| `reiver/go-safetensors` | Safetensors | 0★, view API unverified; split support unclear (R3 §3.3) |
| `golang.org/x/exp/mmap` | mmap | `ReaderAt`-only (copy per tensor defeats zero-copy); experimental/no-compat status (R3 §4.5) |
| `sugarme/tokenizer` | Tokenizers | Training-centric API; unfinished gotch ecosystem (R3 §5.3) |
| `tiktoken-go/tokenizer` as primary | Tokenizers | README-admitted missing special-token handling (R3 §5.3) |
| Go `arena` experiment | Memory | Requires non-default `GOEXPERIMENT=arenas`; own docs warn use-after-free (R4 §2.1) |
| `SetGCPercent(-1)` hot-path hacks; finalizers | GC/lifetime | Unbounded growth risk; deprecated guidance → `AddCleanup` (R4 §8) |
| `sync.Pool` for tensors | Pooling | Silent eviction + unbounded retention (R4 §7.2) |
| Gomplerate | Resampling | Stateless, spline-only, no anti-aliasing, drops tail (source-verified, R4 §4.1) |
| GoMLX (`gomlx/gomlx` v0.28.11, Apache-2.0) | Tensor/FFT runtime | **Investigated 2026-12-10 (Context7 + gh): excellent library, wrong role.** Pure-Go backend w/ Go 1.27 SIMD + FFT ops exist, ruthlessly maintained — but Faust's mandate is an *independent* tensor engine/IR/kernel stack (PRD §1, §5); adopting GoMLX as runtime = the wrapper the PRD forbids, its GGML claim lives in its CUDA backend (Faust targets Vulkan), and its dep tree (XLA/CUDA/ONNX) dwarfs Gonum. **Kept as optional second test-oracle + SIMD-pattern reference only**; Gonum remains primary oracle/FFT (§12.1, B6-confirmed) |
| Direct `internal/cpu` import | Detection | Stdlib-internal; not importable (R1 §2) |

### 16.3 Custom components required (summary — specs §18)

Fused quant kernels + registry (§7); memarena + tensorpool (§8); Vulkan suballocator/descriptor-pool/pipeline-cache/device-manager (§9.3); Safetensors reader+sharding (§6.3); ggufx validation wrapper (§6.1); ONNX generated bindings + frontend (§6.2); tokenizer readers/builders (§6.5); mmapx (§6.4); media subprocess manager (§12); llama.cpp bench harness (§14); FFT fallback if Gonum API disappoints (§12.1). Delegated to established tools: protobuf runtime, Vulkan loader/driver, SPIR-V compilers, FFmpeg decode, stdlib image/GC/testing.

### 16.4 Evidence quality notes

Context7 was actually called in R1–R4 (IDs named per report); several subsystems have **no** Context7 Go coverage (GGUF/Safetensors/mmap/SentencePiece Go libs; Gonum FFT; gonnx) — those facts rest on direct GitHub reads, stated per report. Maintenance recency signals use `pushed_at` values (clock-skew possible). Performance for every candidate is `unknown`/`needs-benchmark` — no benchmark claim in §16 rests on unverified numbers.

---

## 17. Selected library and technology stack with version information

Consolidated pin list (research-verified values; **re-verify at adoption** — pins age, and `unknown` stays `unknown`). Go toolchain target: PRD says Go 1.27.1+; research host go1.27.5 windows/amd64. Pin a 1.27.x patch and re-diff the `simd` surface at upgrade (§7.1).

| Component | Package / tool | License (verified) | Version (verified) | Role in Faust |
|---|---|---|---|---|
| Go toolchain | go1.27.x (pin) | BSD-3-Clause | 1.27.5 observed | Language/runtime; `GOEXPERIMENT=simd` for kern only |
| SIMD intrinsics | stdlib `simd`, `simd/archsimd` | BSD-3-Clause | Ships w/ 1.27.5; API moving (go1.28 master) | Tier-1/2 kernels (§7.2) |
| CPU features | `golang.org/x/sys/cpu` | BSD-3-Clause | v0.51.0 (latest tag; no GH releases) | Dispatch (§7.2) |
| CPU features (alt) | `github.com/klauspost/cpuid/v2` | MIT | v2.4.2 (2026-11-03) | Only if AMX/AVX10 detail needed |
| GGUF read | `github.com/abrander/gguf` | MIT | Untagged — pin commit | Behind `ggufx` (§6.1) |
| GGUF oracle | `github.com/gpustack/gguf-parser-go` | MIT | v0.30.0 | Test cross-check + inspection tooling |
| Protobuf runtime | `google.golang.org/protobuf` | BSD-3-Clause | v1.36.12 stable (v1.37.0-rc.1 latest tag) | ONNX + SentencePiece parsing |
| ONNX schema | `onnx/onnx` `onnx.proto` → Faust-generated bindings | Apache-2.0 (schema) | VERSION_NUMBER 1.25.0 | `internal/format/onnxproto/` (§6.2) |
| mmap | `github.com/edsrzf/mmap-go` | BSD-3-Clause | v1.2.0 | Behind `mmapx` (§6.4) |
| Vulkan (conditional) | `github.com/christerso/vulkan-go` | MIT | Untagged — pin commit; fork if still unversioned (P10) | §9 primary pending PoC |
| Vulkan (fallback) | `github.com/bbredesen/go-vk` | MIT | v1.4.366-0.4.0 | §9 fallback primary |
| FFI loader | `github.com/ebitengine/purego` | Apache-2.0 | v0.11.3 | §10 + Vulkan loader (Unix) |
| Shader toolchain | Slang `slangc`; `glslc` (SDK/`google/shaderc`); `glslangValidator` | Apache-2.0+LLVM-exc.; `google/shaderc` NOASSERTION per gh (verify SPDX); glslang SPDX `unknown` | Slang v2026.23.1 (2026-12-03); others pin in CI (`unknown` until chosen) | Build-time SPIR-V (§9.5) |
| Tokenizer BPE count | `github.com/pkoukk/tiktoken-go` | MIT | v0.1.8 | Offline loader mandatory (§6.5) |
| Tokenizer oracle (CGO, isolated) | `github.com/daulet/tokenizers` | MIT binding; Rust lib Apache-2.0/MIT dual (`unknown` exact — verify at adoption) | v1.27.0 (2026-03-30) | Tests + build-tag fallback only |
| SentencePiece ref | `github.com/eliben/go-sentencepiece` | Apache-2.0 | Untagged (`unknown`) | Gemma behavioral reference |
| Matrix/FFT (oracle + FFT primary-pending) | `gonum.org/v1/gonum` (`mat`, `blas/gonum`, `dsp/fourier`) | BSD-3-Clause | v0.17.0 (2026-01-10) | Tests/oracle; FFT pending B6 (§12.1) |
| Media | FFmpeg/ffprobe binaries via `os/exec`; optional `github.com/u2takey/ffmpeg-go` | GPL/LGPL (subprocess); ffmpeg-go Apache-2.0 | Binaries `unknown`; ffmpeg-go release `unknown` | `internal/media` (§12) |
| Stdlib surface | `encoding/json`, `image/{png,jpeg,gif}`, `runtime/debug`, `testing`, `sync`, `unsafe` (quarantined) | BSD-3-Clause | Go 1.27.5 | Config, stills, GC control, tests (§8, §12, §14) |

**ONNX supported-matrix (honesty deliverable, PRD §3):** Faust publishes, per release, the exact ops/opsets/dtypes it imports and executes; anything outside the matrix errors at import. Initial matrix targets transformer-inference ops (MatMul/Gemm, Attention-class composites via adapters, Softmax, LayerNorm/RMSNorm-class, elementwise activations, Reshape/Transpose/Gather-class movement ops) — the *published* matrix is generated from the kernel registry (§5.2) so docs cannot drift from code. Full-matrix conformance claims require ONNX backend-test evidence per op (R3 §2.4 gonnx lesson: skipped tests ≠ coverage).

---

## 18. Custom Faust library development specifications

Per PRD §4G + R3 §7 + R4 §7: each custom component documents missing functionality, why candidates fail, API, ownership/safety rules, and its validation plan. Common Faust-custom quality bar (no exceptions): unit tests · integration tests · fuzz tests (parsers/untrusted input) · benchmarks · `-race` where concurrent · bounds checking · ownership docs · cross-platform CI · godoc. Standalone extraction (own module) when the package is Faust-internal-free and stable.

| Component | Missing functionality / why no library | API sketch (illustrative) | Safety + validation plan |
|---|---|---|---|
| `internal/quant` registry + fused kernels (§7.3) | No Go GGUF quant-kernel library exists (verified negative) | `Registry[GGMLType] → {Block, Kernel, Dequant}`; `MatVecQ8_0(dst, w []byte, x, rows, cols)` | Scalar oracle per type; differential fuzz vs oracle; bench vs llama.cpp kernels (B11). IQ tables vendored from pinned llama.cpp tag (MIT attribution) |
| `internal/memarena` (§8) | `arena` experiment unusable (opt-in toolchain, UAF warnings); no bounded custom arena in stdlib | `New/NewMapped/Alloc/Bytes/Reset/Free/Stats` | Generation-tagged views; double-free/idempotent-Close tests; fuzz bounds; cap-exceed = error tests; B4 |
| `internal/tensorpool` (§8) | `sync.Pool` evicts silently + unbounded; no bounded shape-keyed pool | `Get(shape,dt) []float32` (zeroed); `Put` drops when full; `Drain` | Double-`Put` debug assertion; race tests; B5 |
| `internal/mmapx` (§6.4) | edsrzf lacks size guard/madvise/ownership discipline Faust requires | `Open(path) (*File,error)`; `Bytes()`; `Advise(hint)`; `Close` | `len≤maxInt` guard; Linux madvise; 3-OS CI; AddCleanup net |
| `internal/format/safetensors` (§6.3) | No candidate provides sharding + reject-dtype policy; best candidate dormant/untagged | `Open/OpenIndex/Tensor/Metadata` | Fuzz `Open` (mutated headers + random bytes); cross-check vs Python safetensors fixtures; `-race` (R3 §7.1) |
| `internal/format/ggufx` (§6.1) | No library exposes engine-grade validation caps/offline checks | `Open(path,Limits)/Arch/Meta/Tensors/Advise/Close` | Fuzz truncated/mutated GGUF (v1–3, splits); GPustack oracle table-diff in tests |
| `internal/format/onnxfront` + generated bindings (§6.2) | `onnx/onnx` ships no Go bindings; runtimes rejected | Parse `ModelProto` → validate ir/opset → lower to IR | Size/recursion caps; external-data path confinement tests; backend-test subset per supported op |
| `internal/tokenizer` (§6.5) | No pure-Go candidate covers HF-json + SP-Unigram + GGUF KVs (§6.5 table) | `Encode/Decode` per surface; GGUF KV builder | Fuzz KV→vocab construction (mismatched lens, dup tokens, OOR ids); daulet oracle corpus diff; merge-loop bound tests |
| `internal/vkbackend` suballocator/pools/cache (§9.3) | Bindings offer 1:1 alloc only; VMA is C++; arsenal immature | `Allocator{Alloc,Free,Stats}`; `PipelineCache.GetOrCompile`; `DescriptorPool{Acquire,Release}` | Fragmentation/alignment stress (P6); fence-gated recycling tests; cache-key collision tests (P7) |
| `internal/kern` scalar+SIMD tiers (§7) | No Go quant/SIMD kernel library; stdlib SIMD experimental | Registry dispatch (§5.2); `Detect()`-selected tiers | Per-op differential tests vs scalar; `AllocsPerRun`=0 hot-path asserts; `-race`; B3/B11 |
| `internal/media` (§12) | No engine-safe decode boundary library (ffmpeg-go optional) | ffprobe-with-timeout + frame/PCM pipe-out; context-kill | Hostile-media timeouts; binary-missing graceful degradation; no engine linkage |
| `internal/bench` harness (§14) | No cross-engine (llama.cpp) orchestration tool exists | `Case/Result/Engine` (R4 §7.4) | Golden-run diffing; machine-profile capture asserted non-empty |
| Faust FFT (fallback, §12.1) | Gonum API unverified via Context7; stdlib has none | Windowed STFT on power-of-two sizes | B6 decides; Quinn/DFT oracle tests |

Ownership rule for all: the **Faust wrapper is the security boundary**, not the underlying library (R3 §1.5 pattern generalized). If an upstream stalls, the wrapper API is the swap point — which is why wrappers are thin and internal.

---

## 19. Phased implementation roadmap

Dependencies are hard gates: no phase starts its dependent work before the prior gate's exit criteria pass. Deferred features (PRD §11) are listed per phase and never silently pulled forward.

```mermaid
flowchart LR
    P0["P0 Feasibility<br/>PoCs + benchmarks"] --> P1["P1 Core tensor engine"]
    P1 --> P2["P2 GGUF + Safetensors"]
    P2 --> P3["P3 Basic LLM inference"]
    P3 --> P4["P4 CPU perf (SIMD/quant)"]
    P4 --> P5["P5 Vulkan backend"]
    P3 --> P6["P6 ONNX frontend"]
    P4 --> P7["P7 Audio/image/video"]
    P6 --> P7
    P5 --> P8["P8 Advanced inference"]
    P7 --> P8
    P8 --> P9["P9 Production readiness"]
    P0 -.->|"P2/P5/P7 Vulkan PoC verdict"| P5
```

### Phase 0 — Feasibility, research and dependency selection (PRD §11)

- **Deliverables:** this architecture + R1–R4; version pin list (§17) re-verified; PoC results for Vulkan P1–P10 (R2 §7), SIMD dot-shape + arm64 reality (R1 §7), FFI/FFT/GC benchmarks B1–B11 (§14, at least B1–B6, B8, B11 bring-up).
- **Dependencies:** none (entry gate). Context7 + GitHub verification per PRD §4A/E.
- **Challenges:** `simd` API churn (absent from go1.27 API file — isolate in `kern`); christerso compute-pipeline gap; arm64 `ARM64Features` minimal (PMULL only).
- **Testing strategy:** PoC harnesses are throwaway but measured; every PoC records pass/fail against its checklist item, no anecdotes.
- **Exit criteria (measurable):** Vulkan verdict recorded (primary assigned: christerso iff P1–P6 pass on Win+Linux; macOS P8 recorded) · B1–B3 numbers archived deciding §10 · B6 decides FFT (§12.1) · horizontal-reduce method names confirmed per arch or asm-fallback decision recorded · BF16/F16 CPU path decided · all §17 pins re-verified with SPDX captured (P9).
- **Deferred:** all production code; ONNX/media production paths.

### Phase 1 — Core Tensor Engine

- **Deliverables:** `internal/tensor`, `internal/ir` (+ optimizer skeleton: shape propagation, DCE), `internal/memarena`, `internal/tensorpool`, `internal/mmapx`, `internal/cpufeat`, `internal/kern` scalar kernels (MatMul/MatVec/elementwise/norms/softmax/RoPE activations), kernel registry, `internal/hw` CPU probe. CPU-only execution of hand-built IR graphs.
- **Dependencies:** P0 exit; B4/B5 arena/pool numbers.
- **Challenges:** zero-hot-path-alloc discipline from day one; ownership/generation design before kernels proliferate.
- **Testing:** scalar-oracle unit tests per op; arena/pool fuzz + bounds; `AllocsPerRun` assertions; `-race` CI (CGO) + CGO-free release config both green.
- **Exit criteria:** every §7-priority op has a scalar kernel + oracle test · hot kernels assert 0 allocs/run after warm-up · arena cap-exceed and double-Put paths error (not panic) under test · CPU-only graph execution demo (hand IR → correct outputs vs Gonum oracle).
- **Deferred:** SIMD tiers (P4), Vulkan (P5), formats (P2), LLM adapters (P2/P3).

### Phase 2 — GGUF and Safetensors (imports, tokenizers, first adapter)

- **Deliverables:** `ggufx` over abrander/gguf + validation; custom Safetensors reader + sharding; `hfconfig`; `mmapx` integration; tokenizer stack (§6.5: GGUF builder first, HF-json reader, SP-BPE, offline tiktoken); first architecture adapter (Llama-class) building IR from GGUF/Safetensors+config.
- **Dependencies:** P1 IR/tensor semantics frozen; P0 pin re-verification.
- **Challenges:** abrander single-author risk → wrapper-as-boundary + custom-reader fallback (§6.1); tokenizer parity (daulet oracle diffs).
- **Testing:** fuzz all parsers/tokenizer builders (seeded corpora); GPustack oracle table-diffs; Python-safetensors fixture cross-checks; tiny real-model load tests.
- **Exit criteria:** ≥1 tiny GGUF and ≥1 tiny sharded Safetensors+config model load to identical IR (tensor names/shapes/dtypes match oracle) · fuzz runs (≥ agreed soak, e.g. 10 min/target in CI nightly) with zero panics · pickle-magic test inputs rejected at sniffing · adapter produces runnable IR.
- **Deferred:** ONNX (P6), Unigram-SP if corpus shows need before P7 (otherwise P7), quantized KV (P8).

### Phase 3 — Basic LLM Inference

- **Deliverables:** transformer execution (prefill + decode), attention MHA/GQA, RoPE, RMSNorm, KV cache v1 (block-paged, §11.3), sampling, streaming generation, `faust` public API v1 (§13), first public demo path (GGUF Llama-class, CPU).
- **Dependencies:** P2 adapters/tokenizers; P1 kernels (scalar+F32 first, quant kernels may lag into P4 — F32 path must work end-to-end first).
- **Challenges:** decode-loop allocation discipline; KV lifetime correctness under cancellation.
- **Testing:** golden-output tests (fixed seed/sampling vs reference implementation on tiny models); concurrent-session isolation tests; context-cancellation tests; bench harness smoke run (B11 minimal).
- **Exit criteria:** end-to-end streaming generation on a real tiny GGUF (CPU-only, CGO-free build) · token-for-token match vs oracle on fixture prompts (greedy) · sessions isolated under `-race` · harness B11 produces archived JSON.
- **Deferred:** SIMD speed (P4), Vulkan (P5), advanced batching/speculation (P8).

### Phase 4 — CPU Performance Optimization

- **Deliverables:** tier-1/2 SIMD kernels (§7.2) incl. fused quant MatVec/dot (Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K), tier-3 asm only where PoC-proven necessary; cache-aware blocking; multithreaded CPU execution with per-worker scratch; GC config finalized from B8; `internal/native` purego path only if B3 proves a kernel win.
- **Dependencies:** P3 correct baseline; P0 B3/B8 numbers.
- **Challenges:** `simd` churn isolation; arm64 NEON quality (`unknown` until measured); width variance (128/256/512) blocking design.
- **Testing:** per-kernel differential tests (SIMD vs scalar oracle, all tiers, fuzz shapes); `AllocsPerRun`; benchmark regressions vs scalar baseline archived per PR (§14 targets T2/T4).
- **Exit criteria:** every fused quant kernel oracle-clean + benchmarked; no tier ships slower than the tier below on its target shapes (measured, archived) · B8 GC config locked · CPU `faust` binary runs the §14 harness with published baseline numbers.
- **Deferred:** Vulkan kernels (P5); speculative/cont. batching (P8).

### Phase 5 — Vulkan Backend

- **Deliverables:** `vkbackend` per §9.3 (device manager, suballocator, descriptor pool, pipeline cache); Slang/glslc kernel set for the §9.3 op list; hybrid planner placement (§9.4); `faust_vulkan` build tag; Windows/macOS loader solution per P1 verdict (patched christerso loader, bbredesen switch, or §9.5 Faust binding — decided at P0/P10, implemented here).
- **Dependencies:** P0 PoC gate passed (hard block: no P5 start on failed P2); P3/P4 kernels as CPU fallback for every GPU op.
- **Challenges:** unverified compute/subgroup/timeline surface (§9.2); MoltenVK feature variance; pipeline-cache cold-start costs.
- **Testing:** P2–P8 rerun as regression suite; GPU-vs-CPU differential tests per kernel; suballocator fragmentation stress (P6); pipeline-cache persistence/hit-rate test (P7).
- **Exit criteria:** P1–P8 green on Win+Linux (P8 macOS recorded with explicit unsupported list) · every GPU kernel CPU-differential clean · placement cost model uses *measured* constants; harness shows GPU win only on shapes where placement chose GPU · CPU-only build + run unaffected with tag off.
- **Deferred:** multi-GPU (P8), AMD/other-vendor tuning beyond correctness, subgroup-dependent kernels unless P4 verifies support.

### Phase 6 — ONNX Frontend

- **Deliverables:** generated `onnxproto` bindings; `onnxfront` parser/validator/lowerer (§6.2); published supported-matrix generated from registry (§17); planner partitioning for backend-unsupported ops; constant-folding reuse from shared optimizer.
- **Dependencies:** P1 IR/optimizer; §17 protobuf pin; (independent of P5 — CPU execution suffices; Vulkan placement inherits for free).
- **Challenges:** dynamic shapes; opset honesty (no silent partial execution); external-data confinement.
- **Testing:** per-op ONNX backend-test subsets; malformed-proto fuzz; size-cap adversarial tests.
- **Exit criteria:** transformer-representative ONNX fixture graphs import + execute CPU-correct vs oracle · unsupported op/opset/type fixtures error at import with the published matrix as reference · matrix in docs generated from registry (drift test in CI).
- **Deferred:** exotic ops beyond transformer set; full opset coverage claims (explicitly never without backend-test evidence).

### Phase 7 — Audio, Image and Video

- **Deliverables:** `internal/media` FFmpeg subprocess boundary; `internal/audio` (STFT/mel on Gonum-FFT-or-fallback per B6; FFmpeg `aresample` streaming); `internal/vision` preprocessing kernels; Whisper-class audio adapter on the shared runtime; streaming audio/video frame ingestion without engine linkage.
- **Dependencies:** P1 tensor engine; P3 session/streaming API (reused); P0 media PoC (ffmpeg-go vs thin wrapper decision).
- **Challenges:** streaming STFT state correctness; binary discovery/version drift; large-activation budget errors surfacing cleanly.
- **Testing:** mel-spectrogram fixtures vs reference (B7 SNR assertions); timeout/kill tests on hostile media; missing-binary graceful degradation.
- **Exit criteria:** offline + streaming Whisper-class fixture transcribes to reference-matching ids · video fixture streams frames through planner without full buffering · no FFmpeg symbols linked into engine binary (build assertion) · WebP fixture routes via FFmpeg.
- **Deferred:** real-time mic capture frameworks (input plumbing is caller's PCM), diffusion pipelines beyond component kernels (adapter work).

### Phase 8 — Advanced Inference

- **Deliverables:** continuous batching, paged KV serving + prefix caching, quantized KV cache, speculative decoding (draft/verifier adapters), graph-execution caching, multi-device placement.
- **Dependencies:** P3–P7 stable cores; §14 harness extended per feature (no feature without a benchmark case).
- **Challenges:** scheduler fairness/backpressure; KV quantization accuracy validation per model family.
- **Testing:** per-feature harness cases vs P3 baselines; soak tests concurrent sessions; accuracy regression suites for quantized KV.
- **Exit criteria:** each feature ships with archived harness evidence of its target-workload win (or is dropped) · concurrent-session scaling curve published (§14 metrics) · no regression > agreed threshold on P3/P4 baselines.
- **Deferred:** distributed/multi-node serving (out of PRD scope), training anything.

### Phase 9 — Production Readiness

- **Deliverables:** cross-platform CI matrix (Win/Linux/macOS × amd64/arm64; race-CGO + release-CGO-free configs); fuzz soak jobs; dependency/security audit (SPDX/license re-verification incl. transitive, per P9 at adoption); packaging (static CPU binary; Vulkan loader notes per OS); documentation (API godoc, supported matrices, platform limitations §9.2/§20); stable-API policy for `faust` package (semver; `internal/*` explicitly unstable); standalone-module extraction decisions for §18 packages that qualify.
- **Dependencies:** P8 exit; P5 platform verdicts known (macOS limitations published, not hidden).
- **Challenges:** arm64/wasm runtime verification gaps (`unknown` in research — must be closed or explicitly platform-scoped in docs); wasm is best-effort until executed on real targets.
- **Testing:** full §15 matrix; release-candidate harness runs archived; install-from-clean-machine smoke tests per OS.
- **Exit criteria:** CI green on all published platform cells (or cell removed from support list) · dependency audit clean (no `unknown`-license runtime deps; shaderc/glslang SPDX resolved before vendoring) · public API frozen with versioning policy · every `unknown` in §§16–17 either resolved or carried as a documented limitation.
- **Deferred (explicitly post-v1):** CUDA/Metal backends (interface-ready, §9.4), auto-tuning infrastructure, ONNX opset universality, in-process media decode (never — §12 boundary is permanent).

---

## 20. Technical risks, bottlenecks and mitigation strategies

| # | Risk / bottleneck | Evidence | Mitigation (phase) |
|---|---|---|---|
| R-1 | **`simd`/`archsimd` API churn**: experimental, absent from go1.27 API file, moving in go1.28 master; doc BUG list (reflection, initializers, traces) | R1 §1.1 verified | Isolate in `internal/kern` leaves; pin Go 1.27.x; `go doc` surface diff at every upgrade; scalar tier always ships (P0/P4). Residual: forced rewrite per Go release — budgeted, not feared |
| R-2 | **No turnkey dot product**; float horizontal-add name `unknown` per arch; VNNI-intrinsic availability `unknown` | R1 §1.1, §7 | PoC builds dot from `MulAdd`+reduce; asm tier-3 only on proven gap (P4). If VPDPBUSD-class ops absent: F32-dot fallback decision with measured cost |
| R-3 | **arm64 SIMD reality**: `ARM64Features` = PMULL only in 1.27.5; NEON codegen quality + SVE gating `unknown`; wasm runtime `unknown` | R1 §1.1, §7.3 | Real-hardware PoC (P0); arm64 ships scalar+NEON-best-effort with published perf; wasm explicitly best-effort until executed (P9 scope honesty) |
| R-4 | **Hand-asm maintenance sink**: per-arch duplication, no compiler help, own CPUID/OSXSAVE dispatch | R1 §1.1, R4 §1.3 | Tier-3 gate: instruction missing in tiers 1–2 **and** benchmark-proven hot (§7.2). Default answer is no |
| R-5 | **christerso unversioned + Linux-only loader**: no tags/releases; `libvulkan.so.1`-only generated loader; compute pipeline unverified | R2 §1, §1.1, §1.2 verified | PoC gate P1–P10 before commitment (P0); fork/vendor with Faust releases if still unversioned (P10); bbredesen fallback (CGO) or §9.5 Faust binding scoped (~40 commands) |
| R-6 | **Subgroup/timeline support `unknown` both bindings**; MoltenVK matrix unknown (push-constant 128 B, portability subset) | R2 §1.2, §6 | P4/P5/P8 probes; scheduler designed to not depend on either (§9.4); unsupported features published, never assumed (P9) |
| R-7 | **abrander/gguf single-author, untagged, no fuzz evidence** — engine's most security-sensitive parser rests on it | R3 §1.3–1.5 | `ggufx` wrapper *is* the security boundary (caps/overflow/alignment); pin by commit; GPustack oracle diffs; full-custom reader documented fallback with wrapper as swap point (§18) |
| R-8 | **Tokenizer parity gaps**: no pure-Go HF-fast/ Unigram coverage verified; daulet forces CGO + unverified Windows prebuild | R3 §5.3–5.4 | Custom-first readers with daulet as test oracle; CGO fallback build-tagged; Unigram custom is P7-scope if corpus demands (§6.5) |
| R-9 | **GC interference**: no per-goroutine control; mmap outside `GOMEMLIMIT`; `sync.Pool` eviction surprises | R4 §2 verified | §8 strategy: allocation-avoidant hot path + always-on memory limit + bounded retention + load shedding; B8/B10 measurements (P4) |
| R-10 | **FFI mirage**: purego/CGO overheads `needs-benchmark`; purego 2000-callback cap + Windows struct-callback ban | R4 §1 | B1–B3 before any native kernel exists; `internal/native` quarantine; delete-if-not-proven rule (§10 rule 6) |
| R-11 | **ONNX scope creep**: dynamic shapes, opset surface, external-data escapes | R3 §2, §8 | Published registry-generated matrix (§17); import-time errors; P6 exit requires backend-test subsets per claimed op |
| R-12 | **GPU placement pessimization**: GPU assumed-faster fallacy (transfers, small ops) | PRD §2 | Cost model with measured constants (§9.4); CPU default for small/dequant ops; harness-verified wins only |
| R-13 | **Media/supply-chain surface**: FFmpeg version drift, tokenizer runtime downloads, transitive licenses (`unknown` shaderc/glslang SPDX; daulet dual-license detail) | R3 §8, R4 §5 | Subprocess-only media (§12); offline loaders mandatory; P9 audit blocks release on unresolved runtime-dep licenses |
| R-14 | **llama.cpp parity risk**: Faust may not beat llama.cpp universally (PRD §9 says so explicitly) | PRD §9 | Targets scoped to where Faust advantages are structural (zero-copy streaming, fused kernels, placement) — §14 T3; publish losses honestly |

**Top bottleneck (honest ranking):** P0's Vulkan compute verification (R-5/R-6) and the SIMD dot-product shape (R-1/R-2) gate the two headline performance stories. Everything else (CPU scalar path, formats, LLM decode) proceeds independently of both — by design (§2 anchors), so a failed PoC degrades Faust to "fast CPU engine, GPU later" instead of blocking the project.

---

## Appendix A. PRD coverage map (§§1–12 → architecture sections)

| PRD § | Requirement (short) | Covered in | Status |
|---|---|---|---|
| §1 | Go SIMD (`simd`/`archsimd`), portable+arch kernels, scalar fallback, runtime dispatch, AMD64/ARM64 | §7 (tiers, detection), §2 placement, §19 P0/P4 | Covered; arm64/wasm runtime `unknown` → P0/P9 |
| §1 | Quantization subsystem (F32/F16/BF16, Q8_0…Q6_K, IQ registry), fused kernels | §7.3 (verified layouts), §18 | Covered; IQ per-type verify in registry; BF16 `unknown`→P0 |
| §1 | Custom allocation/GC (arenas, pools, mmap, scratch, cache-aligned, ownership) | §8, §18 | Covered; Go `arena` experiment rejected with reason |
| §1 | FFI evaluation (CGO/purego/asm/native), benchmark-before-select | §10, §14 B1–B3 | Covered; numbers `needs-benchmark` by design |
| §2 | Vulkan primary, CPU works without it, library selection criteria | §9 (decision table + PoC gate) | Covered conditionally — primary only post-P1–P10 |
| §2 | Vulkan subsystem (device, memory, buffers, descriptors, pipelines, SPIR-V, queues, sync, caching) | §9.3 | Covered; subgroup/timeline `unknown`→P4/P5 |
| §2 | GPU kernel optimization (fusion, transfers, async, subgroups…) | §9.3, §9.4 | Covered as design; subgroup-dependent items gated on probe |
| §2 | Hybrid CPU/GPU scheduler, backend-independent interface | §9.4, §5.2 planner | Covered |
| §2 | Cross-platform Win/Linux/macOS × AMD64/ARM64, portability limits | §9.2, §9.5, §19 P5/P9 | Covered; MoltenVK matrix `unknown`→P8 |
| §3 | Modular import; graph/weight/config/tokenizer distinct | §6 intro, §2 rules | Covered |
| §3 | GGUF loader (header/meta/tensors/offsets/quant/mmap/zero-copy/arch/validation) | §6.1 | Covered via abrander+`ggufx` |
| §3 | ONNX frontend (proto, graph, initializers, shapes, opsets, validation, folding, mapping, partitioning, honesty) | §6.2, §5.2, §17 matrix | Covered; matrix generated from registry |
| §3 | Safetensors (header/JSON/descriptors/dtypes/mmap/zero-copy/large/sharded/index/config integration) | §6.3 | Covered via custom reader |
| §3 | Additional ecosystems (HF configs/tokenizers, SentencePiece, sharded, safe `.pt` conversion) | §6.3, §6.5, §6.6 | Covered; no in-process pickle (anchor 2) |
| §4 | Library discovery discipline (Context7-first, 2–4 candidates, readiness framework, §4D matrix, independent verification, hierarchy, custom-when-needed, decision deliverable) | §16 (report), §17 (stack), §18 (custom specs); method preserved in R1–R4 | Covered |
| §5 | Unified IR + 13-component runtime, interaction boundaries, no tight coupling | §2, §4, §5 | Covered |
| §6 | LLM inference (Llama/Qwen/Mistral/Gemma, tokenize/prefill/decode/attention/GQA/RoPE/RMSNorm/KV/quantized/sampling/streaming/sessions) + advanced (cont. batching, paged KV, speculative, prefix, quant-KV…) | §11; advanced → §19 P8 | Covered; advanced features benchmark-gated |
| §7 | Audio (preprocess/resample/STFT/mel/FFT/encoders/streaming; Whisper) | §12.1 | Covered; FFT Gonum primary-pending B6 |
| §7 | Image/vision (preprocess/conv/ViT/VAE/diffusion) | §12.2 | Covered (shared runtime) |
| §7 | Video (frames/temporal/3D-conv/streaming; decode separate, FFmpeg) | §12.3 | Covered |
| §8 | Memory safety (heap/native, unsafe, mmap, GPU ownership, async, destruction, lifetimes, bounds, concurrency, alloc failure, reclamation, leaks) + test list | §8, §15 | Covered |
| §9 | Benchmarking vs llama.cpp (identical conditions, 12 metrics, kernel benches, honest targets) | §14 | Covered; all numbers `needs-benchmark` until P0/Phase runs |
| §10 | Project structure + idiomatic public API (init/devices/backends/load/sessions/budgets/generate/multimodal/stream/close) | §4, §13 | Covered |
| §11 | Roadmap Phases 0–9 (deliverables/deps/challenges/testing/exit criteria/deferred) | §19 | Covered (all five elements per phase) |
| §12 | Research/decision requirements (verify before proposing, alternatives, perf/portability/safety/maintenance, custom-vs-delegate, established-vs-experimental) | §1 honesty rule, §16.4, per-section decision tables | Covered |

**Not coverable from R1–R4 (explicit gaps, routed to gates — never invented):** (1) subgroup/timeline capability of either Vulkan binding; (2) arm64/wasm SIMD runtime behaviour; (3) all FFI/FFT/kernel performance numbers; (4) exact dtype breadth of dormant Safetensors libs (moot — custom reader); (5) daulet Windows prebuild + exact Rust dual-license terms; (6) shaderc/glslang SPDX strings; (7) ffmpeg-go latest release. Each maps to a P0/P6/P7/P9 gate above.

## Appendix B. Index of illustrative sketches

All Go code blocks in §§4–5, 8, 13, 14, 18 are **illustrative design sketches** (Faust-owned proposals), not verified library APIs. Verified library facts (function names like `proto.UnmarshalOptions`, purego `Dlopen`, gguf `Data`/`Madvise`, Gonum package paths, Vulkan command names) appear only where R1–R4 verified them, cited inline. No other API is asserted to exist.






