# R3 — Model Formats & Tokenizers: Library Research for Faust

> Scope: PRD §3 (Model Format Compatibility), §4 (Library Discovery / Selection / Custom
> Development), §6 (LLM Inference). Subsystems: GGUF parsers, ONNX (protobuf + runtime),
> Safetensors parsers, memory mapping, tokenizers, HF `config.json`.
> Method: Context7 MCP (`context7_resolve-library-id` + `context7_query-docs`) was used
> first for every candidate; every Context7-sourced fact below names the library ID and
> query. Anything Context7 could not resolve or that it returned no Go documentation for
> was verified against the official GitHub repository (via `gh api`), release/tag lists,
> file listings, and README/source reads. Unverified fields are marked `unknown` — nothing
> below invents APIs, versions, licenses, or benchmarks.
>
> **Context7 coverage summary (honest):** Context7 resolved and served real Go docs for
> `google.golang.org/protobuf` (`/protocolbuffers/protobuf-go`) and `tiktoken-go`
> (`/pkoukk/tiktoken-go`, also `/tiktoken-go/tokenizer`). It resolved the ONNX proto schema
> (`/onnx/onnx`) and the `yalue/onnxruntime_go` wrapper (`/websites/pkg_go_dev_github_com_yalue_onnxruntime_go`).
> It did **not** resolve any Go GGUF parser, any Go Safetensors parser, `golang.org/x/exp/mmap`,
> `edsrzf/mmap-go`, or any SentencePiece Go library — for those, `resolve-library-id` returned
> only Rust/Python/spec libraries (`/infinitensor/gguf`, `/safetensors/safetensors`, `/golang/go`),
> and the Go candidates below were verified directly on GitHub instead. No Context7 inspection
> is claimed for those candidates.

---

## 1. GGUF parsers (Go)

### 1.1 What Faust needs (PRD §3)

Header parsing, metadata KV parsing, tensor descriptors (name, dims, GGML type, offset),
quantization metadata exposure (per-tensor GGML type + block/trait info), architecture
identification (`general.architecture`), mmap/zero-copy tensor views, validation of malformed
files, integration with Faust's internal tensor representation without leaking GGUF types.

GGUF format facts used below (verified, not assumed):

- File layout per the official spec in `ggml-org/ggml` (`docs/gguf.md`): magic `"GGUF"`,
  `version: u32`, `tensor_count: u64`, `metadata_kv_count: u64`, then metadata KVs, tensor
  infos, alignment padding, then tensor data. Context7 `/infinitensor/gguf` confirmed the
  24-byte header struct and the tensor-meta layout (name string, `ndim: u32`, `ndim`×`u64`
  dims, GGML type, `offset: u64`) and the `GGmlType` enum (F32=0 … Q4_0_8_8=33 in that Rust impl).
- `abrander/gguf` confirms the same enum in Go extends to 42 (`Q2_0`) in current ggml
  (its `GGML.go` lists `GgmlF32=0` … `GgmlQ2_0=42`, `ggmlCount=43`, with deprecated
  `Q4_2/Q4_3/Q4_0_4_4/…` annotated "support has been removed").

### 1.2 Candidates investigated

| Candidate | Source |
|---|---|
| `github.com/gpustack/gguf-parser-go` | GitHub repo + README + `file.go`/`ggml.go`/`file_option.go` reads. `gpustack/gguf-go` (the name in the task brief) returns **404 — does not exist**; the real repo is `gguf-parser-go`. |
| `github.com/abrander/gguf` | GitHub repo + README + `Data.go`/`GGML.go`/`mmap_unix.go` reads. |
| `github.com/infinitensor/gguf` (Rust) | Context7 `/infinitensor/gguf` — **not Go**, listed only as spec reference. |

### 1.3 Comparison table (§4D fields)

| Field | gpustack/gguf-parser-go | abrander/gguf | infinitensor/gguf (Rust, reference) |
|---|---|---|---|
| Package | `github.com/gpustack/gguf-parser-go` | `github.com/abrander/gguf` | Rust crate (not Go) |
| Language | Go | Go | Rust |
| License | MIT (repo license field) | MIT | unknown (not verified — out of scope) |
| Latest release | v0.30.0 (tag, verified via releases API) | none published (no tags/releases) | unknown |
| Maintenance | Active — pushed 2026-12-10, 320 stars, frequent releases; used by GPUStack for GGUF review/estimation in production tooling | Moderate — pushed 2026-10-20, 14 stars, no tagged releases; newest commit recency good but unproven adoption | Active (Rust) — not usable from Go without FFI |
| Documentation | README (extensive), godoc via pkg.go.dev (implied), tests in-repo (`file_*_test.go` incl. `file_validation_test.go`, `file_read_limits_test.go`) | README + pkg.go.dev badge; `Metadata_test.go`, `Writer_test.go`, `memFile_test.go` in-repo | Context7 `/infinitensor/gguf` (683 snippets) — Rust only |
| Header/metadata/tensor parsing | Yes: `GGUFFile` struct with `Header`, `TensorInfos`, `Padding`, split-file fields (`file.go`). "this structure lacks the tensor data part" | Yes: `gguf.OpenFile`, `g.Version`, `g.Metadata.String("general.architecture")`, `g.Tensors` (README example) | Yes (Rust): `GGufFileHeader{version, tensor_count, metadata_kv_count}`, `read_tensor_meta` |
| Quantization metadata | Full GGML type table with traits: `GGMLTypeTrait{BlockSize, TypeSize, Quantized}` map from F32 through `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `F8_E4M3` (`ggml.go`) — matches current ggml | Full `GGML` enum 0–42 incl. IQ variants, TQ1_0/TQ2_0, MXFP4/NVFP4 (`GGML.go`); `sizes.go` present (block-size computation) | `GGmlType` enum + `GGufTensorInfo::{ty,shape,offset,nbytes}` accessors |
| Metadata KVs | Yes (`file_metadata.go`); architecture keys, tokenizer keys (`file_tokenizer.go`) | Yes: typed `Metadata` with `String/Int` getters and compile-time-checked `Set[T]` (`Metadata.go`, README) | Yes (Rust) |
| mmap / zero-copy | Optional mmap for local files: `file_option.go` `MMap bool`, `UseMMap()` option; `util/osx/file_mmap_{unix,windows,js}.go` using `unix.Mmap(..., PROT_READ, MAP_SHARED)`. **But** the parsed `GGUFFile` deliberately excludes tensor data — it is a metadata/estimation parser ("Review/Check GGUF files and estimate memory usage"), also supports remote/HF chunked reads without downloading the file | Yes: `Data` is "a slice of a read-only memory mapping of the file… invalid after the Reader is closed" (`Data.go`); `mapFile` via `syscall.Mmap` on unix (`mmap_unix.go`); **also exposes `Data.Madvise(Advice)` and `Mlock/Munlock` (Linux)** — the only candidate with madvise/mlock built in. Cross-platform: `mmap_other.go`/`mmap_unix.go` build-tagged; Windows path exists as `Data_other.go` fallback (`ErrUnsupported` on unsupported platforms) | Rust `mmap` crate based (not verified in detail) |
| Split GGUF files | Yes (`SplitPaddings`, `SplitTensorDataStartOffsets`) | Yes (`split.go` present) | unknown |
| Validation / fuzz-friendliness | Read-limits tests exist (`file_read_limits_test.go`), validation tests (`file_validation_test.go`); fuzz targets not verified (`unknown`) | Pure metadata+bytes reader; `memFile_test.go` suggests in-memory testing; fuzz targets not verified (`unknown`) | unknown |
| Writing | Not a writer (parser/estimator) | Yes: `NewWriter` to `io.WriterAt`, `WriteTensor`/`CopyTensor`, `TensorCopy` between files (README) | Yes (Rust writer) |
| Safety | Go stdlib `encoding/binary` + `io` (`file.go` imports); mmap via `golang.org/x/sys/unix`-style helper (`util/osx`). No unsafe verified in the files read | Uses `unsafe` only at the mmap boundary (`syscall.Mmap`); `Data` documented read-only, lifetime tied to `Reader.Close` | Rust — memory-safe by construction |
| Platform | Windows/macOS/Linux (mmap helpers for unix + windows + js); amd64/arm64 untested here → `unknown` for arch matrix | unix mmap + other-platform fallback; Windows mmap support present via `Data_other.go` (exact quality `unknown` without source read of that file) | Cross-platform Rust |
| CGO | No (pure Go; mmap via syscalls) | No | N/A |
| Limitations | **Does not retain tensor bytes** — designed for metadata inspection and size/TPS estimation, not for feeding tensors to an engine. Pulling tensor data would need the mmap'd bytes handled externally. API is estimator-oriented (`GGUFFile` carries JSON tags, model-size estimation fields) | Small, single-author, no tagged releases (pin by commit). `Madvise` is Linux-only; `ErrUnsupported` on some platforms. Writing support is extra surface Faust does not need | Not Go; would require CGO/FFI — rejected for Faust's pure-Go core |
| Verdict | **Alternative / reference** — best-in-class for remote metadata probing and trait tables; not the tensor-feeding primary | **Recommended primary (with the §1.5/§4G caveat below)** — purpose-built reader returning zero-copy `Data` slices + madvise, GGUF v1–3 read, v3 write | Rejected for Go use; useful as a spec cross-check |

### 1.4 Verified facts + sources

- `gpustack/gguf-go` does not exist (GitHub 404). The maintained Go repo is
  `gpustack/gguf-parser-go`: MIT, v0.30.0 latest tag, pushed 2026-12-10 (GitHub API).
  Its `GGUFFile` doc-comment states it lacks tensor data; `file_option.go` has `UseMMap()`;
  `util/osx/file_mmap_unix.go` calls `unix.Mmap(int(f.Fd()), 0, length, unix.PROT_READ, unix.MAP_SHARED)`.
- `abrander/gguf`: MIT, pushed 2026-10-20, no releases/tags. README: "GGUF versions 1, 2 and 3
  can be read. Files are written as version 3. Go 1.27 or later is required." `Data.go`:
  `type Data []byte` — "a slice of a read-only memory mapping of the file… must not be modified,
  and it's invalid after the Reader is closed", plus `Madvise(Advice)`, `Mlock()`, `Munlock()`
  ("only supported on Linux"). `GGML.go` enum verified 0–42.
- Context7: `gguf go` / `gpustack gguf-go` resolves returned only `/infinitensor/gguf` (Rust)
  and GPUStack (Python platform) — **no Go GGUF library is indexed by Context7**. All Go facts
  above are from direct GitHub reads, not Context7.

### 1.5 Primary pick + rejected reasons (GGUF)

**Primary: `github.com/abrander/gguf`** — it is the only candidate that returns zero-copy
tensor `Data` slices backed by mmap *and* exposes `Madvise` (Linux `MADV_*` for page-in/populate
hints, directly useful for streaming quantized weights into the Vulkan/CPU paths), reads
GGUF v1–3, and carries the complete current GGML type enum. Its reader/writer split means
Faust can ignore the writer.

Caveat (§4G): a single-author, untagged library with no fuzz evidence is a thin foundation for
the engine's most security-sensitive parser (§3 "Validation of malformed and unsupported files").
Recommendation: depend on it only behind Faust's own thin validation wrapper (§5), pin by
commit hash, and treat the wrapper — not the library — as the security boundary. If the
maintainer stalls, the wrapper makes swapping to a custom reader cheap.

**Rejected as primary (kept as reference/alternative):** `gpustack/gguf-parser-go` — excellent,
actively maintained (v0.30.0), and its GGML trait table is the most complete found, but it
structurally excludes tensor data (it is a metadata inspector/estimator, including remote-file
chunked probing). Faust needs tensor bytes. Use it for built-in GGUF inspection tooling and
as a cross-check oracle in tests, not as the load path.

**Rejected:** `infinitensor/gguf` (Rust) — wrong language for Faust's pure-Go core; useful only
as a format-spec reference (already captured via Context7).

---

## 2. ONNX: protobuf runtime, Go bindings, opset handling

### 2.1 What Faust needs (PRD §3)

ONNX protobuf parsing, graph import (nodes, initializers, value_info), opset-version handling
(`ModelProto.opset_import`), graph validation, operator-to-kernel mapping onto Faust kernels,
explicit supported-op/opset/type lists. PRD is explicit: *"Do not claim full ONNX compatibility
merely because the protobuf parser can load a model."*

### 2.2 Candidates investigated

| Candidate | Role |
|---|---|
| `google.golang.org/protobuf` (`protocolbuffers/protobuf-go`) | Protobuf runtime — the substrate for any hand-imported ONNX proto |
| `onnx/onnx` (proto schema) | Canonical `onnx.proto`; does the repo ship Go bindings? |
| `AdvancedClimateSystems/gonnx` | Pure-Go ONNX *runtime* (executes graphs) |
| `github.com/yalue/onnxruntime_go` | CGO wrapper over Microsoft ONNX Runtime shared lib |
| `microsoft/onnxruntime` | The C++ runtime itself (not Go) |

### 2.3 Context7 verification (this subsystem *is* well covered)

- `resolve-library-id` for "protobuf Go" → `/protocolbuffers/protobuf-go` (1892 snippets,
  High reputation). Query-docs confirmed: `proto.UnmarshalOptions{DiscardUnknown: true}`,
  `RecursionLimit` (default 10000), `AllowPartial`, and `encoding/protodelim.UnmarshalOptions.MaxSize`
  (default 4 MiB, −1 disables) — directly usable to bound untrusted `.onnx` input size.
- `resolve-library-id` for "onnx.proto Go generated structs" → `/onnx/onnx`. Query-docs returned
  the canonical schema: `ModelProto.ir_version=1`, `graph=7`, `opset_import=8`
  (`OperatorSetIdProto{domain, version}`), `GraphProto.initializer=5`, `sparse_initializer=15`,
  `FunctionProto` fields, and the note that nodes bind to the *highest* version in the imported
  opsets. **The onnx/onnx repo itself ships no Go bindings** (repo root listing verified via
  GitHub: C++/Python/CMake tree; `VERSION_NUMBER` = 1.25.0). Go structs must be generated from
  `onnx.proto` with `protoc-gen-go` or taken from a vendored copy (see gonnx below).
- `resolve-library-id` for "gonnx" returned only ONNX Runtime / Sherpa-ONNX — **gonnx is not
  indexed by Context7**. `yalue/onnxruntime_go` *is* indexed
  (`/websites/pkg_go_dev_github_com_yalue_onnxruntime_go`): query-docs confirmed CGO requirement,
  `ort.SetSharedLibraryPath(...)`, `InitializeEnvironment()`, `NewAdvancedSession` /
  `NewDynamicAdvancedSession` / `NewAdvancedSessionWithONNXData([]byte, …)`, CUDA EP coupling
  to the shared-library build (e.g. ORT 1.23.2 ↔ CUDA 12.x).

### 2.4 Comparison table (§4D fields)

| Field | google.golang.org/protobuf | gonnx (AdvancedClimateSystems) | yalue/onnxruntime_go |
|---|---|---|---|
| Package | `google.golang.org/protobuf` | `github.com/advancedclimatesystems/gonnx` | `github.com/yalue/onnxruntime_go` |
| Language | Go | Go (pure) | Go + CGO → `libonnxruntime` |
| License | BSD-3-Clause | MPL-2.0 (file-level copyleft — flag for commercial distribution review) | MIT; ORT itself MIT |
| Latest release | v1.37.0-rc.1 (latest tag); v1.36.12 latest stable tag verified | v1.1.0 (2024-01-30) | v1.38.0 (latest tag; no GitHub release objects — tags only) |
| Maintenance | Active — pushed 2026-12-09, official protobuf-go repo | Low — pushed 2025-03-30, last release Jan 2024; 85 stars | Active — pushed 2026-10-23, 742 stars |
| Documentation | Context7 `/protocolbuffers/protobuf-go` (1892 snippets) + protobuf.dev | README only; no Context7 entry | Context7 `/websites/pkg_go_dev_github_com_yalue_onnxruntime_go` (586 snippets) + pkg.go.dev |
| ONNX proto structs | Runtime only — Faust must generate/bind `ModelProto` etc. itself from `onnx.proto` (or vendor gonnx's generated file, see below) | **Ships generated Go**: repo contains `onnx/onnx.proto3` + `onnx/onnx.proto3.pb.go` — proof a vendored generated binding is viable | N/A (ORT C API consumes bytes/file) |
| Operator coverage | N/A (parsing only) | Opset 13 target ("Currently, we are implementing ONNX operation set 13" — README). `ops/` dir verified: abs, acos, add, argmax, cast, concat, constant, conv, cos, gemm, gather, gru, lstm, matmul, relu, reshape, rnn, shape, softmax-family, etc. — a **partial** op set; per-op correctness still requires the ONNX backend test suite (README admits skipped tests in `ops_test.go`) | Full ORT coverage (whatever the linked ORT build supports) — but execution is delegated to a native runtime Faust explicitly does not want to wrap (§3 objective: independent runtime) |
| Opset handling | Faust reads `opset_import` itself from the parsed proto | Opsets >13 not covered; model must match implemented ops | ORT handles opsets; Faust gains nothing |
| Performance | Wire parsing only; `MaxSize`/recursion limits available | Pure-Go interpreter over `gorgonia.org/tensor` — not competitive with Faust kernels; **coverage claims ≠ Faust-grade** | Native ORT speed, but CGO boundary + shared-lib deployment burden |
| Safety | `UnmarshalOptions{DiscardUnknown, RecursionLimit}`; protodelim `MaxSize` (default 4 MiB) to cap input | Go memory-safe; MPL-2.0 obligations | CGO → native memory-safety depends entirely on ORT; shared-lib loading path is a supply-chain surface |
| Platform | All Go platforms | Pure Go, all platforms | Windows/Linux/macOS per ORT build; needs matching `.dll/.so/.dylib` per arch |
| CGO | No | No | **Yes — mandatory** (plus external shared library) |
| Limitations | Needs Faust to generate/vendor ONNX Go structs from `onnx.proto` (one-time `protoc-gen-go` step; gonnx's `onnx.proto3.pb.go` is a worked example of the output shape) | Execution engine Faust must not adopt (PRD: build own runtime); opset 13 ceiling; tensor backend is gorgonia, not Faust IR; MPL-2.0 | Contradicts Faust's independent-runtime goal; deployment/licensing/CGO costs for zero Faust kernel reuse |
| Verdict | **Recommended (primary, parsing substrate)** | **Rejected as runtime; useful only as a generated-proto reference** | **Rejected** (see §2.5) |

### 2.5 Primary pick + rejected reasons (ONNX)

**Primary: `google.golang.org/protobuf` + Faust-generated ONNX structs.** Faust generates (or
vendors, then regenerates) Go bindings from the canonical `onnx.proto` in `onnx/onnx`
(current VERSION_NUMBER 1.25.0) using `protoc-gen-go`, parses with
`proto.UnmarshalOptions{DiscardUnknown: true}` into `ModelProto`, then walks
`GraphProto{node, initializer, input, output, value_info}` and `opset_import` itself.
This is the only option consistent with §3: Faust imports the *graph* into its own IR and
executes it with its own kernels. Input-size bounding: use `protodelim`-style `MaxSize`
semantics (Context7-verified API) or pre-check `len(data)` before unmarshal.

**Rejected: gonnx as a runtime** — it is a competing pure-Go *executor* (gorgonia tensors,
opset-13 ceiling, MPL-2.0, last release Jan 2024). Faust needs the frontend, not someone
else's backend. Its vendored `onnx.proto3.pb.go` is, however, concrete evidence that
generated Go bindings from `onnx.proto` build and run — a useful sanity reference when
generating Faust's own.

**Rejected: yalue/onnxruntime_go** — Context7-verified workable wrapper, but it makes Faust a
wrapper around Microsoft's runtime (CGO + per-platform shared library + provider/CUDA version
coupling), which §3/PRD objective ("not simply a Go wrapper around existing inference engines")
forbids as the primary path. Acceptable only as a stopgap/conformance oracle in tests, never
linked into shipped Faust binaries.

---

## 3. Safetensors parsers (Go)

### 3.1 What Faust needs (PRD §3)

Header parsing (8-byte LE length + JSON), `__metadata__`, tensor descriptors
(`dtype`, `shape`, `data_offsets`), dtypes F32/F16/BF16 + integers, mmap zero-copy views,
large files, **sharded** checkpoints with `model.safetensors.index.json` (`weight_map`),
validation, integration with `config.json` adapters.

Format facts (Context7 `/safetensors/safetensors`, README "Format" section — canonical):
8-byte unsigned LE header length `N`; `N` bytes JSON (must begin `{`, may be space-padded);
each tensor: `{"dtype":"F16","shape":[…],"data_offsets":[BEGIN,END]}` with offsets relative
to the byte buffer (i.e. after the header), `END` one-past; `__metadata__` is string→string
only. The Rust `Dtype` enum (Context7, `tensor.rs`) spans BOOL, U8/I8, F8 variants, I16/U16,
F16/BF16, I32/U32, F32, C64, F64, I64/U64, plus sub-byte F4/F6 — Faust must *recognize and
reject-or-handle* the full set explicitly rather than assume F32/F16/BF16 only.
Sharded form (Context7 `metadata_parsing.mdx`): `index.json` = `{metadata:{total_size}, weight_map:{tensor→shardfile}}`, each shard a normal `.safetensors`.

### 3.2 Candidates investigated

| Candidate | Source |
|---|---|
| `github.com/nlpodyssey/safetensors` | GitHub repo + full `safetensors.go`/`tensorview.go` source reads |
| `github.com/reiver/go-safetensors` | GitHub repo + README + file listing |
| `safetensors/safetensors` (Rust) | Context7 `/safetensors/safetensors` — spec reference, not Go |

Context7 `resolve-library-id` for "safetensors Go" returned only the Rust canonical repo —
**no Go Safetensors library is indexed by Context7**. All Go facts below are direct GitHub reads.

### 3.3 Comparison table (§4D fields)

| Field | nlpodyssey/safetensors | reiver/go-safetensors | safetensors/safetensors (Rust, reference) |
|---|---|---|---|
| Package | `github.com/nlpodyssey/safetensors` | `github.com/reiver/go-safetensors` | Rust crate |
| Language | Go | Go | Rust |
| License | BSD-2-Clause | MIT | Apache-2.0 |
| Latest release | none (no tags/releases) | none | Active (not Go) |
| Maintenance | Low — pushed 2025-02-09, 11 stars, no releases. Code quality from source read is high (see below) | Low — pushed 2026-07-10, 0 stars; single-author hobby repo | Active |
| Documentation | pkg.go.dev (implied); godoc-style comments in source; **no Context7 entry** | README + godoc link; no Context7 entry | Context7 `/safetensors/safetensors` (221 snippets) |
| Header JSON parsing | Yes: `ReadMetadata(buffer)` — reads LE u64 length, `json.Unmarshal` into `Metadata`, validates | Yes: `headerbytes.go`/`headerinfo.go`/`headerlengthprefix.go` | Yes (Rust, canonical) |
| Dtype coverage | `dtype.go` present (full list not read line-by-line → exact set `unknown`; `TensorView` carries `DType()` through) | `dtype/` subpackage present (exact set `unknown`) | Full enum incl. F4/F6/F8/C64 (Context7 `tensor.rs`) |
| Offsets / zero-copy | **Yes — exemplary**: `Deserialize(buffer []byte)` slices `buffer[n+8:]` as `data`; `Tensor(name)` returns `TensorView{data: st.data[o0:o1]}` — true zero-copy views over a caller-supplied (e.g. mmap'd) buffer. `Serialize` also provided | Header parsing verified; tensor-data view API **unknown** without deeper source read | Zero-copy lazy loading (Context7 description) |
| Sharded `index.json` | **Not present** in API read (`Deserialize`/`ReadMetadata`/`Serialize` only) → Faust writes the index logic itself (trivial: JSON `weight_map` + per-shard header parse) | **Not verified** (`split.go` exists — purpose unknown) | Sharded parsing documented (Context7 `metadata_parsing.mdx`) |
| mmap | Caller supplies the buffer — composes with any mmap (§4) | unknown | Rust-side |
| Validation | **Strong (source-verified)**: `maxHeaderSize = 100_000_000` cap; checks `bufferLen < 8`, `stop > bufferLen`, `metadata.validate()`, and exact end-of-buffer equality (`bufferEnd+8+n != bufferLen` → error) | Duplicate-key handling noted in README ("Not all parsers may respect this" re spec); validation depth `unknown` | Canonical validation |
| Safety | Pure Go, stdlib `encoding/binary`+`encoding/json`; slices bounded by validation before use | Pure Go (assumed; not fully read) | Rust |
| Platform | All Go platforms (pure Go) | All Go platforms (pure Go) | Cross-platform |
| CGO | No | No | N/A |
| Limitations | Single-file only (no index.json); dormant since Feb 2025; no releases (pin by commit); `Serialize` surface Faust doesn't need; exact dtype-set breadth `unknown` | Dormant-quality signals: 0 stars, thin README (mostly restates the spec), API/view semantics unverified; split-file support unclear | Not Go |
| Verdict | **Alternative (acceptable with wrapper)** — best validation posture of any Go candidate read | **Rejected** — insufficiently verified API surface for a load-critical path | Spec reference only |

### 3.4 Verified facts + sources

- `nlpodyssey/safetensors` (`safetensors.go`, read in full above): `const maxHeaderSize = 100_000_000`;
  `ReadMetadata` enforces header-too-small / too-large / invalid-length, JSON unmarshal,
  `metadata.validate()`, and exact buffer-end match. `Deserialize` returns zero-copy
  `TensorView`s over `buffer[n+8:]`. BSD-2-Clause, pushed 2025-02-09, no tags.
- `reiver/go-safetensors`: MIT, pushed 2026-07-10, 0 stars, no tags. Files:
  `dtype/`, `kind/`, `headerbytes.go`, `headerinfo.go`, `split.go`, `errors.go`. README
  largely quotes the canonical format spec.
- Context7 (`/safetensors/safetensors` queries "header JSON format…", "Dtype enum…"):
  canonical layout, dtype enum + bit widths, sharded `index.json` shape — all captured in §3.1.
  **No Go library was returned by Context7 for this subsystem.**

### 3.5 Primary pick + rejected reasons (Safetensors)

**Primary: custom Faust reader (§5), with `nlpodyssey/safetensors` as the validation model.**
Rationale: the format is genuinely tiny (LE length + JSON + offsets — ~200 lines of stdlib
Go), Faust additionally needs things no candidate provides: sharded `index.json` resolution,
dtype→Faust-dtype mapping with explicit reject-list (F4/F6/C64/F8 variants), offset/overlap/
size validation against shape×dtype, and mmap-backed zero-copy views tied to Faust tensor
lifetimes. The one serious Go candidate (nlpodyssey) is dormant (Feb 2025), untagged, and
single-file-only; adopting it still leaves Faust writing the sharding + dtype-mapping layer,
at which point owning the whole 200-line reader behind the same validation discipline
(header cap, exact-end check, per-tensor `offset+size ≤ len` with overflow checks) is strictly
safer and removes a dormant dependency. nlpodyssey's source is the behavioral reference
(and a candidate for vendoring a *subset* if Faust later wants `Serialize` for tests).

**Rejected:** `reiver/go-safetensors` — API/view semantics unverified after inspection of
repo structure; 0-star single-author repo with no evidence of mmap/shard support. **Rejected
for Go use:** canonical Rust crate (spec reference only).

---

## 4. Memory mapping (Go)

### 4.1 What Faust needs (PRD §3/§4)

Read-only mmap of multi-GB model files on Windows/Linux/macOS, amd64+arm64; zero-copy tensor
views; page-advice (`madvise`: `MADV_RANDOM`/`WILLNEED`/populating weights at load);
long mappings that outlive the `*os.File`; closable, finalizer-safe lifetimes.

### 4.2 Candidates investigated

Context7 `resolve-library-id` for "mmap-go … golang.org/x/exp/mmap edsrzf" returned only
`/golang/go` — **neither mmap library is indexed by Context7**. Verified directly on GitHub.

| Candidate | Source |
|---|---|
| `golang.org/x/exp/mmap` (in `golang/exp` repo) | `mmap/mmap_unix.go`, `mmap_windows.go`, `mmap_other.go` source reads |
| `github.com/edsrzf/mmap-go` | `mmap.go` source read + README + file listing |

### 4.3 Comparison table (§4D fields)

| Field | golang.org/x/exp/mmap | edsrzf/mmap-go |
|---|---|---|
| Package | `golang.org/x/exp/mmap` | `github.com/edsrzf/mmap-go` |
| Language | Go | Go |
| License | BSD-3-Clause (Go Authors) | BSD-3-Clause |
| Latest release | No releases (x/exp is rolling); pushed 2026-12-06 | v1.2.0 (latest tag) |
| Maintenance | Repo active, but the `mmap` package itself is **old and explicitly experimental**: x/exp README warns packages "may one day be promoted… may be modified arbitrarily or even disappear altogether", no Go 1 compatibility promise. Package untouched in substance since ~2015 (copyright headers) | Moderate — pushed 2024-12-12, 1118 stars, tagged v1.2.0; CI on Linux/macOS/Windows |
| Documentation | pkg.go.dev godoc; no Context7 entry | README + pkg.go.dev; no Context7 entry |
| API | `ReaderAt` struct: `Open(filename)`, `Close()`, `Len() int`, `At(i) byte`, `ReadAt(p, off)` — **`io.ReaderAt` only; the mapped bytes are NOT exposed as a slice** on any platform file read | `type MMap []byte`; `Map(f *os.File, prot, flags)`, `MapRegion(f, length, prot, flags, offset)` → returns the mapped region **as a `[]byte`** (slice of the mapping); flags `RDONLY/RDWR/COPY/EXEC/ANON` (verified in `mmap.go`) |
| Zero-copy tensor views | **No** — must `ReadAt` into caller buffers (a copy per tensor). The `data []byte` field is private; `At` returns single bytes | **Yes** — `MMap` *is* the `[]byte`; `data[off:off+n]` sub-slices are zero-copy tensor views (this is exactly what `abrander/gguf`'s `Data` and nlpodyssey's `Deserialize(buffer)` consume) |
| madvise/advice | None exposed | None exposed (README: "Related functions such as `mprotect` and `mincore` aren't included"). Faust adds its own Linux `madvise` via `golang.org/x/sys/unix` (see §4.4) |
| Safety | Finalizer releases the mapping (`runtime.SetFinalizer` in unix/windows files, source-verified); `Close` concurrent with reads documented unsafe; `mmap_other.go` falls back to plain `os.File.ReadAt` on unsupported platforms — **silently not mmap**, still correct | Finalizer-based cleanup (standard for this lib; verified pattern in source family — exact finalizer lines `unknown` from the partial read); explicit `Unmap` expected; documented caveats: fork inheritance, file timestamps, oversize length grows file, concurrent-modification inconsistency |
| Platform | Linux + Darwin (`mmap_unix.go`, `syscall.Mmap`), Windows (`UnmapViewOfFile` + `unsafe.Pointer(&data[0])`), other→plain-file fallback | Linux/macOS/Windows tested in CI (README); compiles for Plan 9/Wasm returning errors (`mmap_plan9.go`, `mmap_wasm.go` present) |
| CGO | No | No |
| Limitations | `ReaderAt`-only API defeats zero-copy (Faust's core §3 requirement); experimental/no-compat-promise status; ancient | Dormant-ish (Dec 2024); no madvise; partial-mapping API (`MapRegion`) Faust may not need; `int` length (32-bit `int` overflow on huge files — Faust must bounds-check `len` itself) |
| Verdict | **Rejected as primary** | **Recommended primary** |

### 4.4 Verified facts + sources

- `x/exp/mmap`: `mmap_unix.go` (`//go:build linux || darwin`) — `ReaderAt{data []byte}`,
  `syscall.Munmap`, finalizer. `mmap_windows.go` — `syscall.UnmapViewOfFile(uintptr(unsafe.Pointer(&data[0])))`.
  `mmap_other.go` (`!linux && !windows && !darwin`) — wraps `*os.File`, `ReadAt` passthrough.
  No exported slice, no madvise. x/exp README incompatibility warning quoted in table.
- `edsrzf/mmap-go`: `type MMap []byte`; `Map`/`MapRegion` signatures and flag constants
  (`RDONLY=0, RDWR=1<<iota, COPY, EXEC, ANON`) read directly from `mmap.go`. README:
  "tested using GitHub Actions on Linux, macOS, and Windows"; no `mprotect`/`mincore`.
- `abrander/gguf` already demonstrates the composition Faust wants: own `syscall.Mmap`
  (unix) + `Data.Madvise` on Linux (`Data.go`, `mmap_unix.go` read above). Faust's mmap layer
  (§5) will mirror this: edsrzf for the mapping itself, `golang.org/x/sys/unix.Madvise`
  (Linux) for population hints, `ErrUnsupported`-style graceful degradation elsewhere.

### 4.5 Primary pick + rejected reasons (mmap)

**Primary: `github.com/edsrzf/mmap-go` (v1.2.0)** — the only candidate that hands Faust a
`[]byte` over the mapping, which is the entire point of zero-copy tensor views in §3.
BSD-3-Clause, CI-tested on all three target OSes, no CGO. Faust wraps it with: size checks
(file fits in `int`), madvise-on-Linux helper, and explicit `Unmap` ownership tied to model
lifetime (never rely on the finalizer for correctness).

**Rejected: `golang.org/x/exp/mmap`** — its `io.ReaderAt`-only surface forces a copy per
tensor read, defeating §3's "zero-copy tensor views where possible"; additionally its
experimental, no-compatibility-promise status (x/exp README) makes it a poor foundation for
a multi-year engine. It remains a fine fallback reference for the Windows
`UnmapViewOfFile` pattern.

---

## 5. Tokenizers

### 5.1 What Faust needs (PRD §3/§6)

LLM tokenization for Llama/Qwen/Mistral/Gemma-class models: HF `tokenizer.json` (fast
tokenizers format: BPE/WordPiece/Unigram models + normalizer/pretokenizer/post-processor
pipelines), SentencePiece `.model` (protobuf; Unigram for T5/LLaMA-1/2-class BPE,
byte-fallback), GGUF-embedded tokenizer metadata (`tokenizer.ggml.*` KVs in GGUF files),
OpenAI-style BPE for counting. Pure-Go/no-CGO strongly preferred for the core binary.

### 5.2 Context7 verification

- `resolve-library-id` "tiktoken-go" → `/pkoukk/tiktoken-go` (150 snippets, High, 89.2) and
  `/tiktoken-go/tokenizer` (161 snippets, Medium, 76.5). Query-docs on `/pkoukk/tiktoken-go`
  confirmed: `GetEncoding(name)` for `o200k_base|cl100k_base|p50k_base|p50k_edit|r50k_base`,
  `Encode(text, allowedSpecial, disallowedSpecial) []int`, `Decode([]int) string`, global
  encoding cache, **dictionary download at runtime** unless `SetBpeLoader` offline loader is
  installed (README example in Context7 output shows `tiktoken_loader.NewOfflineLoader()`).
- **No SentencePiece or HF-`tokenizer.json` Go library is indexed by Context7.** Verified on GitHub:
  `daulet/tokenizers`, `sugarme/tokenizer`, `eliben/go-sentencepiece`, `tiktoken-go/tokenizer`.

### 5.3 Comparison table (§4D fields)

| Field | daulet/tokenizers | sugarme/tokenizer | eliben/go-sentencepiece | pkoukk/tiktoken-go | tiktoken-go/tokenizer |
|---|---|---|---|---|---|
| Package | `github.com/daulet/tokenizers` | `github.com/sugarme/tokenizer` | `github.com/eliben/go-sentencepiece` | `github.com/pkoukk/tiktoken-go` | `github.com/tiktoken-go/tokenizer` |
| Language | Go bindings → Rust HF `tokenizers` | Pure Go | Pure Go | Pure Go | Pure Go |
| License | MIT (binding); Rust lib Apache-2.0/MIT dual (HF tokenizers crate — verify at adoption; `unknown` from this read) | Apache-2.0 | Apache-2.0 | MIT | MIT |
| Latest release | v1.27.0 (2026-03-30) | none (no tags) | none seen (no tags verified) | v0.1.8 | v0.10.0 |
| Maintenance | Active — pushed 2026-03-30, 228 stars | Active-ish — pushed 2026-05-26, 341 stars, but part of a larger unfinished ecosystem (gotch etc.) | Active — pushed 2026-11-13, 51 stars | Active — pushed 2026-05-12, 960 stars | Active — pushed 2026-10-21, 464 stars |
| HF `tokenizer.json` | **Yes — full**: `FromFile(path)`, `FromPretrained(id)`, `Encode/EncodeErr/EncodeWithOptionsErr`, `Decode/DecodeErr`, options (type-ids, attention mask, offsets, special tokens) — README-verified. This is the reference Rust implementation behind the format | Partial: normalizer/pretokenizer/post-processor modules; BPE/WordPiece/WordLevel models; `pretrained` loader downloads `tokenizer.json`. **Training-oriented API** (train from scratch, fine-tune) — broader/nastier surface than inference needs | No (SentencePiece only) | No (OpenAI BPE only) | No (OpenAI BPE only) |
| SentencePiece `.model` | Via HF tokenizers Rust (Unigram model support) — indirect | No (claims BPE/WordPiece/WordLevel only in README feature list) | **Yes — pure-Go BPE SentencePiece**, scope: **Gemma/Gemini tokenizer only** ("only implements BPE tokenization since this is what Gemma uses"); vendored `internal/model/sentencepiece_model.proto` + generated `.pb.go`; extensively tested vs Python sentencepiece (`system_test.go`) | No | No |
| OpenAI tiktoken encodings | Via Rust tiktoken support (unverified in detail) | No | No | **Yes**: `o200k_base, cl100k_base, p50k_base, p50k_edit, r50k_base` (Context7-verified); network download of vocab unless offline loader set | **Yes**: same five encodings, vocabs **embedded** (~4 MB maps compiled in); README TODO admits: "❌ handle special tokens", "❌ gpt-2 model" |
| CGO | **Yes — mandatory**: prebuilt `libtokenizers.a` per OS/arch (darwin/linux arm64+x86_64 listed in README) linked via `CGO_LDFLAGS`; or build Rust side yourself. **Breaks pure-Go static binaries** | No | No (protobuf via generated Go) | No | No |
| Binary size | + native lib | Normal | Normal | Normal (ranks downloaded/cached at runtime) | +~4 MB embedded vocabs |
| GGUF-embedded tokenizer | No (file/pretrained only) | No | No | No | No — **none of the five handle `tokenizer.ggml.tokens` KVs**; Faust must implement GGUF-tokenizer support itself regardless (§5.4) |
| Safety | Native Rust via CGO boundary; malformed `tokenizer.json` handled by Rust lib | Pure Go; training APIs widen attack surface | Pure Go; `.model` is protobuf — parse with §2 limits | Runtime HTTP download of BPE ranks = supply-chain + offline-hostile unless offline loader configured | Pure Go; embedded vocabs avoid network |
| Platform | Prebuilt libs: darwin/linux × {arm64, x86_64}, linux s390x/ppc64le. **Windows prebuild: `unknown`** (not in README list read) | All Go platforms | All Go platforms | All Go platforms | All Go platforms |
| Verdict | **Alternative (CGO-isolated only)** | **Rejected** | **Alternative for Gemma-class SentencePiece** | **Recommended for OpenAI-BPE counting** | **Alternative** (embedded vocabs; special-token gaps) |

### 5.4 Primary pick + rejected reasons (tokenizers)

No single library covers Faust's tokenizer surface; the honest architecture is layered:

- **HF `tokenizer.json` (primary): custom Faust pure-Go reader** (§5-custom below is small —
  the format is JSON with `model`/`normalizer`/`pre_tokenizer`/`post_processor` sections) —
  *or* `daulet/tokenizers` behind a build-tag-isolated CGO package if feature parity with the
  Rust reference proves necessary. Default decision: **custom reader**, because (a) daulet
  forces CGO + a per-platform native lib into binaries Faust wants static/pure-Go, (b) Windows
  prebuild availability is unverified, and (c) inference needs only encode/decode with the
  model's own pipeline, not training. daulet is the conformance oracle for tests.
- **OpenAI BPE counting (primary): `pkoukk/tiktoken-go`** (Context7-verified) with the
  offline BPE loader configured from vendored rank files — never a runtime network fetch in
  the shipped engine. `tiktoken-go/tokenizer` is the fallback if embedding the vocabs is
  preferable to managing loader files (accepting its special-token gaps).
- **SentencePiece (LLM BPE models): custom Faust reader over the `.model` protobuf** (parse
  with `google.golang.org/protobuf`, §2) implementing BPE encode/decode; `eliben/go-sentencepiece`
  adopted only if Gemma-tokenizer parity is needed on day one (it is Gemma-scoped:
  "only implements BPE… ready to use for encoding with the Gemma tokenizer"). Unigram
  (T5-style) support: **no pure-Go candidate verified** → custom implementation or daulet-CGO.
- **GGUF-embedded tokenizers: custom** — no candidate reads `tokenizer.ggml.*` KVs; Faust
  builds BPE/Unigram from GGUF metadata directly (tokens, scores, merges, types,
  `tokenizer.ggml.model`, BOS/EOS/unk ids, `add_bos_token`, byte-fallback flag). This is
  mandatory work regardless of library choice.

**Rejected:** `sugarme/tokenizer` (training-centric API, unverified inference-path parity with
HF fast tokenizers, tied to the unfinished gotch/transformer ecosystem); `tiktoken-go/tokenizer`
as primary (README-admitted missing special-token handling — unacceptable for chat-template
correctness; acceptable as fallback).

---

## 6. HF `config.json`

**No library needed — Go stdlib `encoding/json` suffices.** Verified reasoning:

- `config.json` is a plain JSON object with architecture-specific keys
  (`architectures`, `model_type`, `hidden_size`, `num_hidden_layers`, `num_attention_heads`,
  `vocab_size`, `max_position_embeddings`, rope settings, quantization_config, …). The schema
  varies per architecture family; there is no single Go struct that fits Llama/Qwen/Mistral/
  Gemma uniformly.
- Faust pattern: decode into `map[string]json.RawMessage` (or a struct with
  `DisallowUnknownFields` *off*), extract the fields the target architecture adapter needs
  with explicit presence/type checks, and error loudly on missing/invalid values. This is
  also the fuzz-friendliest approach (unknown/malformed keys → adapter error, never panic).
- Context7 was not needed for this item and none is claimed: stdlib `encoding/json` is
  stable, documented, and sufficient. Any library wrapping HF configs would freeze one
  architecture's schema — rejected on principle under §4F hierarchy rule 1 (stdlib first).

related: `generation_config.json` and `special_tokens_map.json` follow the same rule if
Faust consumes them.

---

## 7. Custom Faust components (§4G justification)

Per §4G, each custom component documents: missing functionality, why candidates are
unsuitable, API sketch, and fuzz/validation plan.

### 7.1 `internal/format/safetensors` — custom Safetensors reader (+ sharding)

**Missing functionality:** sharded `index.json` resolution (no Go candidate provides it);
dtype→Faust-dtype mapping with explicit reject set; validation that header offsets match
`len(shape) × dtypeSize(shape)` with u64 overflow checks and non-overlap; views bound to
mmap lifetime.

**Why candidates unsuitable:** nlpodyssey (best Go candidate) is dormant since 2025-02-09,
untagged, single-file only; reiver's view API is unverified. Owning ~200 lines of stdlib
parsing removes a dormant dependency and lets Faust enforce its own invariants.

**API sketch**
```go
package safetensors

// Open parses a single .safetensors file over an mmap'd buffer (caller-owned lifetime).
func Open(data []byte) (*File, error)
// OpenIndex parses model.safetensors.index.json + per-shard headers.
func OpenIndex(indexJSON []byte, shards map[string][]byte) (*File, error)
// (OpenSharded variant takes a path-opening func for lazy shard access.)

type TensorInfo struct {
    Name   string
    DType  DType        // Faust dtype enum; unknown wire dtype => error at Open
    Shape  []uint64     // row-major, as stored
    Offset uint64       // relative to data start (8 + headerLen)
    Bytes  uint64       // validated == elements(shape) * size(dtype)
}
func (f *File) Tensor(name string) (TensorInfo, []byte, bool) // zero-copy slice
func (f *File) Metadata() map[string]string                  // __metadata__
```

**Validation rules (fail-fast at Open):** file ≥ 8 bytes; headerLen ≤ 100 MiB cap (adopted
from nlpodyssey's verified constant) and `8+headerLen ≤ len(data)`; header JSON must start
with `{`; `__metadata__` values strings only; each tensor: `END ≥ BEGIN`, `END ≤ len(data)`,
`END−BEGIN == ∏shape × dtypeSize` (overflow-checked u64 mul), dtype in supported set
(F32/F16/BF16/F64/I64/I32/I16/I8/U8/BOOL accepted as data; F4/F6/F8/C64 → error
"unsupported dtype" unless a future adapter registers them); no overlapping ranges
(Interval-check); duplicate keys rejected (via `json.Decoder` token scan or map-key count).

**Fuzz plan:** `go test -fuzz` harness over `Open` with mutated real headers + random bytes;
seed corpus includes valid headers with single-field corruptions; assert no panic, no OOB
slice, error or clean parse only. ASan/race in CI (`-race`). Cross-check tensor bytes against
Python `safetensors` on a fixture set in integration tests.

### 7.2 `internal/format/ggufx` — validation wrapper over `abrander/gguf`

**Missing functionality:** engine-grade validation (count caps, offset overflow, alignment
padding consistency, split-file completeness, architecture sanity) that no library exposes;
GGUF→Faust-IR tensor mapping; madvise policy application.

**Why not fully custom:** `abrander/gguf` already provides correct v1–3 parsing, mmap-backed
`Data`, Linux `Madvise`, writer (unused by Faust), and the full current GGML enum including
`MXFP4/NVFP4`. Rewriting it buys nothing; wrapping it buys the security boundary. Full-custom
remains the documented fallback if upstream stalls (wrapper API is the swap point).

**API sketch**
```go
package ggufx

type Limits struct { MaxTensors, MaxMetadata, MaxNameLen int /* defaults enforced */ }
func Open(path string, lim Limits) (*Model, error)      // mmap via abrander; validates
func (m *Model) Arch() string                            // general.architecture
func (m *Model) Meta(key string) (any, bool)
func (m *Model) Tensors() []Tensor                       // Faust IR tensors (GGMLType→DType map)
func (m *Model) Advise(advice gguf.Advice) error         // Linux MADV_*; no-op elsewhere
func (m *Model) Close() error
```

**Validation:** enforce caps before trusting counts (tensor_count/metadata_kv_count from
header vs actual bytes consumed), each tensor `offset+size ≤ fileLen` overflow-checked,
`general.alignment` sanity (power of two, ≤ 64 KiB), unknown GGML type → error,
architecture string non-empty. GPustack parser used in tests as an independent oracle
(compare tensor tables on fixture files).

**Fuzz plan:** fuzz `Open` over truncated/mutated GGUF fixtures (all versions, split files);
assert validation-or-error, never panic/OOB; `go vet` + race in CI.

### 7.3 `internal/tokenizer` components

**(a) HF `tokenizer.json` reader (custom, pure Go).** Missing functionality: no pure-Go
candidate offers inference-grade parity with the Rust fast-tokenizers pipeline (normalizer →
pre-tokenizer → model(BPE/WordPiece/Unigram) → post-processor) without CGO.
`daulet/tokenizers` rejected as primary (mandatory CGO + `libtokenizers.a` per platform,
Windows prebuild unverified). Faust implements the inference subset (encode/decode +
offsets/attention-mask/type-ids as needed), defaulting to an error on unsupported
model/normalizer types rather than silent divergence. Oracle: `daulet/tokenizers` in tests
(same inputs → identical ids on a fixture corpus); CGO-isolated fallback package available
behind a build tag if parity gaps prove costly.

**(b) SentencePiece `.model` BPE reader (custom over protobuf).** Parse with
`google.golang.org/protobuf` (§2 substrate; `MaxSize` bound). Implements BPE-model
encode/decode with byte-fallback; Unigram → explicit error until implemented (no verified
pure-Go Unigram candidate). `eliben/go-sentencepiece` (Gemma-scoped, tested vs Python) is
the behavioral reference and may be depended on narrowly for Gemma-family models.

**(c) GGUF tokenizer builder (custom, mandatory).** Builds a BPE (or Unigram) tokenizer from
`tokenizer.ggml.*` metadata KVs (model kind, tokens, scores, merges, token types, BOS/EOS/
unk/pad ids, byte-fallback, `add_bos_token`). No candidate implements this; it is core LLM
functionality (§6) and must be Faust-owned. Fuzz the KV→vocab construction (mismatched
array lengths, dup tokens, out-of-range ids).

**(d) OpenAI BPE counting via `pkoukk/tiktoken-go`** (Context7-verified) with
`SetBpeLoader` offline loader pointed at vendored rank files; runtime network fetch disabled
in shipped builds.

### 7.4 `internal/mmapx` — mmap wrapper (thin, over `edsrzf/mmap-go`)

Adds over the library: `len ≤ maxInt` file-size guard, Linux `madvise` helper
(`golang.org/x/sys/unix.Madvise` — `MADV_RANDOM` for streaming weights, `MADV_WILLNEED`/
populating at load), explicit `Close`/`Unmap` ownership (no finalizer reliance), and
`ErrUnsupported` degradation to `os.File` reads on exotic platforms (mirroring
`abrander/gguf`'s `ErrUnsupported` pattern and `x/exp/mmap`'s `mmap_other.go` fallback).
Fuzz: trivial surface; integration-test on all three OSes in CI.

### 7.5 ONNX Go bindings (generated, Faust-owned)

Generate from canonical `onnx.proto` (`onnx/onnx`, VERSION_NUMBER 1.25.0 — re-pin at
adoption) with `protoc-gen-go`; vendor the generated file under
`internal/onnx/proto/` with the generation command recorded. `gonnx`'s vendored
`onnx.proto3.pb.go` proves the shape; Faust regenerates rather than copying (MPL-2.0).
Parsing: `google.golang.org/protobuf` with `UnmarshalOptions{DiscardUnknown: true}` and a
framework-level size cap before unmarshal; then Faust validates `ir_version`/opset support
and maps nodes to its IR — unsupported ops/opsets error explicitly (§3 honesty rule).

---

## 8. Security notes

- **Malformed files (GGUF/Safetensors/ONNX/tokenizer protobuf) are untrusted input.** Every
  parser must: cap header/metadata sizes *before* allocation (Safetensors: 100 MiB header cap,
  adopted from nlpodyssey's verified implementation; GGUF: count caps + total-bytes caps;
  ONNX: `MaxSize`-style bound + `RecursionLimit`); overflow-check every `offset+size` and
  `∏dims × elemSize` computation in u64 before slicing; validate offsets against the real
  buffer/file length; reject overlapping tensor ranges (Safetensors) and duplicate names.
  Go slice indexing panics are *better* than C buffer overflows, but a panicking parser is
  still a DoS — validation must precede every slice, and all parsers get fuzz harnesses (§7).
- **Pickle prohibition (PRD §3, absolute):** Faust must **never** load PyTorch `.pt`/`.bin`
  (pickle) checkpoints in-process. Convert offline with a separate tool (e.g. Python →
  Safetensors/GGUF) and reject pickle magic bytes at the format-sniffing layer. Safetensors
  itself exists precisely to kill pickle RCE; the GGUF/ONNX/Safetensors paths here never
  execute model-supplied code.
- **ONNX-specific:** nodes/operators are data, not code — but dynamic shapes and huge
  initializers can OOM the host; enforce initializer/total-size budgets during import and
  reject graphs whose opset/ir_version Faust does not support (explicit errors, no silent
  partial execution). External-data (`TensorProto.data_location=EXTERNAL`) paths must be
  resolved only inside the model directory (no `../` traversal).
- **mmap lifetime:** tensor `[]byte` views are invalid after unmap. Faust ties tensor
  lifetimes to the model handle (as `abrander/gguf` does: "invalid after the Reader is
  closed") and never hands raw mapped slices past `Close`. On Linux use `MADV_*` hints only;
  never `MAP_SHARED` writable mappings for weights.
- **Tokenizer inputs:** `tokenizer.json`/`.model` are attacker-controlled JSON/protobuf —
  apply the same size caps; BPE merge loops must be bounded (iteration caps proportional to
  input length) to prevent CPU-exhaustion on pathological merges.
- **Supply chain:** no runtime network fetches (pkoukk offline loader mandatory); pin all
  adopted deps by version/commit (`abrander/gguf`, `nlpodyssey` if vendored, edsrzf v1.2.0,
  protobuf v1.36.x); CGO (daulet/ORT) is quarantined behind build tags and never linked by
  default.

---

## 9. Decision summary

| Subsystem | Primary | Alternative / oracle | Rejected (key reason) |
|---|---|---|---|
| GGUF | `abrander/gguf` behind Faust validation wrapper (§7.2) | `gpustack/gguf-parser-go` (metadata oracle/tooling) | Rust `infinitensor/gguf` (wrong language) |
| ONNX | `google.golang.org/protobuf` + Faust-generated `onnx.proto` bindings (§7.5) | gonnx generated-proto reference | gonnx runtime (opset-13, MPL, gorgonia); `yalue/onnxruntime_go` (CGO wrapper vs independent runtime) |
| Safetensors | **Custom Faust reader** (§7.1) | `nlpodyssey/safetensors` validation model | `reiver/go-safetensors` (unverified API); Rust crate (spec only) |
| mmap | `edsrzf/mmap-go` v1.2.0 behind `mmapx` wrapper (§7.4) | — | `golang.org/x/exp/mmap` (`ReaderAt`-only, no zero-copy slice; experimental status) |
| Tokenizers | Custom HF/SP/GGUF readers (§7.3) + `pkoukk/tiktoken-go` (offline loader) for OpenAI BPE | `daulet/tokenizers` (CGO-isolated fallback/oracle); `eliben/go-sentencepiece` (Gemma) | `sugarme/tokenizer` (training-centric); `tiktoken-go/tokenizer` as primary (special-token gaps) |
| `config.json` | Stdlib `encoding/json` (§6) | — | Any schema-freezing config library |

### Sources & verification log

- Context7 (actually called): resolves — `gguf go`→`/infinitensor/gguf` (Rust, no Go lib);
  `protobuf Go`→`/protocolbuffers/protobuf-go`; `gonnx`→ORT/Sherpa only;
  `safetensors Go`→`/safetensors/safetensors` (Rust); `mmap-go`→`/golang/go` only;
  `tiktoken-go`→`/pkoukk/tiktoken-go` + `/tiktoken-go/tokenizer`;
  `gpustack gguf-go`→GPUStack platform (no Go lib);
  `onnx.proto Go`→`/onnx/onnx` + `/websites/pkg_go_dev_github_com_yalue_onnxruntime_go`.
  Queries — protobuf `UnmarshalOptions/MaxSize`; tiktoken `GetEncoding/Decode`;
  safetensors header format + Dtype enum; infinitensor GGUF header/tensor-meta;
  onnx `ModelProto/GraphProto` schema; yalue ORT Go wrapper API/CGO requirements.
- GitHub (via `gh api`, repo metadata + releases/tags + README/source reads):
  `gpustack/gguf-parser-go` (MIT, v0.30.0), `abrander/gguf` (MIT, no tags),
  `nlpodyssey/safetensors` (BSD-2, `safetensors.go` read), `reiver/go-safetensors` (MIT),
  `AdvancedClimateSystems/gonnx` (MPL-2.0, v1.1.0, `onnx.proto3.pb.go` + ops listing),
  `yalue/onnxruntime_go` (MIT, tag v1.38.0), `protocolbuffers/protobuf-go` (BSD-3, tags to v1.37.0-rc.1),
  `onnx/onnx` (Apache-2.0, VERSION_NUMBER 1.25.0, no Go bindings),
  `edsrzf/mmap-go` (BSD-3, v1.2.0, `mmap.go` read), `golang/exp` `mmap/{unix,windows,other}` reads,
  `daulet/tokenizers` (MIT, v1.27.0, prebuilt-lib list), `sugarme/tokenizer` (Apache-2.0),
  `eliben/go-sentencepiece` (Apache-2.0, Gemma-scoped), `pkoukk/tiktoken-go` (MIT, v0.1.8),
  `tiktoken-go/tokenizer` (MIT, v0.10.0), `ggml-org/ggml` (GGUF spec).
  `gpustack/gguf-go` → 404 (does not exist); correct repo is `gpustack/gguf-parser-go`.
- Fields left `unknown`: exact dtype-set breadth of reiver/nlpodyssey; abrander Windows-mmap
  quality; daulet Windows prebuild + Rust-lib license dual; fuzz-target presence in gguf libs;
  amd64/arm64 test matrices. No benchmarks were found or are claimed for any candidate (`unknown`).
