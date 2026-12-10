# Faust — High-Performance Go Inference Engine

Design a comprehensive technical architecture and implementation roadmap for **Faust**, a next-generation, high-performance AI inference engine written primarily in Go.

## Project Identity

- **Project name:** Faust
- **Full name:** Faust Inference Engine
- **Primary language:** Go (targeting Go 1.27.1 or higher).
- **Primary GPU backend:** Vulkan.
- **Primary objective:** Build an independent inference engine from scratch that aims to match or surpass the performance of llama.cpp on selected workloads while providing a modular, extensible architecture.
- **Supported model ecosystems:** GGUF, ONNX, Safetensors, and other widely used model and weight formats.

Faust should not simply be a Go wrapper around existing inference engines. The objective is to develop an independent execution runtime, tensor engine, memory manager, kernel system, and hardware abstraction layer.

The architecture should prioritize performance, memory efficiency, portability, extensibility, and memory safety without sacrificing the low-level optimizations required for state-of-the-art inference.

# 1. Performance and Optimization

### Go SIMD and CPU Optimization

Leverage Go's experimental SIMD capabilities, including:

- `simd`
- `simd/archsimd`

Use hardware-level vectorization to accelerate performance-critical operations, targeting near-assembly performance without requiring handwritten assembly wherever possible.

Requirements:

- Investigate the capabilities and limitations of the available Go SIMD APIs.
- Implement portable SIMD kernels where possible.
- Use architecture-specific SIMD implementations when they provide measurable improvements.
- Support CPU architectures such as AMD64 and ARM64.
- Provide scalar fallback implementations for unsupported architectures.
- Implement runtime CPU feature detection and optimized kernel dispatch.
- Avoid assuming that every CPU supports the same SIMD instruction sets.
- Evaluate Go assembly only when SIMD APIs cannot deliver sufficient performance.

Prioritize SIMD optimization for:

- Matrix multiplication (MatMul).
- Matrix-vector multiplication (MatVec).
- Quantized dot products.
- Attention mechanisms.
- RMSNorm and LayerNorm.
- Softmax.
- RoPE.
- SiLU and GELU.
- Quantization and dequantization.
- Convolution operations.
- Other frequently executed tensor operations.

### Quantization Optimization

Implement a dedicated quantization subsystem supporting common inference formats.

Prioritize:

- F32 and F16.
- BF16 where supported.
- Q8_0.
- Q4_0 and Q4_1.
- Q5_0 and Q5_1.
- Q4_K, Q5_K and Q6_K.
- Additional GGUF quantization formats, including IQ variants, through an extensible registry.

Implement specialized quantized kernels that operate directly on compressed weight representations rather than unnecessarily converting entire tensors into F32 before computation.

Investigate fused dequantization and multiplication, block-based processing, cache-aware execution, and quantization-aware memory layouts.

### Memory Allocation and Garbage Collection

Implement highly optimized custom memory allocation strategies that provide fine-grained control comparable to low-level inference runtimes such as llama.cpp.

The objective is to minimize Go GC interference during critical inference paths.

Investigate and implement:

- Custom arena allocators.
- Tensor memory pools.
- Memory-mapped model storage.
- Reusable intermediate tensor buffers.
- Per-session memory management.
- Dedicated scratch memory for CPU workers.
- Cache-aligned allocations.
- Explicit memory ownership and lifetime management.
- Memory reuse and allocation planning.
- GPU memory allocation and buffer pooling.

Propose methods to reduce or control standard Go GC overhead during inference.

Evaluate whether carefully configured GC policies or dedicated worker processes with controlled GC behavior are appropriate.

Do not assume that Go provides a per-goroutine GC disable mechanism. Ensure that any proposed approach remains safe under memory pressure and does not create unbounded memory growth.

### Low-Level FFI and Native Integration

Investigate Foreign Function Interface approaches for integrating small, critical C or assembly kernels.

Evaluate:

- CGO.
- Purego.
- Go assembly.
- Native C libraries.
- Architecture-specific assembly.
- Direct system APIs where appropriate.

The objective is to minimize unnecessary language-boundary overhead while retaining access to low-level hardware functionality.

Do not assume FFI automatically eliminates CGO overhead. Benchmark transition costs and native execution costs before selecting an integration strategy.

Keep native integrations isolated behind internal interfaces so the majority of Faust remains implemented in Go.

# 2. Hardware Acceleration and Cross-Platform Support

### Vulkan as the Primary GPU Backend

Implement Vulkan as Faust's default cross-platform GPU compute backend.

The CPU backend must remain fully functional when Vulkan is unavailable.

Investigate existing Go Vulkan libraries and select an appropriate implementation based on:

- API coverage.
- Maintenance activity.
- Performance.
- Cross-platform support.
- CGO requirements.
- Memory management capabilities.
- Vulkan extension support.
- Ease of integration with custom compute kernels.

If no suitable Go libraries exist for specific low-level hardware tasks, outline how to implement the required primitives independently.

### Vulkan Architecture

Design a dedicated Vulkan subsystem responsible for:

- Physical device discovery.
- Logical device initialization.
- Feature and capability detection.
- GPU memory allocation.
- Device-local buffers.
- Host-visible and staging buffers.
- Tensor buffer management.
- Descriptor set management.
- Compute pipeline creation.
- SPIR-V shader management.
- Command buffer recording and submission.
- Queue scheduling.
- Synchronization and memory barriers.
- Pipeline caching.
- GPU resource lifetime management.

Use GLSL or another suitable shader language with SPIR-V as the shader execution format.

### GPU Kernel Optimization

Implement optimized GPU kernels for:

- Matrix multiplication.
- Quantized matrix multiplication.
- Matrix-vector multiplication.
- Attention.
- Softmax.
- RMSNorm.
- RoPE.
- Quantization and dequantization.
- Convolution.
- Elementwise tensor operations.
- Fused transformer operations.

Prioritize:

- Operator fusion.
- Minimized CPU-GPU transfers.
- Efficient GPU memory residency.
- Asynchronous execution.
- Batched command submission.
- Descriptor reuse.
- Pipeline caching.
- Subgroup operations where supported.
- Hardware-specific shader specialization.

### Hybrid CPU/GPU Execution

Design an intelligent execution scheduler capable of distributing operations across CPU and GPU backends.

Consider:

- Tensor size.
- Device memory availability.
- Transfer overhead.
- Kernel execution cost.
- Tensor residency.
- Hardware capabilities.
- Synchronization overhead.

Avoid assuming that GPU execution is always faster than CPU execution for every operation.

Implement a backend-independent execution interface so future backends such as CUDA, Metal, or other accelerators can be integrated without rewriting the core engine.

### Cross-Platform Requirements

Target:

- Windows.
- Linux.
- macOS.
- AMD64.
- ARM64.

Clearly identify platform-specific limitations and dependencies, particularly when using Vulkan portability implementations.

# 3. Model Format Compatibility

Faust must provide a modular model-import architecture capable of supporting multiple model ecosystems.

Treat graph formats, weight formats, model configuration and tokenizer formats as distinct responsibilities rather than assuming they are interchangeable.

### GGUF Support

Implement a dedicated GGUF loader.

Support:

- GGUF header parsing.
- Metadata parsing.
- Tensor descriptors.
- Tensor offsets.
- Quantization metadata.
- Memory-mapped tensor access.
- Zero-copy tensor views where possible.
- Architecture identification.
- Common GGUF quantization formats.
- Validation of malformed and unsupported files.

The GGUF loader should integrate with Faust's internal tensor representation without forcing the execution engine to depend on GGUF-specific structures.

### ONNX Support

Implement an ONNX frontend.

Support:

- ONNX protobuf parsing.
- Computation graph import.
- Node and operator parsing.
- Initializer tensors.
- Static and dynamic shape inference.
- Operator-set version handling.
- Graph validation.
- Constant folding.
- Graph simplification.
- Operator-to-kernel mapping.
- CPU and Vulkan execution.
- Graph partitioning when operations are unsupported by a particular backend.

Prioritize operators required by transformer inference before expanding into more general neural-network workloads.

Be explicit about supported operators, opset versions, data types, and dynamic-shape limitations. Do not claim full ONNX compatibility merely because the protobuf parser can load a model.

### Safetensors Support

Implement Safetensors as a first-class model-weight format, particularly for models from the Hugging Face ecosystem.

Support:

- Safetensors header parsing.
- JSON metadata.
- Tensor names and descriptors.
- Tensor data types.
- Tensor shapes.
- Data offsets.
- Memory-mapped tensor access.
- Zero-copy tensor views where possible.
- Large model files.
- Sharded Safetensors checkpoints.
- Index JSON files used to map tensors across shards.
- Efficient tensor loading and validation.
- Model configuration integration.

Support common tensor types such as F32, F16, BF16 and supported integer types.

Investigate how Safetensors weights should be combined with model configuration files and architecture-specific adapters.

Avoid requiring unnecessary copies when importing large model weights.

Safetensors is a weight container rather than a computation-graph format. Design the architecture so Safetensors weights can be combined with model definitions and configuration files to construct Faust's internal model graph.

### Additional Model Ecosystem Support

Consider supporting:

- Hugging Face `config.json`.
- Hugging Face `tokenizer.json`.
- SentencePiece `.model`.
- Tokenizer configuration files.
- Sharded model checkpoints.
- PyTorch `.pt` and `.bin` through safe conversion workflows.
- Other widely adopted model-weight formats through independent importers.

Do not directly load arbitrary untrusted Python pickle checkpoints inside the main inference process. Prefer a separate conversion tool for legacy formats.

# 4. Library Discovery, Selection and Custom Library Development

This is a mandatory part of the architecture and implementation process.

Faust must not blindly introduce dependencies or independently reinvent functionality that is already provided by reliable, production-quality libraries.

At the same time, Faust must not depend on abandoned, insecure, poorly maintained or insufficiently optimized packages merely to reduce implementation effort.

The goal is to select the best available production-suitable libraries for each subsystem and independently implement missing components when necessary.

### A. Mandatory Context7 MCP Usage

Use **Context7 MCP** as a primary research tool for discovering libraries and investigating their current APIs and documentation.

For each important dependency:

1. Identify the functionality that Faust requires.
2. Search for potentially suitable Go libraries.
3. Use Context7 to resolve the candidate library identifiers.
4. Query their official documentation through Context7.
5. Investigate their API design, supported features, limitations and integration requirements.
6. Compare multiple candidate libraries when alternatives exist.
7. Select the most appropriate library based on documented functionality and independent verification.

Do not simply search for a library name and assume it supports the required capabilities.

Use Context7 to verify actual APIs before proposing implementation code. Avoid inventing package names, methods, configuration fields or API behavior.

### B. Research Multiple Candidates

For each major subsystem, investigate approximately 2–4 relevant candidate libraries when multiple viable alternatives exist.

This requirement applies particularly to:

| Subsystem          | Library research                                              |
| ------------------ | ------------------------------------------------------------- |
| Vulkan             | Go Vulkan bindings, wrappers and dynamic-loading libraries    |
| Protobuf           | Go protobuf and ONNX parsing libraries                        |
| Safetensors        | Existing Go parsers and tensor-loading implementations        |
| GGUF               | Existing GGUF parsers and format utilities                    |
| Memory mapping     | Cross-platform memory-mapping libraries                       |
| CPU detection      | CPU feature detection and architecture capability libraries   |
| Tokenizers         | BPE, SentencePiece and Hugging Face tokenizer implementations |
| Shader compilation | GLSL, Slang and SPIR-V toolchain integration                  |
| Native integration | Purego, CGO and other FFI approaches                          |
| Audio processing   | FFT, resampling and audio-processing libraries                |
| Image processing   | Image decoding and preprocessing libraries                    |
| Video processing   | FFmpeg and media integration libraries                        |
| Testing            | Fuzzing, benchmarking and validation tools                    |

Do not force a comparison where only one genuinely suitable implementation exists.

For built-in Go capabilities, first establish whether the standard library or Go toolchain already provides the required functionality before adding another dependency.

### C. Production Readiness Evaluation

Evaluate candidate libraries using a consistent decision framework.

Consider the following:

**1. Maintenance and project health**

- Is the repository actively maintained?
- When was its latest meaningful release?
- Are maintainers responsive?
- Are important bugs being addressed?
- Is there a clear release and versioning policy?
- Are there signs of abandonment?

**2. Stability and maturity**

- Is the API stable?
- Is it experimental or production-ready?
- Are there breaking changes between releases?
- Does it have real-world adoption?
- Does it have a history of reliable releases?

**3. Documentation**

- Are official API references available?
- Is documentation complete?
- Are examples provided?
- Does Context7 expose sufficiently accurate and current documentation?
- Are important APIs documented well enough to use safely?

**4. Security**

- Are security issues addressed responsibly?
- Are known vulnerabilities present?
- Are dependencies maintained?
- Does the implementation have unsafe memory handling?
- Can malformed or untrusted input cause crashes, resource exhaustion or memory corruption?
- Does the package introduce unnecessary privileged native functionality?

**5. Performance**

- What are its runtime overheads?
- Does it introduce CGO transitions?
- Does it allocate excessively?
- Can it support memory-mapped data?
- Is it suitable for high-throughput inference workloads?
- Does it offer opportunities for zero-copy operations?

**6. Cross-platform support**

- Does it support Windows, Linux and macOS?
- Does it support AMD64 and ARM64?
- Are its platform-specific implementations reliable?
- Does it require external native dependencies?
- Are there limitations on particular operating systems?

**7. Compatibility**

- Does it support the required Go version?
- Does it work with the selected Vulkan version or related specifications?
- Is its API compatible with Faust's architecture?
- Does it introduce restrictive dependency constraints?

**8. Licensing**

- Identify the actual license.
- Verify that commercial and open-source distribution are permitted.
- Check transitive dependency licensing.
- Identify attribution or redistribution obligations.
- Flag incompatible or unclear licensing before adoption.

### D. Library Comparison and Selection Matrix

For each important subsystem, produce a comparison table.

Include:

| Field            | Description                                     |
| ---------------- | ----------------------------------------------- |
| Library          | Actual package or repository                    |
| Language         |         go |
| License          | Verified project license                        |
| Latest release   | Verified release/version information            |
| Maintenance      | Active, moderate, low or abandoned              |
| Documentation    | Context7 and official documentation quality     |
| Performance      | Relevant benchmark evidence                     |
| Safety           | Known memory and security considerations        |
| Platform support | Supported operating systems and architectures   |
| CGO              | Whether CGO or native dependencies are required |
| Limitations      | Missing features and architectural concerns     |
| Verdict          | Recommended, alternative or rejected            |

Select one primary library for each subsystem when appropriate.

Provide clear reasoning for the decision and explain why competing options were rejected.

Do not invent maintenance statistics, release dates, performance numbers, usage statistics or security assurances.

Where evidence cannot be verified, mark it as unknown rather than assuming the package is safe.

### E. Independent Verification Beyond Context7

Context7 is a documentation and research aid, not a guarantee of software quality.

Cross-check important dependencies against their original sources:

- Official GitHub or source repositories.
- Official release pages and tags.
- Changelogs.
- Issue trackers.
- Security advisories.
- License files.
- Official documentation.
- Relevant package-registry metadata.
- Existing benchmarks and technical reports.

Use Context7 to understand library APIs and official documentation, but use repository health, release history, security records and source inspection to evaluate production readiness.

Prefer current documentation matching the version that will actually be integrated.

If Context7 cannot find a library or its documentation is incomplete, explicitly report that limitation and investigate its official source instead.

Never claim to have inspected a library using Context7 when the tool was unavailable or the documentation could not be retrieved.

### F. Dependency Decision Policy

Follow this selection hierarchy:

1. Go standard library and built-in toolchain capabilities.
2. Stable and well-maintained Go libraries.
3. Reliable Go wrappers around established native libraries.
4. Carefully isolated native integrations where Go implementations are insufficient.
5. Custom implementations when no suitable production-ready alternative exists.

Avoid unnecessary dependencies, duplicate abstractions and abandoned packages.

Prefer a smaller, well-maintained dependency tree over introducing many overlapping packages.

Do not select a package exclusively because it has the most GitHub stars or appears frequently in tutorials.

Choose based on actual suitability for Faust's performance, safety, compatibility and maintenance requirements.

### G. Custom Library Development When No Suitable Option Exists

If the investigation finds no suitable production-ready library, do not force an unsuitable dependency into the architecture.

Instead, design and implement the missing functionality as a dedicated Faust-owned Go library or internal package.

Examples include:

- Custom GGUF parser.
- Custom Safetensors loader.
- Tensor memory allocator.
- Tensor storage manager.
- Quantization implementation.
- CPU kernel dispatcher.
- Tensor execution planner.
- Vulkan memory suballocator.
- GPU buffer manager.
- Compute pipeline cache.
- Backend abstraction.
- Specialized SIMD kernels.

Before creating a custom library:

1. Document the missing functionality.
2. Explain why existing candidates are unsuitable.
3. Define the required API and responsibilities.
4. Establish ownership and memory-safety rules.
5. Design cross-platform abstractions.
6. Define performance targets.
7. Implement a minimal working version.
8. Add comprehensive testing.
9. Benchmark against relevant established alternatives.
10. Document maintenance and compatibility expectations.

Custom implementations must not be shortcuts or untested experimental code.

They must include:

- Unit tests.
- Integration tests.
- Fuzz tests for parsers and untrusted input.
- Benchmarks.
- Race tests where relevant.
- Error handling.
- Bounds checking.
- Explicit ownership and resource lifetime documentation.
- CI across supported operating systems and architectures where applicable.
- Go documentation.
- Versioning and compatibility policy when published as an independent library.

For security-sensitive parsers and low-level memory operations, prioritize correctness and explicit validation over premature optimization.

When appropriate, create reusable standalone Go packages under a clearly defined internal or separate module boundary so they can eventually be maintained and published independently.

Do not independently recreate established operating-system APIs, Vulkan specifications, protobuf implementations or compilers when reliable implementations already exist. Build only the missing inference-specific abstractions and primitives.

### H. Required Library Decision Deliverable

Include a dedicated dependency report in the final architecture.

It must identify:

- Selected libraries.
- Alternative candidates investigated.
- Official documentation and Context7 references.
- Verified versions.
- License information.
- Production-readiness assessments.
- Reasons for each selection.
- Rejected alternatives.
- Custom components that Faust must implement.
- Components that should be delegated to established native tools.

Clearly distinguish between:

- Existing production-ready dependencies.
- Existing libraries requiring additional validation.
- Experimental or immature libraries.
- Custom Faust implementations.

# 5. Core Runtime and Internal Architecture

Design a unified intermediate representation (IR) that allows GGUF, ONNX and Safetensors-based model imports to use the same execution runtime wherever appropriate.

The IR should support:

- Tensors.
- Computation graphs.
- Operators.
- Multiple data types.
- Static and dynamic shapes.
- Quantized tensors.
- Tensor layouts.
- Graph optimization.
- Operator fusion.
- Device placement.
- Custom operators.
- CPU and GPU execution.

Design a modular execution runtime with the following components:

1. Model Import Layer.
2. Tensor Engine.
3. Unified Intermediate Representation.
4. Graph Optimizer.
5. Execution Planner.
6. Kernel Registry.
7. CPU Backend.
8. Vulkan Backend.
9. Memory Manager.
10. KV Cache Manager.
11. Session Manager.
12. Hardware Abstraction Layer.
13. Public Go API.

Explain how these components interact and establish clear boundaries between them.

The architecture must not be tightly coupled to a single model architecture or backend.

# 6. LLM Inference

Prioritize LLM inference as the first fully functional use case.

Support common transformer architectures, including:

- Llama.
- Qwen.
- Mistral.
- Gemma.
- Other compatible decoder-only transformer models.

Implement:

- Tokenization.
- Prompt processing.
- Prefill execution.
- Autoregressive token generation.
- Attention.
- Grouped-query attention.
- Multi-head attention.
- RoPE.
- RMSNorm.
- KV cache.
- Quantized weights.
- Sampling algorithms.
- Streaming token generation.
- Multiple inference sessions.

Investigate advanced performance features:

- Continuous batching.
- Paged KV cache.
- Speculative decoding.
- Prefix caching.
- Quantized KV cache.
- Operator fusion.
- Graph execution caching.
- Hybrid CPU/GPU execution.

# 7. Audio, Image and Video Inference

Faust should be designed as a general-purpose inference engine rather than an LLM-only runtime.

Its core tensor engine and backend system should support multimodal models without requiring a separate execution engine for every modality.

### Audio

Support audio-model workloads involving:

- Audio preprocessing.
- Resampling.
- STFT.
- Mel spectrograms.
- FFT operations.
- Audio encoders and decoders.
- Transformer-based audio models.
- Streaming audio inference.

Investigate architectures such as Whisper and other commonly used audio models.

### Image and Vision

Support:

- Image preprocessing.
- Convolution.
- Vision transformers.
- Image encoders.
- VAE operations.
- Image-generation model components.
- Diffusion-model execution.

### Video

Design support for:

- Video frame processing.
- Temporal attention.
- 3D convolution.
- Video transformers.
- Spatial and temporal tensor operations.
- Large activation-memory workloads.
- Streaming frame processing.

Keep video decoding, media handling and inference execution as separate subsystems. Investigate FFmpeg integration rather than unnecessarily implementing media-container decoding from scratch.

# 8. Memory Safety and Reliability

Performance must not come at the cost of uncontrolled memory access.

Design the internal memory system around explicit ownership and predictable lifetimes.

Address:

- Go heap versus native memory.
- Unsafe pointer management.
- Memory-mapped files.
- GPU buffer ownership.
- Asynchronous GPU execution.
- Resource destruction.
- Tensor lifetime tracking.
- Bounds validation.
- Concurrent session execution.
- Allocation failure handling.
- Memory reclamation.
- Native resource leaks.

Minimize the use of `unsafe` outside tightly controlled internal packages.

Provide safe public APIs even where lower-level internal implementations require unsafe operations.

Implement extensive testing for:

- Buffer boundaries.
- Allocator correctness.
- Concurrent execution.
- Resource lifetime violations.
- Memory leaks.
- Malformed model files.
- Invalid tensor shapes.
- GPU synchronization errors.

# 9. Benchmarking and Performance Validation

Use llama.cpp as the primary performance comparison target for GGUF LLM inference.

Benchmark Faust against llama.cpp under equivalent conditions.

Include:

- Identical model weights.
- Identical quantization.
- Identical context lengths.
- Identical batch sizes.
- Identical hardware.
- Equivalent sampling settings.
- Equivalent GPU offloading configurations.

Measure:

- Model loading time.
- Time to first token.
- Prompt processing throughput.
- Token generation throughput.
- Inter-token latency.
- Peak RAM usage.
- Peak VRAM usage.
- CPU utilization.
- GPU utilization.
- Memory allocation rate.
- GC activity.
- Scaling with concurrent sessions.

Also benchmark individual kernels against established native implementations where applicable.

Do not assume Faust can outperform llama.cpp universally. Identify realistic performance targets and explain which workloads are most likely to benefit from custom kernels, memory management, SIMD optimization or scheduling improvements.

All performance claims must be supported by reproducible benchmarks.

# 10. Project Structure and Public API

Propose a maintainable Go project structure.

Separate:

- Public SDK.
- Model importers.
- Tensor engine.
- Internal IR.
- Memory management.
- CPU kernels.
- SIMD kernels.
- Architecture-specific implementations.
- Vulkan backend.
- Model architecture adapters.
- Audio processing.
- Vision processing.
- Video processing.
- CLI tools.
- Benchmarking utilities.
- Tests and examples.
- Shared internal utilities.
- Independently maintainable custom libraries.

Design an idiomatic Go public API that allows applications to:

- Initialize Faust.
- Detect available compute devices.
- Select execution backends.
- Load supported models.
- Create inference sessions.
- Configure memory budgets.
- Generate text.
- Perform multimodal inference.
- Stream inference results.
- Close resources safely.

Keep implementation-specific structures private wherever possible.

# 11. Implementation Roadmap

Provide a phased roadmap with dependencies, technical milestones, implementation priorities and measurable exit criteria.

### Phase 0 — Feasibility, Research and Dependency Selection

Evaluate Go SIMD, Vulkan bindings, memory allocation approaches, FFI options and model-format requirements.

Use Context7 MCP to research candidate Go libraries and inspect their official documentation.

Compare production readiness, security, maintenance, licensing, performance, compatibility and portability.

Build a dependency decision matrix and select the best candidates.

Identify where custom Faust-owned libraries are required.

Build small proof-of-concepts for CPU kernels, SIMD operations and Vulkan compute.

### Phase 1 — Core Tensor Engine

Implement tensors, memory ownership, scalar kernels, graph IR, operator registry and CPU execution.

### Phase 2 — GGUF and Safetensors

Implement model loaders, memory mapping, tensor import, configuration handling, tokenizers and the first working LLM architecture adapter.

### Phase 3 — Basic LLM Inference

Implement transformer execution, attention, KV cache, quantized weights, token generation and an initial public API.

### Phase 4 — CPU Performance Optimization

Implement SIMD kernels, architecture-specific dispatch, quantized arithmetic, custom allocators, cache optimization and multithreading.

### Phase 5 — Vulkan Backend

Implement device discovery, GPU memory management, compute pipelines, SPIR-V shaders, GPU kernels and hybrid execution.

### Phase 6 — ONNX Frontend

Implement graph parsing, operator compatibility, dynamic shapes, graph optimization and backend partitioning.

### Phase 7 — Audio, Image and Video

Extend the shared tensor runtime to multimodal workloads.

### Phase 8 — Advanced Inference

Implement continuous batching, speculative decoding, advanced KV cache management, graph caching and multi-device execution where practical.

### Phase 9 — Production Readiness

Complete cross-platform support, compatibility testing, fuzz testing, performance regression testing, dependency audits, documentation, packaging and stable API design.

For each phase, provide:

- Deliverables.
- Required components.
- Dependencies.
- Technical challenges.
- Testing strategy.
- Measurable completion criteria.
- Features explicitly deferred to later phases.

Do not introduce a dependency before its suitability has been evaluated.

Do not implement a custom replacement before establishing that existing alternatives are unsuitable.

# 12. Research and Technical Decision Requirements

Before proposing libraries, frameworks or external dependencies, investigate their actual current state.

Use Context7 MCP as the primary documentation discovery tool whenever available.

Prefer actively maintained Go libraries with appropriate licensing and cross-platform support.

Do not assume that a library supports functionality simply because its name suggests it does.

For every major technical decision, explain:

- Why the approach is appropriate.
- What alternatives exist.
- Performance implications.
- Portability implications.
- Memory-safety implications.
- Maintenance burden.
- Limitations and risks.

Where existing Go libraries are insufficient, explain precisely which primitives Faust should implement independently and which should remain delegated to established platform APIs.

Distinguish established capabilities from experimental or speculative features, especially for Go SIMD and low-level GPU interfaces.

Verify that proposed APIs actually exist in the selected dependency versions.

# 13. Expected Deliverables

Structure the final architecture document into the following deliverables:

1. Executive overview of Faust.
2. Architectural design and major subsystem breakdown.
3. System architecture diagram.
4. Detailed internal module and package structure.
5. Unified tensor and graph IR design.
6. GGUF, ONNX and Safetensors import architecture.
7. CPU kernel and SIMD strategy.
8. Memory allocation and GC management strategy.
9. Vulkan backend architecture.
10. FFI and native integration strategy.
11. LLM inference architecture.
12. Audio, image and video support architecture.
13. Public Go API design.
14. Benchmarking methodology and performance goals.
15. Security and memory-safety considerations.
16. Dependency discovery and comparison report.
17. Selected library and technology stack with version information.
18. Custom Faust library development specifications.
19. Phased implementation roadmap.
20. Technical risks, bottlenecks and mitigation strategies.

The result should be a practical engineering blueprint that can guide the development of Faust from an initial prototype into a production-grade inference runtime.

Prioritize technical accuracy, measurable performance, maintainable architecture, production-safe dependencies and realistic implementation sequencing over ambitious but unsupported claims.
