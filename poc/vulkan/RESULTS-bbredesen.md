# P0-D (bbredesen half) Results — parent-run from salvaged PoC

Binary: `poc/vulkan/bbredesen` (github.com/bbredesen/go-vk v1.4.366-0.4.0, CGO),
go1.27.5 windows/amd64. Shader: `../shared/add.spv` (vec4 add, push-constant count).

## Verdicts

| Item | Verdict | Evidence |
|---|---|---|
| P1 instance/devices | **PASS** | Instance 1.4.357 created; AMD Radeon (1.3.260, integrated) + GTX 1650 (1.4.357, discrete) enumerated |
| P2 limits | **PASS (partial)** | maxPushConstants 128 (AMD) / 256 (NV); maxStorageBufferRange 4 GiB−1; compute WG invocations 1024 |
| P2/P4/P5 subgroup+timeline via binding | **INCONCLUSIVE (probe artifact)** | `GetPhysicalDeviceProperties2/Features2` in this binding take no struct arg — pNext chain NOT populated (fields contain error-string bytes). Binding returns structs by value; PoC read the wrong copies. **Not** evidence of missing support. |
| Subgroup/timeline hardware truth (vulkaninfo) | **SUPPORTED on both GPUs** | maxSubgroupSize 32+64, shaderSubgroup* = true, maxTimelineSemaphoreValueDifference present |
| P3 compute pipeline+dispatch | **PASS (both GPUs)** | `c[0..3]=[0 3 6 9]`, all 1024 floats correct vs CPU |
| P6 memory model | **PASS** | Heaps/types enumerated; host-visible write/readback round-trip OK on 3×4096 B buffers, both GPUs |

## Binding-usage bug found (for Phase 5)

bbredesen's `GetPhysicalDeviceProperties2(pd)` / `GetPhysicalDeviceFeatures2(pd)` /
`GetPhysicalDeviceMemoryProperties(pd)` ignore caller structs — they return fresh
structs. Correct usage must take the *return value's* pNext chain (or the binding
needs a patch). Phase 5 device-manager must handle this; R2's "verify in PoC" caveat
was justified.

## Gate impact

bbredesen/go-vk is **proven on Windows for compute today**. christerso half still
pending (separate agent). If christerso fails Windows (Linux-only loader per R2),
bbredesen becomes primary and christerso/fallback-binding scoping moves to a
nice-to-have — decision recorded at Phase-0 gate after christerso results land.
