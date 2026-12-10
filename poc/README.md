# poc/ — throwaway proofs of concept (not shipped code)

Phase-0 PoCs live here as standalone `main` programs. Their conclusions are
promoted into `docs/` and into the owning packages; PoC code itself never
ships. Layout:

| Dir | Gate | What it proves |
|---|---|---|
| `simd/` | ARCH §7 Phase-0 items | `simd`/`archsimd` surface on go1.27.5 (`GOEXPERIMENT=simd`): `VectorBitSize()`, feature gates, dot-product construction, op coverage vs `kern` tiers |
| `vulkan/` | ARCH §9.6 gate P1–P10 | Loader on this host, real compute dispatch + readback, push constants, subgroup/timeline probes, both `christerso/vulkan-go` and `bbredesen/go-vk` |

Host facts at scaffold time (2026-12-10): go1.27.5 windows/amd64,
`CGO_ENABLED=1`, MSYS2 gcc available, `vulkaninfo` present — GTX 1650
(Vulkan 1.4.357) + AMD Radeon (1.3.260). **No `glslc`/`slangc` yet** —
shader compile in PoCs is gated until a toolchain is installed (§9.5).

Run a PoC the usual way, e.g. `go run ./poc/vulkan` (add `-tags faust_vulkan`
or `GOEXPERIMENT=simd` where a PoC requires it; each dir's README records its
exact invocation and results).
