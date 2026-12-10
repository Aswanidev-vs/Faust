# christerso/vulkan-go Phase-0 PoC

PoC for `github.com/christerso/vulkan-go` (purego-based Vulkan binding, no cgo).
Every claim below was read from the real Vulkan API on the host named; nothing is assumed.

## Dependency

`go get github.com/christerso/vulkan-go@latest` resolved to:

| item | value |
|---|---|
| version | `v0.0.0-20260618152204-bff25e5b7646` |
| commit | `bff25e5b7646` (pseudo-version timestamp 2026-06-18 15:22:04 UTC) |
| go.mod requirement | `github.com/christerso/vulkan-go v0.0.0-20260618152204-bff25e5b7646` |
| indirect | `github.com/ebitengine/purego v0.10.1` |

## P-table

Executed on this machine: Windows 11 host (`windows/amd64`, go1.27.5) and Linux inside
WSL2 Ubuntu (`linux/amd64`, same Go build cross-compiled, Mesa lavapipe software Vulkan).
No result is copied from another machine's report.

| Probe | Windows (host) | Linux (WSL2 Ubuntu, lavapipe) |
|---|---|---|
| P1 enumerate devices | BLOCKED | PASS - 1 physical device |
| P2 features/limits (subgroup/timeline/pushConst/storage) | BLOCKED | PASS - all four queried |
| P3 compute pipeline + dispatch + readback (`shared/add.spv`) | BLOCKED | PASS - dispatch ran, 256 vec4 verified |
| P6 memory heaps/types | BLOCKED | PASS - 1 heap, 1 type |

### Windows: why everything is BLOCKED

The binding does not compile on `windows/amd64`. `vulkan/loader.go:24` tries only the
Linux sonames `libvulkan.so.1` and `libvulkan.so` through `purego.Dlopen`, but purego
defines `Dlopen`/`RTLD_NOW`/`RTLD_GLOBAL` only for Unix targets. `go build
github.com/christerso/vulkan-go/vk` says, verbatim:

```
# github.com/christerso/vulkan-go/vulkan
C:\Users\LENOVO\go\pkg\mod\github.com\christerso\vulkan-go@v0.0.0-20260618152204-bff25e5b7646\vulkan\loader.go:25:19: undefined: purego.Dlopen
C:\Users\LENOVO\go\pkg\mod\github.com\christerso\vulkan-go@v0.0.0-20260618152204-bff25e5b7646\vulkan\loader.go:25:39: undefined: purego.RTLD_NOW
C:\Users\LENOVO\go\pkg\mod\github.com\christerso\vulkan-go@v0.0.0-20260618152204-bff25e5b7646\vulkan\loader.go:25:55: undefined: purego.RTLD_GLOBAL
```

This is not a missing-driver problem: `C:\Windows\System32\vulkan-1.dll` exists
(1,695,280 bytes) and the binding never tries that name. The Windows binary therefore
contains a verdict-only stub (`probes_windows.go`, exit code 2); no instance or device
can be created.

### Linux (WSL2 Ubuntu) run

Loader: `libvulkan.so.1` (Mesa loader 1.3.275), device: `llvmpipe (LLVM 20.1.2, 256 bits)`,
type CPU, device API 1.4.318, driver 0x06402008. This is a software Vulkan device
(lavapipe ICD), not the machine's GPU hardware.

```
P0 loader: libvulkan.so.1 loaded; loader API 1.3.275
  [0] "llvmpipe (LLVM 20.1.2, 256 bits)" type=CPU api=1.4.318 vendor=0x10005 device=0x0000 driver=0x06402008
P1 PASS: 1 physical device(s); probing "llvmpipe (LLVM 20.1.2, 256 bits)"
  queue family 0: count=1 flags=0x0f GRAPHICS COMPUTE TRANSFER
P2 PASS: queried via vkGetPhysicalDeviceProperties/Properties2/Features2
  subgroup: size=8 supportedStages=0xf0 supportedOps=0x6ff computeStage=true
  timelineSemaphore: true
  storageBuffer8BitAccess: true storagePushConstant8: true
  pushConstants: maxPushConstantsSize=256
  storage: maxStorageBufferRange=134217728 maxPerStageStorageBuffers=1000000 maxDescriptorSetStorageBuffers=1000000
  compute: maxWorkGroupCount=[65535 65535 65535] maxInvocations=1024 maxWorkGroupSize=[1024 1024 1024]
P3 PASS: dispatched 4 groups of 64; readback verified 256 vec4 (c=a+b)
P6 PASS: 1 memory heap(s), 1 memory type(s)
  heap 0: 6860 MiB flags=0x1 DEVICE_LOCAL
  type 0: heap=0 flags=0xf DEVICE_LOCAL HOST_VISIBLE HOST_COHERENT
```

`P3` is a real PASS: `shared/add.spv` was loaded, a compute pipeline created, 4
workgroups of 64 dispatched, and every one of the 256 output `vec4`s read back equal to
`a+b`.

## Windows loader verdict (R2)

**R2 ("Linux-only `libvulkan.so.1`") is PROVEN, not disproven.**

- `vulkan/loader.go:24` contains the only loader-name list: `libvulkan.so.1`, `libvulkan.so`.
- A search of the whole module finds no `vulkan-1.dll`, `LoadLibrary`, or other Windows path.
- On `windows/amd64` the package fails to compile because purego exposes no `Dlopen`/`RTLD_*` there.
- Even with a Vulkan loader installed (`vulkan-1.dll` present), the binding cannot use it.

## Files

- `main.go` - entry point, module version/commit, platform banner, `-shader` flag.
- `probes_linux.go` - P1/P2/P3/P6 implementation (build tag `linux`).
- `probes_windows.go` - Windows loader verdict stub (build tag `windows`), exit 2.

## Reproducing

From `poc/vulkan/christerso/`:

```
go build -o vk-poc.exe .                                        # Windows verdict binary
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o vk-poc-linux . # real probes
wsl -d Ubuntu -- bash -lc 'cp /mnt/g/Faust/poc/vulkan/christerso/vk-poc-linux /tmp/vk-poc && chmod +x /tmp/vk-poc && /tmp/vk-poc -shader /mnt/g/Faust/poc/vulkan/shared/add.spv'
```
