# Faust Phase-0 SIMD PoC — Results

Host: Windows, AMD Ryzen 5 5600H (AVX2, no AVX-512), Go 1.27.5 windows/amd64,
`GOEXPERIMENT=simd`. Everything below is pasted from actual runs; no numbers are
estimated.

Files: `main.go` (feature matrix, dot, Q8_0 block dot, MatVec), `dot_arch_amd64.go`
(archsimd path + X86 matrix), `dot_arch_other.go` (non-amd64 stub), `bench_test.go`.

## APIs used (from `go doc`, Go 1.27.5)

- `simd.VectorBitSize() int`, `simd.Emulated() bool`, `simd.HasHardwareCarrylessMultiply() bool`
- `simd.Float32s`: `LoadFloat32s`, `BroadcastFloat32s`, `MulAdd`, `Store`, `Len`
- `simd/archsimd.X86`: `AVX()`, `AVX2()`, `AVX512()`, `AVX512BITALG()`, `AVX512GFNI()`,
  `AVX512VAES()`, `AVX512VBMI()`, `AVX512VBMI2()`, `AVX512VNNI()`, `AVX512VPCLMULQDQ()`,
  `AVX512VPOPCNTDQ()`, `AVXAES()`, `AVXVNNI()`, `FMA()`, `SHA()`, `VAES()`
- `simd/archsimd.Float32x8` / `Float32x4`: `LoadFloat32x8/4`, `BroadcastFloat32x8/4`,
  `MulAdd`, `StoreArray`, `Len`

## Run: `GOEXPERIMENT=simd go run ./poc/simd`

```
== Faust Phase-0 SIMD PoC ==
host: windows/amd64
simd.VectorBitSize() = 256
simd.Emulated() = false
simd.HasHardwareCarrylessMultiply() = true
X86 feature matrix:
  AVX                  true
  AVX2                 true
  AVX512               false
  AVX512BITALG         false
  AVX512GFNI           false
  AVX512VAES           false
  AVX512VBMI           false
  AVX512VBMI2          false
  AVX512VNNI           false
  AVX512VPCLMULQDQ     false
  AVX512VPOPCNTDQ      false
  AVXAES               true
  AVXVNNI              false
  FMA                  true
  SHA                  true
  VAES                 true
dot n=4096 scalar=-15.39183235 portable-simd=-15.39182091
dot archsimd=-15.39182091
q8_0 blocks=256 scalar=-1458.04333496 simd=-1458.04443359
matvec 1024x1024 scalar median=0.787 ms simd median=0.289 ms speedup=2.73x max-rel-err=6.81e-06
RESULT: PASS
```

Exit code: 0.

The FP checks are relative-tolerance asserts (`1e-3`); any mismatch prints
`MISMATCH ...` to stderr and exits 1. All three dot variants agree, Q8_0 agrees,
MatVec agrees (max relative error 6.81e-06).

MatVec medians are per-call times from 3 timed runs; each timed run repeats the
call 100 times because the Windows clock is too coarse for a single call.

## Benchmarks: `GOEXPERIMENT=simd go test ./poc/simd/ -bench=. -benchmem -run=^$ -count=1`

```
goos: windows
goarch: amd64
pkg: faust/poc/simd
cpu: AMD Ryzen 5 5600H with Radeon Graphics         
BenchmarkDotScalar-12       	  373417	      3724 ns/op	       0 B/op	       0 allocs/op
BenchmarkDotSIMD-12         	 1258438	       875.8 ns/op	       0 B/op	       0 allocs/op
BenchmarkDotArch-12         	 1577132	       777.4 ns/op	       0 B/op	       0 allocs/op
BenchmarkQ8_0Scalar-12      	  188341	      6645 ns/op	       0 B/op	       0 allocs/op
BenchmarkQ8_0SIMD-12        	  152000	      8738 ns/op	       0 B/op	       0 allocs/op
BenchmarkMatVecScalar-12    	    1473	    789275 ns/op	       0 B/op	       0 allocs/op
BenchmarkMatVecSIMD-12      	    3343	    323861 ns/op	       0 B/op	       0 allocs/op
PASS
ok  	faust/poc/simd	10.671s
```

Exit code: 0.

## Cross-builds (compile only)

Commands were run with `GOEXPERIMENT=simd`; `$tmp` is a temporary directory
outside the repo. Both builds produced no compiler output and exited 0:

```
$ GOOS=linux GOARCH=arm64 GOEXPERIMENT=simd go build -o "$tmp/simd-arm64" ./poc/simd
$ GOOS=js GOARCH=wasm GOEXPERIMENT=simd go build -o "$tmp/simd.wasm" ./poc/simd
$ ls -l "$tmp"
total 5116
-rw-r--r-- 1 LENOVO 197121 2767092 Dec 10 14:37 simd.wasm
-rw-r--r-- 1 LENOVO 197121 2467698 Dec 10 14:37 simd-arm64
```

Runtime on arm64/wasm = **unknown**: neither binary was executed (this host is
windows/amd64 and no arm64 or wasm runtime was available). Only compilation was
verified, so arm64 NEON behavior and wasm emulation behavior are unverified.

## Without the experiment: `go run ./poc/simd`

```
package faust/poc/simd
	imports simd: build constraints exclude all Go files in C:\Program Files\Go\src\simd
package faust/poc/simd
	imports simd/archsimd: build constraints exclude all Go files in C:\Program Files\Go\src\simd\archsimd
package faust/poc/simd
	imports simd/internal/bridge: build constraints exclude all Go files in C:\Program Files\Go\src\simd\internal\bridge
```

Exit code: 1. The package fails to build as expected; every build/run/test of
this PoC needs `GOEXPERIMENT=simd`.

## Findings

- Portable `simd` is 256-bit here (`VectorBitSize() = 256`), not emulated on AVX2.
- Portable SIMD dot is ~4x faster than scalar; archsimd (AVX2/FMA) is slightly
  faster again (~4.8x scalar). Both match scalar within tolerance.
- MatVec 1024x1024: ~2.4x faster with portable SIMD.
- Q8_0 is the weak spot: portable `simd` has no int8 widening multiply-add, so the
  block dequantization stays scalar and the SIMD version is *slower* than the
  scalar integer dot (~8.7 µs vs ~6.6 µs). An int8 dot path would need
  archsimd (AVX2 `Int8x32`) or a different algorithm.
- AVX-512 is absent on this CPU, so 512-bit portable vectors and the AVX-512-only
  archsimd methods were not exercised at runtime.
