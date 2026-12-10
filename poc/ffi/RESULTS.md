# P0-C Results — FFI benchmarks B1–B3 (agent code + parent-run)

Host: go1.27.5 windows/amd64, CGO on, gcc MSYS2 15.2. Purego v0.11.3.
Note: the savant agent stalled during B2NewCallbackCost; B1/B2 raw output in
`bench_raw.txt`, B3 run by parent from the agent's landed code (identical benches).

## Measured (medians of 3 reps where raw file exists; B3 single rep)

| Bench | Go | CGO→C | purego→C |
|---|---|---|---|
| B1 empty call | 0.26 ns/op (elided) | **28.7 ns/op** | 127.5 ns/op |
| B2 callback ×100 | — | 9.45 µs/op (0 allocs) | 9.76 µs/op (112 B, 5 allocs) |
| B3 Q8_0 dot n=32 | **87 ns/op** | 208 ns/op | 754 ns/op |
| B3 Q8_0 dot n=4096 | 10,974 ns/op | **2,046 ns/op** | 2,968 ns/op |

## Decisions

- **B1:** purego empty-call overhead ≈ 4.4× CGO on Windows (127 vs 29 ns). Neither is
  "free"; both must be amortized over real work.
- **B2:** callbacks cost the same either way (~95 ns/call); purego's 2000-slot cap
  (R4-verified) still applies — create once at init, never in loops.
- **B3 (decider):** FFI overhead dominates at block granularity (n=32: scalar Go wins);
  at row granularity (n=4096) C wins 5.4× over scalar Go. **Rule for Faust: dispatch
  FFI once per row/matvec, never per quant block.** Go SIMD (archsimd Int8, P0-B
  finding) is the competing native path — Phase 4 benchmarks archsimd-int8 vs C per
  kernel before any native kernel is adopted. Majority-Go invariant holds.
- **Default mechanism stays purego** (no C toolchain in release builds, ARCH §10);
  CGO reserved for kernels where B3-style measurement proves ≥2× at row granularity.
  Windows DLL loading used the agent's ffi.go path (recorded in code).
