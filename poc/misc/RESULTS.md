# P0-E Results — B4–B10 + machine profile (salvaged + parent-finished)

Host: go1.27.5 windows/amd64, Ryzen 5 5600H (12 threads), 13 GiB RAM,
GTX 1650 (Vulkan 1.4.357) + AMD Radeon (1.3.260). See `../benchdata/machine.json`
(note: profile script's `gpu` field grabbed the first enumerated device string;
either way both devices are listed in vulkaninfo output above).

Bench run: `go test -run='^$' -bench=. -benchmem -count=1` (single rep this pass —
rerun `-count=3` at the Phase-0 gate before quoting medians publicly).

## Fixes applied during salvage (dead-agent code)

1. `TestB5BoundedPoolRetention`: pool is pre-filled; test now drains first. Impl was correct.
2. `TestB6RoundTrip`: Gonum `Sequence` is the *unnormalized* inverse (`== n*x`); test scales by 1/n. Verified: error was exactly ~n−1 before scaling.
3. `BenchmarkB4Make*`: `buf[0]=byte(i)` hit `0xff` at i=255 → Fatal. Replaced with sink store.

## Measured (this host)

| Bench | Result | Notes |
|---|---|---|
| B4 Arena 1/16/64 MiB | 1.3 / 1.4 / 1.5 ns/op, **0 allocs** | bump+Reset |
| B4 make 1/16/64 MiB | 85 µs / 2.23 ms / 7.47 ms, 1 alloc/op | zeroing dominates |
| B4 ArenaMixed | 7.6 ns/op, 0 allocs | realistic activation shapes |
| B5 BoundedPool (channel) | 846 ns/op, 0 allocs | channel impl — production pool should use mutex stack |
| B5 sync.Pool | 41 ns/op, 24 B/op | fastest but unbounded + silent eviction (R4) |
| B5 FreshAlloc | 0.3 ns/op | **bench artifact**: dead alloc elided; ignore |
| B6 Gonum FFT 512/1024/4096 | 13.0 / 24.0 / 119.5 µs, 0 allocs | API exists, correct vs naive DFT ≤1e-9 rel-err |
| B6 Gonum RealFFT 512/1024/4096 | 5.7 / 12.2 / 50.5 µs | ~2× faster than complex FFT |
| B6 Naive DFT 128/256/512 | 0.25 / 1.81 / 7.74 ms | oracle only |
| B8 GC sweep (synthetic) | GOGC100: 18.1ms/op; 200: 8.6ms; 400: 8.8ms | ~2300 allocs/op load; limit respected (separate probe) |
| B9 PNG decode 1024² | 9.5 ms/op, 27 MB/s written | stdlib viable |
| B9 JPEG decode | 8.3 ms/op | stdlib viable |
| B10 mmap first-touch 256 MiB | 120.5 ms, 2227 MB/s, 512 B/op | page-fault streaming wins |
| B10 ReadFile 256 MiB | 193.1 ms, 1390 MB/s, 256 MiB/op | allocates whole file |
| B10 mmap sequential | 300.1 ms, 894 MB/s | bandwidth-bound |

## Decisions

- **B4 → custom arena confirmed** (zero steady-state allocs; ARCH §8).
- **B5 → bounded pool with hard cap confirmed**, but channel-based Get/Put is 20× slower than sync.Pool: Phase-1 `tensorpool` must use a mutex+slice stack, not a channel, and benchmark again.
- **B6 → Gonum `dsp/fourier` CONFIRMED as FFT primary-pending→adopted for Phase 7** (correct, zero-alloc steady state, RealFFT available). Faust FFT fallback only if a future need appears. (GOMLX also has FFT ops — rejected as Faust dependency per ARCH §16 note: Faust builds its own runtime; Gonum is the lighter oracle/FFT.)
- **B8 → GC stays on, `SetMemoryLimit` always set** (ARCH §8); GOGC 200 ≈ 400, no benefit past 200 on this load.
- **B9 → stdlib image decode viable** for Phase 7 (WebP stays FFmpeg's job).
- **B10 → mmap (`edsrzf/mmap-go`) confirmed** for weights: 1.6× faster first-touch than ReadFile at 1/500,000th the allocation.
