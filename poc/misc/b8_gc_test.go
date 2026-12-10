package misc

import (
	"runtime/debug"
	"testing"
)

// B8: GC knob sweep under synthetic load.
//
// Measured, not asserted: the test logs MemStats deltas and GC counts per
// configuration so the numbers in RESULTS.md come from a real run. Nothing is
// skipped when a config looks bad -- a worse number is a finding.

func TestB8GCSweep(t *testing.T) {
	const rounds = 20000
	oldPct := debug.SetGCPercent(100)
	oldLimit := debug.SetMemoryLimit(-1)
	defer debug.SetGCPercent(oldPct)
	defer debug.SetMemoryLimit(oldLimit)

	cfgs := []struct {
		name  string
		gogc  int
		limit int64
	}{
		{"default-gogc100", 100, 0},
		{"gogc200", 200, 0},
		{"gogc400", 400, 0},
		{"gogc100-limit64MiB", 100, 64 << 20},
		{"gogc200-limit64MiB", 200, 64 << 20},
		{"gogc400-limit64MiB", 400, 64 << 20},
	}
	for _, c := range cfgs {
		t.Run(c.name, func(t *testing.T) {
			// Warm up outside the measurement so one-time setup is excluded.
			_ = syntheticLoad(rounds / 10)
			r := RunGCProbe(c.name, c.gogc, c.limit, rounds)
			t.Logf("%s: dur=%v alloc=%.1f MiB heap_inuse=%.1f MiB gc_runs=%d pause_total=%v",
				r.Name, r.Duration,
				float64(r.TotalAlloc)/(1<<20), float64(r.HeapInuse)/(1<<20),
				r.NumGC, r.PauseTotal)
		})
	}
}

func BenchmarkB8Load(b *testing.B) {
	for _, gogc := range []int{100, 200, 400} {
		b.Run(sizeName(gogc), func(b *testing.B) {
			old := debug.SetGCPercent(gogc)
			defer debug.SetGCPercent(old)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if syntheticLoad(2000) == 0 {
					b.Fatal("unreachable")
				}
			}
		})
	}
}
