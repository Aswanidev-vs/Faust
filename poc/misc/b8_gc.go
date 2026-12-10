package misc

// B8: GC knob probe under synthetic load.
//
// Measured, not asserted: the probe records runtime.MemStats deltas and the
// number of completed GC cycles across a fixed amount of work, so the effect of
// SetGCPercent / SetMemoryLimit is observed rather than predicted (ARCH §8,
// R4 §8). The knobs are process-global, so the caller must restore them.

import (
	"bytes"
	"encoding/json"
	"runtime"
	"runtime/debug"
	"time"
)

// GCProbeResult is one configuration's measured behaviour.
type GCProbeResult struct {
	Name       string
	Duration   time.Duration
	TotalAlloc uint64 // bytes allocated during the run
	HeapInuse  uint64 // heap in use at the end
	NumGC      uint32 // completed GC cycles during the run
	PauseTotal time.Duration
}

// RunGCProbe executes rounds of synthetic generation-like work under the given
// GC settings and reports what the runtime actually did.
//
// A zero gogc or memLimit leaves that knob at its current value. Both knobs are
// restored to their prior values on return; they are process-global, so probes
// must not run concurrently.
func RunGCProbe(name string, gogc int, memLimit int64, rounds int) GCProbeResult {
	oldPct := debug.SetGCPercent(gogc)
	if gogc == 0 {
		debug.SetGCPercent(oldPct)
	}
	oldLimit := debug.SetMemoryLimit(memLimit)
	if memLimit == 0 {
		debug.SetMemoryLimit(oldLimit)
	}
	defer debug.SetGCPercent(oldPct)
	defer debug.SetMemoryLimit(oldLimit)

	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)

	start := time.Now()
	sink := syntheticLoad(rounds)
	elapsed := time.Since(start)

	runtime.ReadMemStats(&after)
	runtime.KeepAlive(sink)
	return GCProbeResult{
		Name:       name,
		Duration:   elapsed,
		TotalAlloc: after.TotalAlloc - before.TotalAlloc,
		HeapInuse:  after.HeapInuse,
		NumGC:      after.NumGC - before.NumGC,
		PauseTotal: time.Duration(after.PauseTotalNs - before.PauseTotalNs),
	}
}

// syntheticLoad mimics per-token work: many short-lived buffers plus a small
// amount of retained metadata. It returns a length so the work cannot be
// optimised away.
func syntheticLoad(rounds int) int {
	retained := make([][]byte, 0, rounds/16+1)
	total := 0
	for i := 0; i < rounds; i++ {
		buf := make([]byte, 4096)
		for j := range buf {
			buf[j] = byte(i + j)
		}
		// A little JSON churn: real tokenizer/metadata paths look like this.
		if i%64 == 0 {
			var sb bytes.Buffer
			_ = json.NewEncoder(&sb).Encode(map[string]int{"i": i, "len": len(buf)})
			total += sb.Len()
		}
		if i%16 == 0 {
			retained = append(retained, buf[:64])
		}
		total += int(buf[0])
	}
	return total + len(retained)
}
