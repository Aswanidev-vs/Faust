//go:build windows

// b2_test.go - B2: Go callback invoked from C.
//
// call_cb(fn, arg, times) calls fn(arg) `times` times inside C and sums the
// results, so one Go->C transition carries 100 C->Go callbacks. The callback
// pointer is created once per benchmark, never per iteration: purego's
// callback registry holds maxCB=2000 entries and every NewCallback call
// (even for the same Go function) consumes a new slot.
package ffi

import (
	"sync/atomic"
	"testing"
	"time"
)

// callbackCalls counts callback invocations so the benchmark can assert the C
// side really called back 100 times per op (guards against a dead-code or
// mis-bound call silently benchmarking nothing).
var callbackCalls atomic.Int64

const (
	b2CallbackTimes = 100 // callbacks per benchmark iteration
	b2Arg           = 7
)

func b2Callback(arg int64) int64 { // package-level: stable func value
	callbackCalls.Add(1)
	return arg + 1
}

// b2sum is the expected call_cb result: times * (arg + 1).
const b2sum = int64(b2CallbackTimes) * (b2Arg + 1)

func BenchmarkB2Callback100xPurego(b *testing.B) {
	MustLoadKernel()
	cb := NewCallback(b2Callback)
	callbackCalls.Store(0)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if got := pureCallCB(cb, b2Arg, b2CallbackTimes); got != b2sum {
			b.Fatalf("call_cb = %d, want %d", got, b2sum)
		}
	}
	b.StopTimer()
	if want := int64(b.N) * b2CallbackTimes; callbackCalls.Load() != want {
		b.Fatalf("callback ran %d times, want %d", callbackCalls.Load(), want)
	}
}

func BenchmarkB2Callback100xCGO(b *testing.B) {
	if !HasCGO {
		b.Skip("CGO_ENABLED=0: cgo path not compiled in")
	}
	cb := NewCallback(b2Callback)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if got := CGOCallCB(cb, b2Arg, b2CallbackTimes); got != b2sum {
			b.Fatalf("call_cb = %d, want %d", got, b2sum)
		}
	}
}

// BenchmarkB2NewCallbackCost measures NewCallback cost. It creates exactly
// b2NewCallbackCount callbacks for the whole process and reports their mean as
// ns/op - it does NOT run b.N times: purego's registry holds maxCB=2000 entries
// and every NewCallback call (even for the same Go func) takes a new slot, so
// an unbounded loop would exhaust it. Together with the two callback benchmarks
// above, this PoC consumes well under 200 slots.
func BenchmarkB2NewCallbackCost(b *testing.B) {
	const count = 100
	ptrs := make([]uintptr, count)
	start := time.Now()
	for i := 0; i < count; i++ {
		ptrs[i] = NewCallback(b2Callback)
	}
	elapsed := time.Since(start)
	for i, p := range ptrs {
		if p == 0 {
			b.Fatalf("NewCallback #%d returned 0", i)
		}
	}
	// Override the built-in ns/op: the loop above ran `count` times, not b.N.
	b.ReportMetric(float64(elapsed.Nanoseconds())/count, "ns/op")
	b.ReportMetric(count, "callbacks")
}
