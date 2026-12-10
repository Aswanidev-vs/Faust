package misc

import "testing"

// B4: bump-arena vs make for 1/16/64 MiB blocks.
//
// The arena benchmarks measure the steady state (alloc + Reset, no GC pressure
// from new slabs); the make benchmarks measure fresh allocation, which the
// allocs/op column and the GC counters in the output make comparable.

func benchArena(b *testing.B, size int) {
	b.SetBytes(int64(size))
	a := NewArena(size)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := a.Alloc(size); err != nil {
			b.Fatal(err)
		}
		a.Reset()
	}
}

var sinkByte byte

func benchMake(b *testing.B, size int) {
	b.SetBytes(int64(size))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf := make([]byte, size)
		buf[0] = byte(i)
		sinkByte = buf[0] // defeat dead-allocation elimination
	}
}

func BenchmarkB4Arena1MiB(b *testing.B)  { benchArena(b, 1<<20) }
func BenchmarkB4Arena16MiB(b *testing.B) { benchArena(b, 16<<20) }
func BenchmarkB4Arena64MiB(b *testing.B) { benchArena(b, 64<<20) }
func BenchmarkB4Make1MiB(b *testing.B)   { benchMake(b, 1<<20) }
func BenchmarkB4Make16MiB(b *testing.B)  { benchMake(b, 16<<20) }
func BenchmarkB4Make64MiB(b *testing.B)  { benchMake(b, 64<<20) }

func BenchmarkB4ArenaMixed(b *testing.B) {
	// Realistic shape: many small activations inside one big slab, reset per token.
	a := NewArena(64 << 20)
	sizes := []int{4096, 16384, 65536, 262144}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for _, s := range sizes {
			if _, err := a.Alloc(s); err != nil {
				a.Reset()
				if _, err := a.Alloc(s); err != nil {
					b.Fatal(err)
				}
			}
		}
		a.Reset()
	}
}
