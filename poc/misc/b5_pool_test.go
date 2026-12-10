package misc

import (
	"sync"
	"testing"
)

// B5: bounded tensor pool vs sync.Pool vs fresh allocation.
// Buffers are 64 KiB, the size class of attention scratch in the sketch.

const b5Size = 64 << 10

func BenchmarkB5BoundedPool(b *testing.B) {
	p := NewBoundedPool(b5Size, 8)
	b.SetBytes(b5Size)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf := p.Get()
		buf[0] = byte(i)
		p.Put(buf)
	}
}

func BenchmarkB5SyncPool(b *testing.B) {
	p := &sync.Pool{New: func() any { return make([]byte, b5Size) }}
	b.SetBytes(b5Size)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf := p.Get().([]byte)
		buf[0] = byte(i)
		p.Put(buf)
	}
}

func BenchmarkB5FreshAlloc(b *testing.B) {
	b.SetBytes(b5Size)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf := make([]byte, b5Size)
		buf[0] = byte(i)
	}
}

func BenchmarkB5BoundedPoolParallel(b *testing.B) {
	p := NewBoundedPool(b5Size, 8)
	b.SetBytes(b5Size)
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			buf := p.Get()
			buf[0] = 1
			p.Put(buf)
		}
	})
}

func BenchmarkB5SyncPoolParallel(b *testing.B) {
	p := &sync.Pool{New: func() any { return make([]byte, b5Size) }}
	b.SetBytes(b5Size)
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			buf := p.Get().([]byte)
			buf[0] = 1
			p.Put(buf)
		}
	})
}
