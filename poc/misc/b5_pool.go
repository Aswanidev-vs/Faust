package misc

// B5: bounded tensor pool vs sync.Pool vs fresh allocation.
//
// BoundedPool mirrors the internal/tensorpool contract (ARCH §8.4, R4 §7.2):
// a hard cap, Get returns a zeroed buffer, and an excess Put *drops* the buffer
// for the GC instead of growing retention. sync.Pool has no such bound and may
// evict silently at any GC.

import "sync/atomic"

// BoundedPool is a fixed-capacity free list of equally sized byte buffers.
type BoundedPool struct {
	ch    chan []byte
	size  int
	hits  int64
	miss  int64
	drops int64
}

// NewBoundedPool preallocates limit buffers of size bytes.
func NewBoundedPool(size, limit int) *BoundedPool {
	p := &BoundedPool{ch: make(chan []byte, limit), size: size}
	for i := 0; i < limit; i++ {
		p.ch <- make([]byte, size)
	}
	return p
}

// Get returns a zeroed buffer, allocating only when the pool is empty.
func (p *BoundedPool) Get() []byte {
	select {
	case b := <-p.ch:
		atomic.AddInt64(&p.hits, 1)
		clear(b) // pooled memory is never assumed clean
		return b
	default:
		atomic.AddInt64(&p.miss, 1)
		return make([]byte, p.size)
	}
}

// Put returns b to the pool, or drops it when the pool is full.
func (p *BoundedPool) Put(b []byte) {
	if cap(b) < p.size {
		return
	}
	select {
	case p.ch <- b[:p.size]:
	default:
		atomic.AddInt64(&p.drops, 1)
	}
}

// Stats reports hits, misses and dropped buffers.
func (p *BoundedPool) Stats() (hits, miss, drops int64) {
	return atomic.LoadInt64(&p.hits), atomic.LoadInt64(&p.miss), atomic.LoadInt64(&p.drops)
}

// Len is the number of buffers currently retained (always <= limit).
func (p *BoundedPool) Len() int { return len(p.ch) }
