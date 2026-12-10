// Package tensorpool recycles fixed-length []float32 activation buffers per
// session (ARCHITECTURE.md §8, docs/contract.md §3).
//
// It deliberately uses a mutex plus a slice stack rather than a buffered
// channel: Phase-0 measured 846 ns/op for the channel pool against 41 ns/op for
// sync.Pool, and a mutex-guarded slice stack keeps sync.Pool's cheap fast path
// while adding the one property sync.Pool cannot give: a hard retention cap.
// Buffers beyond the cap are dropped for the GC, so worst-case retained memory
// is bounded by configuration, not by GC timing.
//
// A Pool is goroutine-safe. Every buffer it hands out is zeroed, and every
// buffer it retains is zeroed, so callers never see another tenant's data.
package tensorpool

import "sync"

// Pool is a bounded, concurrency-safe stack of equal-length float32 buffers.
//
// The zero value is not usable: call New.
type Pool struct {
	mu     sync.Mutex
	elems  int
	limit  int
	stack  [][]float32
	hits   int64
	misses int64
	drops  int64
}

// New returns a Pool of buffers holding elems float32 values each, retaining at
// most limit buffers. It preallocates all limit buffers, zeroed.
func New(elems, limit int) *Pool {
	if elems < 0 {
		elems = 0
	}
	if limit < 0 {
		limit = 0
	}
	p := &Pool{
		elems: elems,
		limit: limit,
		stack: make([][]float32, 0, limit),
	}
	for i := 0; i < limit; i++ {
		p.stack = append(p.stack, make([]float32, elems))
	}
	return p
}

// Get returns a zeroed buffer of the pool's length. A buffer served from the
// stack counts as a hit; an empty pool counts as a miss and allocates.
func (p *Pool) Get() []float32 {
	p.mu.Lock()
	if n := len(p.stack); n > 0 {
		b := p.stack[n-1]
		p.stack = p.stack[:n-1]
		p.hits++
		p.mu.Unlock()
		return b
	}
	p.misses++
	p.mu.Unlock()
	return make([]float32, p.elems)
}

// Put returns b to the pool. A buffer whose length differs from the pool's, or
// one arriving when the pool is already full, is dropped (counted, then left to
// the GC). A retained buffer is zeroed first.
func (p *Pool) Put(b []float32) {
	p.mu.Lock()
	if len(b) != p.elems || len(p.stack) >= p.limit {
		p.drops++
		p.mu.Unlock()
		return
	}
	clear(b)
	p.stack = append(p.stack, b)
	p.mu.Unlock()
}

// Len returns the number of buffers currently retained.
func (p *Pool) Len() int {
	p.mu.Lock()
	n := len(p.stack)
	p.mu.Unlock()
	return n
}

// Stats returns cumulative hits (served from the pool), misses (allocated) and
// drops (returned buffers discarded).
func (p *Pool) Stats() (hits, misses, drops int64) {
	p.mu.Lock()
	hits, misses, drops = p.hits, p.misses, p.drops
	p.mu.Unlock()
	return hits, misses, drops
}
