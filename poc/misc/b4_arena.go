package misc

// B4: bump-arena vs make([]byte, n) for 1/16/64 MiB blocks.
//
// Arena mirrors the internal/memarena sketch (ARCH §8): one preallocated slab,
// bump allocation, Reset bulk-invalidates every view. It is the cheapest
// possible shape of the real thing, so the measured delta is the best case the
// real arena can achieve.

import "errors"

var (
	// ErrArenaFull is returned when a bump allocation exceeds the slab.
	ErrArenaFull = errors.New("misc: arena full")
	// ErrBadSize is returned for non-positive allocation sizes.
	ErrBadSize = errors.New("misc: invalid allocation size")
)

// ArenaStats is the observability surface required by ARCH §8.7.
type ArenaStats struct {
	Cap    int
	Used   int
	Peak   int
	Allocs int
}

// Arena is a bump allocator over a single Go-heap slab.
type Arena struct {
	slab   []byte
	off    int
	peak   int
	allocs int
}

// NewArena allocates a slab of size bytes.
func NewArena(size int) *Arena { return &Arena{slab: make([]byte, size)} }

// Alloc returns a non-owning view valid until the next Reset.
func (a *Arena) Alloc(n int) ([]byte, error) {
	if n <= 0 {
		return nil, ErrBadSize
	}
	if a.off+n > len(a.slab) {
		return nil, ErrArenaFull
	}
	b := a.slab[a.off : a.off+n : a.off+n]
	a.off += n
	a.allocs++
	if a.off > a.peak {
		a.peak = a.off
	}
	return b, nil
}

// Reset invalidates every view handed out so far.
func (a *Arena) Reset() { a.off = 0 }

// Stats reports capacity, current use, high-water mark and allocation count.
func (a *Arena) Stats() ArenaStats {
	return ArenaStats{Cap: len(a.slab), Used: a.off, Peak: a.peak, Allocs: a.allocs}
}
