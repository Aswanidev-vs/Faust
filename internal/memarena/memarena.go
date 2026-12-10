// Package memarena is Faust's bounded, generation-tracked bump allocator
// (ARCHITECTURE.md §8, docs/contract.md §3). One Arena is typically one
// session: it owns a fixed-by-construction cap and hands out 64 B-aligned
// slices carved from slabs. Growth past the cap is an error, never a panic and
// never silent unbounded growth.
//
// An Arena is NOT goroutine-safe. Callers either serialize access or give each
// goroutine/session its own Arena; a mutex on the hottest allocation path in
// the engine would only hide data races.
//
// Memory returned by Alloc/Bytes stays valid until Reset or Free; Reset
// invalidates it in bulk by bumping a generation counter and reusing the slabs.
package memarena

import (
	"errors"
	"unsafe"
)

// Errors returned by Arena methods.
var (
	// ErrCapExceeded reports that a request would grow the Arena past its cap.
	// The Arena is unchanged when it is returned.
	ErrCapExceeded = errors.New("memarena: capacity exceeded")
	// ErrClosed reports use of an Arena after Free.
	ErrClosed = errors.New("memarena: arena closed")
)

const (
	// cacheLine is the default alignment: 64 B on every platform Faust targets
	// (ARCH §8 point 6). SIMD callers may request more via Bytes.
	cacheLine = 64
	// minSlab is the smallest slab the Arena ever allocates.
	minSlab = 4096
)

// Arena is a bump allocator over a slab stack with a hard capacity cap.
//
// The zero value is not usable: call New.
type Arena struct {
	cap          int
	slabs        [][]byte // each slab starts 64 B-aligned; len is its usable size
	slabLen      []int
	capAllocated int // sum of slabLen: never exceeds cap
	cur          int // index of the slab allocations are carved from
	off          int // bump offset inside slabs[cur]
	used         int // bytes handed out since the last Reset, padding included
	gen          uint64
	freed        bool
}

// New returns an Arena whose total slab capacity never exceeds capBytes.
// It allocates nothing up front: slabs are added on demand, each at most
// doubling in size, so a small cap is cheap and a large cap is paid for only
// as it is used.
func New(capBytes int) *Arena {
	if capBytes < 0 {
		capBytes = 0
	}
	return &Arena{cap: capBytes}
}

// Alloc returns n bytes aligned to 64 B (cacheLine).
func (a *Arena) Alloc(n int) ([]byte, error) {
	return a.Bytes(n, cacheLine)
}

// Bytes returns n bytes whose first byte is aligned to align, which must be a
// positive power of two. Alignment above 64 B is supported (SIMD may ask for
// it); the padding it costs is counted in used. Requests that do not fit in the
// cap return ErrCapExceeded and leave the Arena unchanged.
func (a *Arena) Bytes(n, align int) ([]byte, error) {
	if a.freed {
		return nil, ErrClosed
	}
	if n < 0 {
		return nil, errors.New("memarena: negative size")
	}
	if align <= 0 || align&(align-1) != 0 {
		return nil, errors.New("memarena: align must be a positive power of two")
	}
	if n == 0 {
		return []byte{}, nil
	}
	if n > a.cap {
		return nil, ErrCapExceeded
	}

	for {
		if a.cur < len(a.slabs) {
			base := uintptr(unsafe.Pointer(&a.slabs[a.cur][0])) + uintptr(a.off)
			pad := int(-base & uintptr(align-1))
			if pad+n <= a.slabLen[a.cur]-a.off && a.used+pad+n <= a.cap {
				b := a.slabs[a.cur][a.off+pad : a.off+pad+n]
				a.off += pad + n
				a.used += pad + n
				return b, nil
			}
			// This slab is too full or the cap is too close: move on.
			a.cur++
			a.off = 0
			continue
		}

		// No slab has room: add one, bounded by the cap.
		remaining := a.cap - a.capAllocated
		need := n
		if align > cacheLine {
			// Slabs are 64 B-aligned, so only alignment beyond that can pad.
			need = n + align - cacheLine
		}
		if remaining < need {
			return nil, ErrCapExceeded
		}
		size := minSlab
		if len(a.slabs) > 0 {
			size = a.slabLen[len(a.slabs)-1] * 2
		}
		if size > remaining {
			size = remaining
		}
		if size < need {
			size = need
		}
		slab := allocAligned(size, cacheLine)
		a.slabs = append(a.slabs, slab)
		a.slabLen = append(a.slabLen, size)
		a.capAllocated += size
		a.cur = len(a.slabs) - 1
		a.off = 0
	}
}

// allocAligned returns a size-byte slice whose first byte is align-aligned.
func allocAligned(size, align int) []byte {
	raw := make([]byte, size+align)
	skip := int(-uintptr(unsafe.Pointer(&raw[0])) & uintptr(align-1))
	return raw[skip : skip+size]
}

// Reset invalidates every previous allocation, bumps the generation and makes
// all slabs reusable from the start. Slabs are retained: steady-state Reset
// allocates nothing.
func (a *Arena) Reset() {
	if a.freed {
		return
	}
	a.gen++
	a.cur = 0
	a.off = 0
	a.used = 0
}

// Free releases every slab and marks the Arena closed. It is idempotent:
// calling it again is a no-op. Afterwards Alloc/Bytes return ErrClosed and
// Reset does nothing.
func (a *Arena) Free() {
	if a.freed {
		return
	}
	a.freed = true
	a.slabs = nil
	a.slabLen = nil
	a.capAllocated = 0
	a.cur, a.off, a.used = 0, 0, 0
}

// Gen returns the generation counter, incremented by each Reset. Debug builds
// can stamp views with it to catch use-after-reset (ARCH §8 point 5).
func (a *Arena) Gen() uint64 { return a.gen }

// Stats returns bytes handed out since the last Reset (padding included),
// the configured cap, and the number of slabs currently held.
func (a *Arena) Stats() (used, capacity, slabs int) {
	return a.used, a.cap, len(a.slabs)
}
