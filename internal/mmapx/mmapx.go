// Package mmapx wraps github.com/edsrzf/mmap-go for Faust's weight residency
// (ARCHITECTURE.md §6.4, §8). Mapped bytes are outside GOMEMLIMIT, so Faust
// bounds them itself: Open refuses any file larger than the caller's budget.
//
// A File is read-only. Bytes() must not be used after Close: the mapping is
// gone and the slice would point at unmapped memory. A runtime.AddCleanup is
// installed as a safety net for a forgotten Close, never as the primary
// release path (ARCH §8 point 5).
package mmapx

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"sync"

	mmap "github.com/edsrzf/mmap-go"
)

// ErrTooBig reports that a file exceeds maxBytes or cannot be addressed as a
// Go slice on this platform. It is matched with errors.Is.
var ErrTooBig = errors.New("mmapx: file too big")

// maxInt is the largest slice length Go can represent on this platform.
const maxInt = int64(int(^uint(0) >> 1))

// File is a read-only memory mapping of a file.
type File struct {
	h *handle
	b []byte
}

// handle owns the OS resources. It is shared between File and the cleanup
// registered with runtime.AddCleanup, which is why release is guarded by a
// mutex and a closed flag: Close and the cleanup can both reach it, and only
// one of them may unmap.
type handle struct {
	mu     sync.Mutex
	f      *os.File
	m      mmap.MMap
	closed bool
}

func (h *handle) close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return nil
	}
	h.closed = true
	var err error
	if h.m != nil {
		if e := h.m.Unmap(); e != nil {
			err = e
		}
		h.m = nil
	}
	if h.f != nil {
		if e := h.f.Close(); e != nil && err == nil {
			err = e
		}
		h.f = nil
	}
	return err
}

// Open maps path read-only. A file larger than maxBytes is refused with
// ErrTooBig before any mapping is attempted; a negative maxBytes means no
// budget. Files that cannot be addressed as a Go slice are refused too.
func Open(path string, maxBytes int64) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	size := fi.Size()
	if maxBytes >= 0 && size > maxBytes {
		f.Close()
		return nil, fmt.Errorf("%w: %d bytes exceeds maxBytes %d", ErrTooBig, size, maxBytes)
	}
	if size > maxInt {
		f.Close()
		return nil, fmt.Errorf("%w: %d bytes exceeds maxInt %d", ErrTooBig, size, maxInt)
	}
	var m mmap.MMap
	if size > 0 {
		if m, err = mmap.Map(f, mmap.RDONLY, 0); err != nil {
			f.Close()
			return nil, err
		}
	}
	h := &handle{f: f, m: m}
	fh := &File{h: h, b: m}
	// h is a distinct object from fh, which AddCleanup requires.
	runtime.AddCleanup(fh, func(h *handle) { _ = h.close() }, h)
	return fh, nil
}

// Bytes returns the mapped contents. It is empty for an empty file. The slice
// is valid only until Close.
func (f *File) Bytes() []byte { return f.b }

// Len returns the mapped length in bytes.
func (f *File) Len() int { return len(f.b) }

// Prefault touches every page of the mapping, in parallel, so the first
// inference pass does not pay demand-paging stalls (measured ~30s on a
// ~1GB GGUF under Windows file-backed sections). Prefault is a no-op for
// empty mappings and may be called repeatedly.
func (f *File) Prefault() {
	if f == nil || len(f.b) == 0 {
		return
	}
	const pageSize = 4096
	pages := (len(f.b) + pageSize - 1) / pageSize
	workers := runtime.NumCPU()
	if workers > 16 {
		workers = 16
	}
	if workers <= 1 || pages < workers {
		var sum byte
		for i := 0; i < len(f.b); i += pageSize {
			sum += f.b[i]
		}
		runtime.KeepAlive(sum)
		return
	}
	per := (pages + workers - 1) / workers
	var wg sync.WaitGroup
	for wi := 0; wi < workers; wi++ {
		start := wi * per * pageSize
		if start >= len(f.b) {
			break
		}
		end := min(start+per*pageSize, len(f.b))
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			var sum byte
			for i := start; i < end; i += pageSize {
				sum += f.b[i]
			}
			runtime.KeepAlive(sum)
		}(start, end)
	}
	wg.Wait()
}

// Close unmaps the file and releases its descriptor. It is idempotent: later
// calls are no-ops returning nil.
func (f *File) Close() error {
	if f == nil || f.h == nil {
		return nil
	}
	return f.h.close()
}
