//go:build linux

package mmapx

import "golang.org/x/sys/unix"

// AdviseRandom hints the kernel that the mapping will be accessed in random
// order, so it can drop read-ahead. This is the madvise path; other platforms
// get a documented no-op (see mmapx_other.go).
func (f *File) AdviseRandom() error {
	if f == nil || f.h == nil || len(f.b) == 0 {
		return nil
	}
	f.h.mu.Lock()
	defer f.h.mu.Unlock()
	if f.h.closed {
		return nil
	}
	return unix.Madvise(f.b, unix.MADV_RANDOM)
}
