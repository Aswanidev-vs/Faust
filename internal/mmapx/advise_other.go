//go:build !linux

package mmapx

// AdviseRandom is a no-op on platforms without madvise: the hint is an
// optimization, never a correctness requirement.
func (f *File) AdviseRandom() error { return nil }
