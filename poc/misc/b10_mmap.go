package misc

// B10: mmap-backed reads vs os.ReadFile for a large weights-like file.
//
// Three access patterns are compared on the same file:
//   - mmap first-touch: map, then sum every 4 KiB page once (page-fault cost)
//   - mmap sequential:  map, then stream the whole mapping
//   - os.ReadFile:     read the whole file into the Go heap, then stream it
//
// Windows implementation path (mmap-go v1.2.0, mmap_windows.go, verbatim):
// CreateFileMapping -> MapViewOfFile, and on release FlushViewOfFile ->
// UnmapViewOfFile -> CloseHandle. Mapped memory is outside GOMEMLIMIT
// accounting (R4 §2.1), which is why Faust must bound it itself (ARCH §8.4).

import (
	"os"

	"github.com/edsrzf/mmap-go"
)

// MapSize is the size of the synthetic weights file written by the harness.
const MapSize = 256 << 20 // 256 MiB

// WriteWeightsFile creates a deterministic 256 MiB file at path.
func WriteWeightsFile(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	const chunk = 1 << 20
	buf := make([]byte, chunk)
	for i := range buf {
		buf[i] = byte(i * 31)
	}
	for written := 0; written < MapSize; written += chunk {
		if _, err := f.Write(buf); err != nil {
			return err
		}
	}
	return f.Sync()
}

// MMapFirstTouch maps path and reads the first byte of every 4 KiB page,
// which is the first-token page-fault cost the loader pays.
func MMapFirstTouch(path string) (uint64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	m, err := mmap.Map(f, mmap.RDONLY, 0)
	if err != nil {
		return 0, err
	}
	defer m.Unmap()

	var sum uint64
	const page = 4096
	for off := 0; off < len(m); off += page {
		sum += uint64(m[off])
	}
	return sum, nil
}

// MMapSequential maps path and streams the whole mapping byte by byte.
func MMapSequential(path string) (uint64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	m, err := mmap.Map(f, mmap.RDONLY, 0)
	if err != nil {
		return 0, err
	}
	defer m.Unmap()

	var sum uint64
	for _, b := range m {
		sum += uint64(b)
	}
	return sum, nil
}

// ReadFileSequential reads path into the Go heap and streams it.
func ReadFileSequential(path string) (uint64, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	var sum uint64
	for _, v := range b {
		sum += uint64(v)
	}
	return sum, nil
}
