// Package ggufx is Faust's validation wrapper over the pinned
// github.com/abrander/gguf reader (ARCHITECTURE.md §6.1, R3 §7.2).
//
// The library parses untrusted header counts into slices with unbounded
// make() calls, so this package pre-parses the 24-byte header and enforces
// caps *before* OpenFile. It then re-validates everything the library grew
// (metadata, tensor descriptors, offsets) and exposes only zero-copy weight
// views whose lifetime is the Model handle: Data is invalid after Close.
package ggufx

import (
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"sync"

	"faust/internal/format"
	"faust/internal/mmapx"
	"github.com/abrander/gguf"
)

// Model is a validated GGUF container. It implements format.Store.
type Model struct {
	r       *gguf.Reader
	arch    string
	meta    map[string]any
	weights []format.Weight
	byName  map[string]int
	names   []string
	// maps holds one read-only mapping per tensor file. Tensor data is sliced
	// from these, not from the library: its mmap is Unix-only (mmap_other.go
	// returns ErrUnsupported), while mmapx covers Windows via edsrzf/mmap-go.
	maps map[string]*mmapx.File

	mu     sync.Mutex
	closed bool
}

var _ format.Store = (*Model)(nil)

// Open reads path, enforces lim on the raw GGUF header, and returns a fully
// validated model. Zero or negative limit fields fall back to DefaultLimits.
// Unreadable, truncated, pickle, over-cap or structurally invalid files are
// rejected with an error; no allocation is driven by an unchecked count.
func Open(path string, lim Limits) (*Model, error) {
	lim = normalizeLimits(lim)

	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("ggufx: open %q: %w", path, err)
	}
	var hdr [24]byte
	n, readErr := io.ReadFull(f, hdr[:])
	_, statErr := f.Stat()
	_ = f.Close() // OpenFile reopens the path; do not hold a second handle.
	if statErr != nil {
		return nil, fmt.Errorf("ggufx: stat %q: %w", path, statErr)
	}
	if readErr != nil {
		if format.Sniff(hdr[:n]) == format.Pickle {
			return nil, fmt.Errorf("%w: %w", errHeader, format.ErrPickle)
		}
		return nil, fmt.Errorf("%w: %q is shorter than 24 bytes (got %d)", errHeader, path, n)
	}

	version, _, tensorCount, metadataCount, err := parseHeader(hdr[:])
	if err != nil {
		return nil, err
	}
	if tensorCount == 0 || metadataCount == 0 {
		return nil, fmt.Errorf("%w: tensor count %d and metadata count %d must both be positive", errHeader, tensorCount, metadataCount)
	}
	if tensorCount > uint64(lim.MaxTensors) {
		return nil, fmt.Errorf("%w: header tensor count %d > %d", errLimit, tensorCount, lim.MaxTensors)
	}
	if metadataCount > uint64(lim.MaxMetadata) {
		return nil, fmt.Errorf("%w: header metadata count %d > %d", errLimit, metadataCount, lim.MaxMetadata)
	}

	r, err := gguf.OpenFile(path)
	if err != nil {
		return nil, fmt.Errorf("ggufx: %q: %w", path, err)
	}
	// maps is filled as tensor files are mapped; on any error path both the
	// mappings and the reader handle must be released, or Windows keeps the
	// file locked.
	maps := make(map[string]*mmapx.File)
	ok := false
	defer func() {
		if !ok {
			for _, mf := range maps {
				_ = mf.Close()
			}
			_ = r.Close()
		}
	}()

	if r.Version != version {
		return nil, fmt.Errorf("%w: header version %d, library read %d", errHeader, version, r.Version)
	}
	// Split models append tensors from other files; cap the grown result too.
	if len(r.Tensors) > lim.MaxTensors {
		return nil, fmt.Errorf("%w: %d tensors > %d", errLimit, len(r.Tensors), lim.MaxTensors)
	}
	if len(r.Metadata) > lim.MaxMetadata {
		return nil, fmt.Errorf("%w: %d metadata entries > %d", errLimit, len(r.Metadata), lim.MaxMetadata)
	}
	if err := validateMeta(r.Metadata, lim); err != nil {
		return nil, err
	}
	arch, _ := r.Metadata.String("general.architecture")

	m := &Model{
		r:      r,
		arch:   arch,
		meta:   cloneMeta(r.Metadata),
		byName: make(map[string]int, len(r.Tensors)),
		maps:   maps,
	}
	// Split models place tensors in several files; map each once.
	dataOf := func(p string) ([]byte, error) {
		if mf, found := maps[p]; found {
			return mf.Bytes(), nil
		}
		mf, err := mmapx.Open(p, -1)
		if err != nil {
			return nil, fmt.Errorf("ggufx: map tensor file %q: %w", p, err)
		}
		maps[p] = mf
		return mf.Bytes(), nil
	}
	seen := make(map[string]struct{}, len(r.Tensors))
	for i := range r.Tensors {
		t := &r.Tensors[i]
		p := t.Path()
		if p == "" {
			p = path
		}
		file, err := dataOf(p)
		if err != nil {
			return nil, err
		}
		shape, dt, quant, size, err := validateTensor(t, int64(len(file)), seen, lim)
		if err != nil {
			return nil, err
		}
		off := t.DataOffset()
		if off < 0 || off > int64(len(file)) || size > int64(len(file))-off {
			return nil, fmt.Errorf("%w: tensor %q data [%d,%d) past mapped file length %d",
				errHeader, t.Name, off, off+size, len(file))
		}
		m.weights = append(m.weights, format.Weight{
			Name:  t.Name,
			DType: dt,
			Shape: shape,
			Data:  file[off : off+size : off+size],
			Quant: quant,
		})
		m.names = append(m.names, t.Name)
		m.byName[t.Name] = i
	}
	ok = true
	return m, nil
}

// Arch returns general.architecture, already checked non-empty at Open.
func (m *Model) Arch() string {
	if m == nil {
		return ""
	}
	return m.arch
}

// Meta returns a defensive copy of a metadata value. Slices returned for
// GGUF arrays are copied so callers cannot mutate the model's metadata.
func (m *Model) Meta(key string) (any, bool) {
	if m == nil {
		return nil, false
	}
	v, found := m.meta[key]
	if !found {
		return nil, false
	}
	return cloneValue(v), true
}

// Names returns a fresh slice of tensor names in file order.
func (m *Model) Names() []string {
	if m == nil {
		return nil
	}
	out := make([]string, len(m.names))
	copy(out, m.names)
	return out
}

// Weight implements format.Store. Shape and Quant are fresh copies; Data is
// the shared read-only mmap view and is valid until Close.
func (m *Model) Weight(name string) (format.Weight, bool) {
	if m == nil {
		return format.Weight{}, false
	}
	i, found := m.byName[name]
	if !found {
		return format.Weight{}, false
	}
	w := m.weights[i]
	w.Shape = cloneShape(w.Shape)
	if w.Quant != nil {
		q := *w.Quant
		w.Quant = &q
	}
	return w, true
}

// Weights returns all weights in file order with fresh shape/quant copies.
func (m *Model) Weights() []format.Weight {
	if m == nil {
		return nil
	}
	out := make([]format.Weight, len(m.weights))
	for i, w := range m.weights {
		out[i] = w
		out[i].Shape = cloneShape(w.Shape)
		if w.Quant != nil {
			q := *w.Quant
			out[i].Quant = &q
		}
	}
	return out
}

// Prefault touches every mapped tensor page so the first inference pass
// does not pay demand-paging stalls. It is a no-op after Close.
func (m *Model) Prefault() {
	if m == nil {
		return
	}
	for _, mf := range m.maps {
		mf.Prefault()
	}
}

// Close unmaps the tensor data and closes the file. Weight Data slices are
// invalid afterwards. Close is idempotent.
func (m *Model) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil
	}
	m.closed = true
	var errs []error
	for _, mf := range m.maps {
		errs = append(errs, mf.Close())
	}
	m.maps = nil
	errs = append(errs, m.r.Close())
	if err := errors.Join(errs...); err != nil {
		return fmt.Errorf("ggufx: close: %w", err)
	}
	return nil
}

// MetaKeys returns the metadata key set in sorted order. Dumps and
// architecture discovery need the key inventory without guessing names.
func (m *Model) MetaKeys() []string {
	if m == nil {
		return nil
	}
	out := make([]string, 0, len(m.meta))
	for k := range m.meta {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
