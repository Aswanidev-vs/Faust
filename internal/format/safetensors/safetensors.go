package safetensors

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"sort"
	"strings"

	"faust/internal/format"
	"faust/internal/tensor"
)

// Resource caps applied before trusting untrusted header/index input. The
// header cap matches format.Sniff and nlpodyssey's verified 100_000_000 cap
// expressed as 100 MiB (ARCH §6.3, R3 §3.4).
const (
	maxHeaderSize = 100 << 20
	maxIndexSize  = 100 << 20
	maxTensors    = 1_000_000
)

// Sentinel errors let callers classify failures without string matching.
var (
	// ErrMalformed marks any structural violation of the container format.
	ErrMalformed = errors.New("safetensors: malformed file")
	// ErrUnsupportedDType marks a recognized-but-unrepresentable wire dtype
	// (F4/F6/F8/C64/F64/...) and any unknown dtype.
	ErrUnsupportedDType = errors.New("safetensors: unsupported dtype")
	// ErrDuplicateKey marks a repeated JSON object key, including duplicates
	// inside a tensor descriptor or weight_map.
	ErrDuplicateKey = errors.New("safetensors: duplicate JSON key")
	// ErrDuplicateTensor marks a tensor name claimed by more than one shard.
	ErrDuplicateTensor = errors.New("safetensors: duplicate tensor name")
	// ErrOverlap marks two tensors whose validated byte ranges intersect.
	ErrOverlap = errors.New("safetensors: overlapping tensor data ranges")
	// ErrOverflow marks a shape×dtype byte count that would wrap u64.
	ErrOverflow = errors.New("safetensors: integer overflow")
	// ErrInvalidShape marks a rank/shape-dimension violation (rank must be 1..4).
	ErrInvalidShape = errors.New("safetensors: invalid shape")
	// ErrUnsafePath marks a weight_map shard name that could escape its directory.
	ErrUnsafePath = errors.New("safetensors: unsafe shard path")
)

// dtypeTable maps the Safetensors wire names Faust can represent to a Faust
// DType and its byte size. BOOL is spelled "BOOL" on the wire but "Bool" in
// tensor.DType. U16/U32/U64 are supported by tensor.DType, so they are
// accepted rather than refused (R3 §3.1 full-enum recognition rule).
var dtypeTable = map[string]struct {
	dt   tensor.DType
	size int
}{
	"F32":  {tensor.F32, 4},
	"F16":  {tensor.F16, 2},
	"BF16": {tensor.BF16, 2},
	"I8":   {tensor.I8, 1},
	"I16":  {tensor.I16, 2},
	"I32":  {tensor.I32, 4},
	"I64":  {tensor.I64, 8},
	"U8":   {tensor.U8, 1},
	"U16":  {tensor.U16, 2},
	"U32":  {tensor.U32, 4},
	"U64":  {tensor.U64, 8},
	"BOOL": {tensor.Bool, 1},
}

// MapDType converts a Safetensors wire dtype name into a Faust DType and its
// byte size. Every canonical dtype Faust cannot carry is recognized and
// rejected explicitly: "recognize-and-reject, never assume F32-only" is the
// stated policy (R3 §3.5, §7.1). A dtype of F64 has no tensor.DType at all;
// F4/F6/F8 and C64-family names are likewise outside Faust's dtype set.
func MapDType(wire string) (tensor.DType, int, error) {
	if e, ok := dtypeTable[wire]; ok {
		return e.dt, e.size, nil
	}
	switch {
	case wire == "F64":
		return 0, 0, fmt.Errorf("%w: %q (Faust has no F64 DType)", ErrUnsupportedDType, wire)
	case strings.HasPrefix(wire, "F4"), strings.HasPrefix(wire, "F6"),
		strings.HasPrefix(wire, "F8"), strings.HasPrefix(wire, "C"):
		return 0, 0, fmt.Errorf("%w: %q (sub-byte, F8 or complex types are not Faust dtypes)", ErrUnsupportedDType, wire)
	default:
		return 0, 0, fmt.Errorf("%w: %q", ErrUnsupportedDType, wire)
	}
}

// File is a validated weight container. It holds only borrowed slices into
// the caller's byte buffers: the caller owns those buffers and must keep them
// alive for as long as any Weight is in use. Close is a no-op by design.
type File struct {
	names    []string
	weights  map[string]format.Weight
	metadata map[string]string
}

var _ format.Store = (*File)(nil)

// descriptor is the validated, pre-sliced state of one header tensor. It is
// assembled during parsing and never exposed directly.
type descriptor struct {
	dtype tensor.DType
	shape tensor.Shape
	data  []byte
}

// parsedFile holds the result of parsing one shard's header. Descriptors are
// already zero-copy views into that shard's buffer.
type parsedFile struct {
	descriptors map[string]descriptor
	metadata    map[string]string
}

// Open parses a single Safetensors file over data. Every structural error is
// rejected before any view is handed out. The returned File borrows data.
func Open(data []byte) (*File, error) {
	p, err := parseHeader(data)
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(p.descriptors))
	for name := range p.descriptors {
		names = append(names, name)
	}
	return newFile(p.descriptors, names, p.metadata), nil
}

// OpenIndex resolves a Hugging Face model.safetensors.index.json against a
// map of shard name → shard bytes. Each referenced shard is parsed exactly
// once, shared tensor names are rejected, and every returned Weight.Data
// slices the shard that weight_map assigned to that name. The File borrows
// the shard byte slices; the caller retains ownership.
func OpenIndex(indexJSON []byte, shards map[string][]byte) (*File, error) {
	if len(indexJSON) == 0 {
		return nil, fmt.Errorf("%w: empty index", ErrMalformed)
	}
	if len(indexJSON) > maxIndexSize {
		return nil, fmt.Errorf("%w: index of %d bytes exceeds cap %d", ErrMalformed, len(indexJSON), maxIndexSize)
	}
	if t := bytes.TrimSpace(indexJSON); len(t) == 0 || t[0] != '{' {
		return nil, fmt.Errorf("%w: index must be a JSON object", ErrMalformed)
	}
	if _, err := scanKeys(indexJSON); err != nil {
		return nil, fmt.Errorf("%w: index: %w", ErrMalformed, err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(indexJSON, &raw); err != nil {
		return nil, fmt.Errorf("%w: index JSON: %w", ErrMalformed, err)
	}
	mapRaw, ok := raw["weight_map"]
	if !ok {
		return nil, fmt.Errorf("%w: index has no weight_map", ErrMalformed)
	}
	weightMap, err := decodeStringMap(mapRaw)
	if err != nil {
		return nil, fmt.Errorf("%w: index weight_map: %w", ErrMalformed, err)
	}
	if len(weightMap) == 0 {
		return nil, fmt.Errorf("%w: index weight_map is empty", ErrMalformed)
	}
	if len(weightMap) > maxTensors {
		return nil, fmt.Errorf("%w: index has %d weights, cap is %d", ErrMalformed, len(weightMap), maxTensors)
	}

	names := make([]string, 0, len(weightMap))
	for name := range weightMap {
		names = append(names, name)
	}
	sort.Strings(names)

	parsed := make(map[string]*parsedFile, len(names))
	descs := make(map[string]descriptor, len(names))
	owners := make(map[string]string, len(names))
	for _, name := range names {
		shardName := weightMap[name]
		if err := validateShardPath(shardName); err != nil {
			return nil, err
		}
		p, seen := parsed[shardName]
		if !seen {
			data, present := shards[shardName]
			if !present {
				return nil, fmt.Errorf("%w: shard %q for tensor %q not supplied", ErrMalformed, shardName, name)
			}
			p, err = parseHeader(data)
			if err != nil {
				return nil, fmt.Errorf("%w: shard %q: %w", ErrMalformed, shardName, err)
			}
			parsed[shardName] = p
		}
		d, present := p.descriptors[name]
		if !present {
			return nil, fmt.Errorf("%w: shard %q has no tensor %q", ErrMalformed, shardName, name)
		}
		if owner, claimed := owners[name]; claimed {
			return nil, fmt.Errorf("%w: tensor %q claimed by shards %q and %q", ErrDuplicateTensor, name, owner, shardName)
		}
		owners[name] = shardName
		descs[name] = d
	}

	// A tensor must not exist under the same name in a second shard even if
	// weight_map only points at one of them: that is a corrupt checkpoint.
	shardNames := make([]string, 0, len(parsed))
	for shardName := range parsed {
		shardNames = append(shardNames, shardName)
	}
	sort.Strings(shardNames)
	metadata := make(map[string]string)
	for _, shardName := range shardNames {
		p := parsed[shardName]
		for name := range p.descriptors {
			if owner, claimed := owners[name]; claimed && owner != shardName {
				return nil, fmt.Errorf("%w: tensor %q appears in shards %q and %q", ErrDuplicateTensor, name, owner, shardName)
			}
			owners[name] = shardName
		}
		for key, value := range p.metadata {
			metadata[key] = value
		}
	}
	return newFile(descs, names, metadata), nil
}

// validateShardPath refuses index entries that could escape their directory.
// Subdirectories are allowed, but ".." segments, absolute paths (POSIX,
// Windows drive and UNC) and NUL bytes are not.
func validateShardPath(name string) error {
	if name == "" {
		return fmt.Errorf("%w: empty shard name", ErrUnsafePath)
	}
	if strings.Contains(name, "..") {
		return fmt.Errorf("%w: %q contains \"..\"", ErrUnsafePath, name)
	}
	if strings.ContainsRune(name, 0) {
		return fmt.Errorf("%w: %q contains NUL", ErrUnsafePath, name)
	}
	if strings.HasPrefix(name, "/") || strings.HasPrefix(name, `\`) || filepath.IsAbs(name) {
		return fmt.Errorf("%w: %q is absolute", ErrUnsafePath, name)
	}
	// A drive-relative form such as "C:shard.safetensors" is absolute on the
	// Windows target once joined with a working directory.
	if len(name) >= 2 && name[1] == ':' {
		return fmt.Errorf("%w: %q is a drive path", ErrUnsafePath, name)
	}
	return nil
}

// newFile freezes parse results into a Store. Names are sorted once so lookups
// and iteration are deterministic; Shape is copied so callers cannot mutate
// internal state, while Data remains a borrowed slice (no copy).
func newFile(descs map[string]descriptor, names []string, metadata map[string]string) *File {
	sort.Strings(names)
	md := make(map[string]string, len(metadata))
	for key, value := range metadata {
		md[key] = value
	}
	f := &File{
		names:    append([]string(nil), names...),
		weights:  make(map[string]format.Weight, len(names)),
		metadata: md,
	}
	for _, name := range names {
		d := descs[name]
		shape := make(tensor.Shape, len(d.shape))
		copy(shape, d.shape)
		f.weights[name] = format.Weight{
			Name:  name,
			DType: d.dtype,
			Shape: shape,
			Data:  d.data,
		}
	}
	return f
}

// Names returns a sorted copy of the available tensor names.
func (f *File) Names() []string {
	return append([]string(nil), f.names...)
}

// Weight returns a borrowed view. Data aliases the caller's byte slice and is
// valid until that buffer is released. Shape is freshly copied on every lookup
// so a caller mutating it cannot corrupt the File's metadata; lookups happen
// at graph-build time, never on a kernel hot path.
func (f *File) Weight(name string) (format.Weight, bool) {
	w, ok := f.weights[name]
	if !ok {
		return w, false
	}
	shape := make(tensor.Shape, len(w.Shape))
	copy(shape, w.Shape)
	w.Shape = shape
	return w, true
}

// Metadata returns a copy of the __metadata__ string→string map (merged over
// all shards for an index). Returning a copy keeps internal state private.
func (f *File) Metadata() map[string]string {
	out := make(map[string]string, len(f.metadata))
	for key, value := range f.metadata {
		out[key] = value
	}
	return out
}

// Close is a no-op: the caller owns the byte slices and is responsible for
// their lifetime (mmap unmap, etc.). It exists to satisfy format.Store.
func (f *File) Close() error { return nil }
