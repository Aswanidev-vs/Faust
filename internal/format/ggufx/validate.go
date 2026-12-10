package ggufx

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"reflect"

	"faust/internal/format"
	"faust/internal/tensor"
	"github.com/abrander/gguf"
)

var (
	// errHeader covers structural header/metadata/shape defects.
	errHeader = errors.New("ggufx: invalid GGUF file")
	// errLimit covers every cap enforced before (or immediately after)
	// trusting a count from the file.
	errLimit = errors.New("ggufx: limit exceeded")
)

// Limits bounds the counts taken from a GGUF header and the names grown while
// parsing it. All three fields must be positive; zero or negative fields fall
// back to DefaultLimits (see normalizeLimits).
type Limits struct {
	MaxTensors   int
	MaxMetadata  int
	MaxNameLen   int // metadata keys and tensor names
	MaxStringLen int // string values (chat templates are legitimately ~12 KB)
	MaxArrayLen  int // entries in one metadata array (128k-token vocabs are normal)
}

// generous enough for current tiny-to-medium models while still preventing a
// hostile 64-bit header count from driving an unbounded make().
var DefaultLimits = Limits{MaxTensors: 100000, MaxMetadata: 100000, MaxNameLen: 1024, MaxStringLen: 16 << 20, MaxArrayLen: 1 << 20}

func normalizeLimits(l Limits) Limits {
	if l.MaxTensors <= 0 {
		l.MaxTensors = DefaultLimits.MaxTensors
	}
	if l.MaxMetadata <= 0 {
		l.MaxMetadata = DefaultLimits.MaxMetadata
	}
	if l.MaxNameLen <= 0 {
		l.MaxNameLen = DefaultLimits.MaxNameLen
	}
	if l.MaxStringLen <= 0 {
		l.MaxStringLen = DefaultLimits.MaxStringLen
	}
	if l.MaxArrayLen <= 0 {
		l.MaxArrayLen = DefaultLimits.MaxArrayLen
	}
	return l
}

// parseHeader reads the 24-byte GGUF prefix without allocating from any
// count in it. This is the security boundary: abrander/gguf's OpenFile calls
// make([]TensorInfo, tensorCount) and make([]byte, stringLength) straight
// from header values, so caps must be applied before it runs (ARCH §6.1).
//
// The byte order is chosen exactly like the pinned library does — the last
// byte of the version field is a big-endian marker (v3 may be BE). Counts are
// then read in that order: whichever order a file declares, both forms are
// subjected to the same checks by the caller. Version 1 stores its two counts
// as u32, versions 2 and 3 as u64.
func parseHeader(hdr []byte) (version int, order binary.ByteOrder, tensorCount, metadataCount uint64, err error) {
	if len(hdr) < 24 {
		// Classify pickle first: a short pickle payload is still pickle.
		if format.Sniff(hdr) == format.Pickle {
			return 0, nil, 0, 0, fmt.Errorf("%w: %w", errHeader, format.ErrPickle)
		}
		return 0, nil, 0, 0, fmt.Errorf("%w: need 24 bytes, got %d", errHeader, len(hdr))
	}
	switch format.Sniff(hdr) {
	case format.Pickle:
		return 0, nil, 0, 0, fmt.Errorf("%w: %w", errHeader, format.ErrPickle)
	case format.GGUF:
		// expected
	default:
		return 0, nil, 0, 0, fmt.Errorf("%w: bad magic %q", errHeader, hdr[:4])
	}

	order = binary.LittleEndian
	if hdr[7] != 0 {
		order = binary.BigEndian
	}
	v := order.Uint32(hdr[4:8])
	if v < 1 || v > 3 {
		return 0, nil, 0, 0, fmt.Errorf("%w: version %d outside 1..3", errHeader, v)
	}

	if v == 1 {
		tensorCount = uint64(order.Uint32(hdr[8:12]))
		metadataCount = uint64(order.Uint32(hdr[12:16]))
	} else {
		tensorCount = order.Uint64(hdr[8:16])
		metadataCount = order.Uint64(hdr[16:24])
	}
	return int(v), order, tensorCount, metadataCount, nil
}

// validateMeta checks metadata that OpenFile has already materialized. It
// cannot prevent the library's internal make() calls, but it enforces the
// same caps on the grown result so a file cannot carry an unbounded number
// of oversized keys/strings past the wrapper.
func validateMeta(m gguf.Metadata, lim Limits) error {
	if len(m) == 0 {
		return fmt.Errorf("%w: no metadata", errHeader)
	}
	if len(m) > lim.MaxMetadata {
		return fmt.Errorf("%w: %d metadata entries > %d", errLimit, len(m), lim.MaxMetadata)
	}
	arch, err := m.String("general.architecture")
	if err != nil || arch == "" {
		return fmt.Errorf("%w: missing or non-string general.architecture", errHeader)
	}
	if a, found := m["general.alignment"]; found {
		v, ok := a.(uint32)
		if !ok || v == 0 || v > 1<<16 || v&(v-1) != 0 {
			return fmt.Errorf("%w: general.alignment must be a uint32 power of two <= 64KiB, got %v", errHeader, a)
		}
	}
	for k, v := range m {
		if len(k) > lim.MaxNameLen {
			return fmt.Errorf("%w: metadata key %q is %d bytes > %d", errLimit, k, len(k), lim.MaxNameLen)
		}
		if err := checkMetaValue(v, lim); err != nil {
			return fmt.Errorf("metadata %q: %w", k, err)
		}
	}
	return nil
}

func checkMetaValue(v any, lim Limits) error {
	if s, ok := v.(string); ok {
		if len(s) > lim.MaxStringLen {
			return fmt.Errorf("%w: string value is %d bytes > %d", errLimit, len(s), lim.MaxStringLen)
		}
		return nil
	}
	// Arrays are returned by the library as concrete slices; reflect keeps
	// this check independent of their element type. Array length has its own
	// cap: a 128k-entry vocab is a normal model, not an attack, while a
	// hostile count is still bounded before it reaches a consumer.
	rv := reflect.ValueOf(v)
	if rv.IsValid() && rv.Kind() == reflect.Slice {
		if rv.Len() > lim.MaxArrayLen {
			return fmt.Errorf("%w: array has %d entries > %d", errLimit, rv.Len(), lim.MaxArrayLen)
		}
		if rv.Type().Elem().Kind() == reflect.String {
			for i := 0; i < rv.Len(); i++ {
				if s := rv.Index(i).String(); len(s) > lim.MaxStringLen {
					return fmt.Errorf("%w: array string %d is %d bytes > %d", errLimit, i, len(s), lim.MaxStringLen)
				}
			}
		}
	}
	return nil
}

// validateTensor performs every per-tensor check and returns a fresh shape,
// the mapped dtype/quant info and the validated byte size. fileLen is the
// size of the file that actually holds t (split models have several). seen
// is shared across all tensors to catch duplicate names.
func validateTensor(t *gguf.TensorInfo, fileLen int64, seen map[string]struct{}, lim Limits) (tensor.Shape, tensor.DType, *tensor.QuantInfo, int64, error) {
	if len(t.Name) > lim.MaxNameLen {
		return nil, 0, nil, 0, fmt.Errorf("%w: tensor name %q is %d bytes > %d", errLimit, t.Name, len(t.Name), lim.MaxNameLen)
	}
	if _, dup := seen[t.Name]; dup {
		return nil, 0, nil, 0, fmt.Errorf("%w: duplicate tensor name %q", errHeader, t.Name)
	}
	seen[t.Name] = struct{}{}

	nd := len(t.Dimensions)
	if nd > 4 {
		return nil, 0, nil, 0, fmt.Errorf("%w: tensor %q has rank %d > 4", errHeader, t.Name, nd)
	}
	shape := make(tensor.Shape, nd)
	numel := uint64(1)
	for i, d := range t.Dimensions {
		if d == 0 || d > math.MaxInt64 {
			return nil, 0, nil, 0, fmt.Errorf("%w: tensor %q dim %d is %d", errHeader, t.Name, i, d)
		}
		hi, lo := bits.Mul64(numel, d)
		if hi != 0 || lo > math.MaxInt64 {
			return nil, 0, nil, 0, fmt.Errorf("%w: tensor %q dimensions overflow int64", errHeader, t.Name)
		}
		numel = lo
		shape[i] = int64(d)
	}

	dt, quant, err := MapGGML(t.Type)
	if err != nil {
		return nil, 0, nil, 0, fmt.Errorf("tensor %q: %w", t.Name, err)
	}

	// Compute the byte count ourselves instead of trusting t.Size(), which
	// silently truncates a non-whole number of quantized blocks.
	blockValues := uint64(t.Type.BlockValues())
	blockBytes := uint64(t.Type.BlockBytes())
	if blockValues == 0 || blockBytes == 0 {
		return nil, 0, nil, 0, fmt.Errorf("%w: tensor %q has no block size", errHeader, t.Name)
	}
	if numel%blockValues != 0 {
		return nil, 0, nil, 0, fmt.Errorf("%w: tensor %q has %d values, not a whole number of %s blocks", errHeader, t.Name, numel, t.Type)
	}
	blocks := numel / blockValues
	if blocks > math.MaxUint64/blockBytes {
		return nil, 0, nil, 0, fmt.Errorf("%w: tensor %q byte size overflows u64", errHeader, t.Name)
	}
	sizeU := blocks * blockBytes
	if sizeU > math.MaxInt64 {
		return nil, 0, nil, 0, fmt.Errorf("%w: tensor %q byte size overflows int64", errHeader, t.Name)
	}
	size := int64(sizeU)

	// Offsets are u64 in GGUF; check the raw offset+size here. The real data
	// offset (header padding + Offset) is only available from a TensorInfo
	// backed by a Reader (DataOffset dereferences its unexported reader), so
	// Open bounds-checks the mapped slice instead.
	if sizeU > math.MaxUint64-t.Offset {
		return nil, 0, nil, 0, fmt.Errorf("%w: tensor %q offset+size overflows u64", errHeader, t.Name)
	}
	if fileLen < 0 || t.Offset > uint64(fileLen) || sizeU > uint64(fileLen)-t.Offset {
		return nil, 0, nil, 0, fmt.Errorf("%w: tensor %q ends past file length %d", errHeader, t.Name, fileLen)
	}
	if t.Offset > math.MaxInt64 {
		return nil, 0, nil, 0, fmt.Errorf("%w: tensor %q offset overflows int64", errHeader, t.Name)
	}
	return shape, dt, quant, size, nil
}

// cloneShape gives each Weight its own shape backing array. Callers may
// mutate the returned Shape without affecting the model or other weights.
func cloneShape(s tensor.Shape) tensor.Shape {
	if s == nil {
		return nil
	}
	out := make(tensor.Shape, len(s))
	copy(out, s)
	return out
}

// cloneValue defensively copies the slice-shaped values the library returns
// for GGUF arrays; scalars and strings are immutable wire values.
func cloneValue(v any) any {
	switch x := v.(type) {
	case []string:
		return append([]string(nil), x...)
	case []bool:
		return append([]bool(nil), x...)
	case []uint8:
		return append([]uint8(nil), x...)
	case []int8:
		return append([]int8(nil), x...)
	case []uint16:
		return append([]uint16(nil), x...)
	case []int16:
		return append([]int16(nil), x...)
	case []uint32:
		return append([]uint32(nil), x...)
	case []int32:
		return append([]int32(nil), x...)
	case []uint64:
		return append([]uint64(nil), x...)
	case []int64:
		return append([]int64(nil), x...)
	case []float32:
		return append([]float32(nil), x...)
	case []float64:
		return append([]float64(nil), x...)
	default:
		return v
	}
}

func cloneMeta(m gguf.Metadata) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = cloneValue(v)
	}
	return out
}
