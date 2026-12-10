package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"sort"

	"faust/internal/tensor"
)

// maxShapeRank is the maximum tensor rank importers accept (ARCH §5.1).
const maxShapeRank = 4

// keyFrame is one open JSON object/array during the token scan. Objects
// remember their keys so a repeat can be rejected; arrays only need to know
// that they are not objects.
type keyFrame struct {
	object    bool
	keys      map[string]struct{}
	expectKey bool
}

// scanKeys streams the JSON with encoding/json's token reader and rejects any
// repeated key at any object depth. A plain map decode silently drops
// duplicates, which would let a later tensor descriptor shadow an earlier one
// (R3 §7.1). It also returns the outermost object's key count so the caller
// can cap it before allocating the decoded map.
func scanKeys(raw []byte) (int, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	var stack []keyFrame
	started, done := false, false
	topKeys := 0
	for {
		tok, err := dec.Token()
		if err == io.EOF {
			if !done {
				return 0, fmt.Errorf("%w: unterminated JSON object", ErrMalformed)
			}
			return topKeys, nil
		}
		if err != nil {
			return 0, fmt.Errorf("%w: JSON token: %w", ErrMalformed, err)
		}
		if done {
			return 0, fmt.Errorf("%w: trailing content after top-level object", ErrMalformed)
		}
		if !started {
			d, ok := tok.(json.Delim)
			if !ok || d != '{' {
				return 0, fmt.Errorf("%w: expected a JSON object", ErrMalformed)
			}
			stack = append(stack, keyFrame{object: true, keys: make(map[string]struct{}), expectKey: true})
			started = true
			continue
		}
		switch t := tok.(type) {
		case json.Delim:
			switch t {
			case '{':
				stack = append(stack, keyFrame{object: true, keys: make(map[string]struct{}), expectKey: true})
			case '[':
				stack = append(stack, keyFrame{object: false})
			case '}', ']':
				if len(stack) == 0 {
					return 0, fmt.Errorf("%w: unexpected delimiter %q", ErrMalformed, t)
				}
				top := stack[len(stack)-1]
				if (t == '}' && !top.object) || (t == ']' && top.object) {
					return 0, fmt.Errorf("%w: mismatched JSON delimiter %q", ErrMalformed, t)
				}
				stack = stack[:len(stack)-1]
				if len(stack) > 0 && stack[len(stack)-1].object {
					stack[len(stack)-1].expectKey = true // child was a complete value
				}
				if len(stack) == 0 {
					done = true
				}
			default:
				return 0, fmt.Errorf("%w: unexpected delimiter %q", ErrMalformed, t)
			}
		case string:
			top := &stack[len(stack)-1]
			if top.object && top.expectKey {
				if _, exists := top.keys[t]; exists {
					return 0, fmt.Errorf("%w: key %q", ErrDuplicateKey, t)
				}
				top.keys[t] = struct{}{}
				top.expectKey = false
				if len(stack) == 1 {
					topKeys++
				}
			} else if top.object {
				top.expectKey = true // a string used as a value
			}
		default:
			// float64 (json numbers), bool or nil are always values.
			top := &stack[len(stack)-1]
			if top.object {
				if top.expectKey {
					return 0, fmt.Errorf("%w: object key is not a string", ErrMalformed)
				}
				top.expectKey = true
			}
		}
	}
}

// span is a validated, non-empty byte range relative to the data section.
type span struct {
	begin uint64
	end   uint64
}

// parseHeader validates a single shard file and prepares zero-copy views into
// data. All checks happen before the descriptors are returned.
func parseHeader(data []byte) (*parsedFile, error) {
	if len(data) < 8 {
		return nil, fmt.Errorf("%w: file shorter than 8-byte length prefix", ErrMalformed)
	}
	n := binary.LittleEndian.Uint64(data[:8])
	if n == 0 {
		return nil, fmt.Errorf("%w: zero header length", ErrMalformed)
	}
	if n > maxHeaderSize {
		return nil, fmt.Errorf("%w: header length %d exceeds cap %d", ErrMalformed, n, maxHeaderSize)
	}
	// len(data) >= 8 here, so the subtraction cannot underflow. Comparing in
	// uint64 avoids an int overflow on 32-bit targets.
	if n > uint64(len(data)-8) {
		return nil, fmt.Errorf("%w: header length %d exceeds file length %d", ErrMalformed, n, len(data))
	}
	hlen := int(n)
	header := data[8 : 8+hlen]
	if header[0] != '{' {
		return nil, fmt.Errorf("%w: header does not begin with '{'", ErrMalformed)
	}
	topKeys, err := scanKeys(header)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrMalformed, err)
	}
	if topKeys > maxTensors {
		return nil, fmt.Errorf("%w: header has %d keys, cap is %d", ErrMalformed, topKeys, maxTensors)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(header, &raw); err != nil {
		return nil, fmt.Errorf("%w: header JSON: %w", ErrMalformed, err)
	}

	out := &parsedFile{descriptors: make(map[string]descriptor, len(raw))}
	if v, ok := raw["__metadata__"]; ok {
		md, err := decodeStringMap(v)
		if err != nil {
			return nil, fmt.Errorf("%w: __metadata__: %w", ErrMalformed, err)
		}
		out.metadata = md
	}

	dataStart := 8 + hlen
	dataLen := uint64(len(data) - dataStart)
	spans := make([]span, 0, len(raw))
	for name, value := range raw {
		if name == "__metadata__" {
			continue
		}
		d, s, err := parseTensor(data, dataStart, dataLen, name, value)
		if err != nil {
			return nil, err
		}
		out.descriptors[name] = d
		if s.end > s.begin {
			spans = append(spans, s)
		}
	}
	if err := checkOverlaps(spans); err != nil {
		return nil, err
	}
	return out, nil
}

// parseTensor validates one descriptor and slices the caller's buffer. Offsets
// are relative to the start of the data section (after 8 + headerLen).
func parseTensor(data []byte, dataStart int, dataLen uint64, name string, value json.RawMessage) (descriptor, span, error) {
	var zero descriptor
	var empty span
	var fields map[string]json.RawMessage
	if err := decodeObject(value, &fields); err != nil {
		return zero, empty, fmt.Errorf("safetensors: tensor %q: %w", name, err)
	}
	dtypeRaw, ok := fields["dtype"]
	if !ok {
		return zero, empty, fmt.Errorf("%w: tensor %q has no dtype", ErrMalformed, name)
	}
	wire, err := decodeString(dtypeRaw)
	if err != nil {
		return zero, empty, fmt.Errorf("%w: tensor %q dtype: %w", ErrMalformed, name, err)
	}
	dt, size, err := MapDType(wire)
	if err != nil {
		return zero, empty, fmt.Errorf("safetensors: tensor %q: %w", name, err)
	}
	shapeRaw, ok := fields["shape"]
	if !ok {
		return zero, empty, fmt.Errorf("%w: tensor %q has no shape", ErrMalformed, name)
	}
	shape, err := parseShape(shapeRaw)
	if err != nil {
		return zero, empty, fmt.Errorf("safetensors: tensor %q: %w", name, err)
	}
	offsetsRaw, ok := fields["data_offsets"]
	if !ok {
		return zero, empty, fmt.Errorf("%w: tensor %q has no data_offsets", ErrMalformed, name)
	}
	begin, end, err := parseOffsets(offsetsRaw)
	if err != nil {
		return zero, empty, fmt.Errorf("safetensors: tensor %q: %w", name, err)
	}
	if end < begin {
		return zero, empty, fmt.Errorf("%w: tensor %q END %d < BEGIN %d", ErrMalformed, name, end, begin)
	}
	if end > dataLen {
		return zero, empty, fmt.Errorf("%w: tensor %q END %d exceeds data length %d", ErrMalformed, name, end, dataLen)
	}
	need, err := byteCount(shape, uint64(size))
	if err != nil {
		return zero, empty, fmt.Errorf("safetensors: tensor %q: %w", name, err)
	}
	if need != end-begin {
		return zero, empty, fmt.Errorf("%w: tensor %q: offsets [%d,%d] hold %d bytes, shape×dtype needs %d",
			ErrMalformed, name, begin, end, end-begin, need)
	}
	d := descriptor{
		dtype: dt,
		shape: shape,
		data:  data[dataStart+int(begin) : dataStart+int(end)],
	}
	return d, span{begin: begin, end: end}, nil
}

// decodeObject requires a JSON object; json.Unmarshal of `null` into a map
// would otherwise succeed with a nil map and hide a malformed descriptor.
func decodeObject(raw json.RawMessage, dst *map[string]json.RawMessage) error {
	t := bytes.TrimSpace(raw)
	if len(t) == 0 || t[0] != '{' {
		return fmt.Errorf("%w: expected JSON object, got %q", ErrMalformed, preview(t))
	}
	if err := json.Unmarshal(t, dst); err != nil {
		return fmt.Errorf("%w: %w", ErrMalformed, err)
	}
	return nil
}

// decodeString requires a JSON string; json.Unmarshal of `null` into a string
// would otherwise succeed with an empty value.
func decodeString(raw json.RawMessage) (string, error) {
	t := bytes.TrimSpace(raw)
	if len(t) == 0 || t[0] != '"' {
		return "", fmt.Errorf("%w: expected JSON string, got %q", ErrMalformed, preview(t))
	}
	var s string
	if err := json.Unmarshal(t, &s); err != nil {
		return "", fmt.Errorf("%w: %w", ErrMalformed, err)
	}
	return s, nil
}

func decodeStringMap(raw json.RawMessage) (map[string]string, error) {
	var fields map[string]json.RawMessage
	if err := decodeObject(raw, &fields); err != nil {
		return nil, err
	}
	out := make(map[string]string, len(fields))
	for key, value := range fields {
		s, err := decodeString(value)
		if err != nil {
			return nil, fmt.Errorf("key %q: %w", key, err)
		}
		out[key] = s
	}
	return out, nil
}

// parseShape accepts a rank 1..4 array of non-negative integers. Dims are
// checked against MaxInt64 because tensor.Shape stores int64.
func parseShape(raw json.RawMessage) (tensor.Shape, error) {
	t := bytes.TrimSpace(raw)
	if len(t) == 0 || t[0] != '[' {
		return nil, fmt.Errorf("%w: shape is not a JSON array, got %q", ErrInvalidShape, preview(t))
	}
	var dims []json.RawMessage
	if err := json.Unmarshal(t, &dims); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidShape, err)
	}
	if len(dims) < 1 || len(dims) > maxShapeRank {
		return nil, fmt.Errorf("%w: rank %d is outside 1..%d", ErrInvalidShape, len(dims), maxShapeRank)
	}
	out := make(tensor.Shape, len(dims))
	for i, d := range dims {
		v := bytes.TrimSpace(d)
		if len(v) == 0 || v[0] < '0' || v[0] > '9' {
			return nil, fmt.Errorf("%w: dim %d is not a non-negative integer, got %q", ErrInvalidShape, i, preview(v))
		}
		var u uint64
		if err := json.Unmarshal(v, &u); err != nil {
			return nil, fmt.Errorf("%w: dim %d: %w", ErrInvalidShape, i, err)
		}
		if u > math.MaxInt64 {
			return nil, fmt.Errorf("%w: dim %d = %d overflows int64", ErrOverflow, i, u)
		}
		out[i] = int64(u)
	}
	return out, nil
}

// parseOffsets requires exactly two non-negative integer endpoints.
func parseOffsets(raw json.RawMessage) (uint64, uint64, error) {
	t := bytes.TrimSpace(raw)
	if len(t) == 0 || t[0] != '[' {
		return 0, 0, fmt.Errorf("%w: data_offsets is not a JSON array, got %q", ErrMalformed, preview(t))
	}
	var vals []json.RawMessage
	if err := json.Unmarshal(t, &vals); err != nil {
		return 0, 0, fmt.Errorf("%w: data_offsets: %w", ErrMalformed, err)
	}
	if len(vals) != 2 {
		return 0, 0, fmt.Errorf("%w: data_offsets has %d entries, want 2", ErrMalformed, len(vals))
	}
	parse := func(v json.RawMessage) (uint64, error) {
		s := bytes.TrimSpace(v)
		if len(s) == 0 || s[0] < '0' || s[0] > '9' {
			return 0, fmt.Errorf("%w: data_offsets entry %q is not a non-negative integer", ErrMalformed, preview(s))
		}
		var u uint64
		if err := json.Unmarshal(s, &u); err != nil {
			return 0, fmt.Errorf("%w: %w", ErrMalformed, err)
		}
		return u, nil
	}
	begin, err := parse(vals[0])
	if err != nil {
		return 0, 0, err
	}
	end, err := parse(vals[1])
	if err != nil {
		return 0, 0, err
	}
	return begin, end, nil
}

// byteCount computes shape product × element size with a check before every
// u64 multiplication. A wrapping product could make a corrupt offset appear
// consistent and let a view escape its bounds.
func byteCount(shape tensor.Shape, elemSize uint64) (uint64, error) {
	n := uint64(1)
	for i, d := range shape {
		u := uint64(d) // parseShape has rejected negative dims
		if u != 0 && n > math.MaxUint64/u {
			return 0, fmt.Errorf("%w: element count at dim %d", ErrOverflow, i)
		}
		n *= u
	}
	if elemSize != 0 && n > math.MaxUint64/elemSize {
		return 0, fmt.Errorf("%w: byte count", ErrOverflow)
	}
	return n * elemSize, nil
}

// checkOverlaps sorts the validated non-empty ranges and rejects any range
// starting before the furthest end seen so far. Zero-length tensors are
// excluded by the caller: they cannot overlap anything.
func checkOverlaps(spans []span) error {
	if len(spans) < 2 {
		return nil
	}
	sort.Slice(spans, func(i, j int) bool {
		if spans[i].begin == spans[j].begin {
			return spans[i].end < spans[j].end
		}
		return spans[i].begin < spans[j].begin
	})
	maxEnd := spans[0].end
	for _, s := range spans[1:] {
		if s.begin < maxEnd {
			return fmt.Errorf("%w: [%d,%d) intersects an earlier range ending at %d", ErrOverlap, s.begin, s.end, maxEnd)
		}
		if s.end > maxEnd {
			maxEnd = s.end
		}
	}
	return nil
}

func preview(raw []byte) string {
	const limit = 32
	if len(raw) > limit {
		raw = raw[:limit]
	}
	return string(raw)
}
