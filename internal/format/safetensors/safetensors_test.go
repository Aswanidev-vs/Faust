package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"

	"faust/internal/tensor"
)

// tensorSpec is the in-test builder's input for one tensor.
type tensorSpec struct {
	name  string
	dtype string
	shape []uint64
	data  []byte
}

type headerEntry struct {
	DType       string    `json:"dtype"`
	Shape       []uint64  `json:"shape"`
	DataOffsets [2]uint64 `json:"data_offsets"`
}

// testHelper is satisfied by both *testing.T and *testing.F, so the fixture
// builder can be reused for unit seeds and fuzz seeds.
type testHelper interface {
	Helper()
	Fatalf(string, ...any)
}

// buildFile constructs a valid single-file fixture: LE header length, JSON
// header, then concatenated tensor payloads in spec order.
func buildFile(t testHelper, specs []tensorSpec, metadata map[string]string) []byte {
	t.Helper()
	fields := make(map[string]any, len(specs)+1)
	if len(metadata) > 0 {
		fields["__metadata__"] = metadata
	}
	var payload []byte
	for _, s := range specs {
		begin := uint64(len(payload))
		payload = append(payload, s.data...)
		fields[s.name] = headerEntry{
			DType:       s.dtype,
			Shape:       s.shape,
			DataOffsets: [2]uint64{begin, uint64(len(payload))},
		}
	}
	header, err := json.Marshal(fields)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	return rawFile(string(header), payload)
}

// rawFile builds a container from an already-formed header string and payload.
func rawFile(header string, payload []byte) []byte {
	out := make([]byte, 8)
	binary.LittleEndian.PutUint64(out, uint64(len(header)))
	out = append(out, header...)
	return append(out, payload...)
}

func fileDataStart(file []byte) int {
	return 8 + int(binary.LittleEndian.Uint64(file[:8]))
}

func f32Bytes(n int) []byte { return make([]byte, 4*n) }

func TestOpenValidAndZeroCopy(t *testing.T) {
	metadata := map[string]string{"format": "faust-test", "source": "synthetic"}
	file := buildFile(t, []tensorSpec{
		{name: "w", dtype: "F32", shape: []uint64{2, 2}, data: []byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
		{name: "bias", dtype: "I8", shape: []uint64{3}, data: []byte{9, 8, 7}},
		{name: "flag", dtype: "BOOL", shape: []uint64{2}, data: []byte{1, 0}},
	}, metadata)
	// Padding after the last tensor is tolerated: validation requires END to
	// fit inside the data region, not to equal its length.
	file = append(file, 0xAA, 0xBB)

	f, err := Open(file)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if got, want := f.Names(), []string{"bias", "flag", "w"}; !equalStrings(got, want) {
		t.Fatalf("Names() = %v, want %v", got, want)
	}
	// Mutating the returned name list must not alter internal order.
	names := f.Names()
	names[0] = "corrupt"
	if got, want := f.Names(), []string{"bias", "flag", "w"}; !equalStrings(got, want) {
		t.Fatalf("Names() after caller mutation = %v", got)
	}

	w, ok := f.Weight("w")
	if !ok {
		t.Fatal("w missing")
	}
	if w.DType != tensor.F32 || len(w.Shape) != 2 || w.Shape[0] != 2 || w.Shape[1] != 2 {
		t.Fatalf("w metadata = %v %v", w.DType, w.Shape)
	}
	start := fileDataStart(file)
	if len(w.Data) != 16 || &w.Data[0] != &file[start] {
		t.Fatal("w.Data is not a zero-copy view into the caller's slice")
	}
	if w.Data[15] != 15 {
		t.Fatalf("w.Data[15] = %d", w.Data[15])
	}
	// Shape is a fresh copy: mutating it must not affect later lookups.
	w.Shape[0] = 99
	w2, _ := f.Weight("w")
	if w2.Shape[0] != 2 {
		t.Fatal("Weight leaked its Shape slice")
	}
	// Data remains borrowed: input mutation is visible through the view.
	file[start] = 0x7F
	w3, _ := f.Weight("w")
	if w3.Data[0] != 0x7F {
		t.Fatal("Weight.Data is a copy, expected zero-copy view")
	}

	bias, ok := f.Weight("bias")
	if !ok || bias.DType != tensor.I8 || len(bias.Data) != 3 || &bias.Data[0] != &file[start+16] {
		t.Fatalf("bias = %v, ok=%v", bias, ok)
	}
	flag, ok := f.Weight("flag")
	if !ok || flag.DType != tensor.Bool || len(flag.Data) != 2 || &flag.Data[0] != &file[start+19] {
		t.Fatalf("flag = %v, ok=%v", flag, ok)
	}
	if _, ok := f.Weight("missing"); ok {
		t.Fatal("unknown weight reported as present")
	}

	gotMD := f.Metadata()
	if len(gotMD) != 2 || gotMD["format"] != "faust-test" || gotMD["source"] != "synthetic" {
		t.Fatalf("Metadata() = %v", gotMD)
	}
	gotMD["format"] = "changed"
	if f.Metadata()["format"] != "faust-test" {
		t.Fatal("Metadata leaked its map")
	}
	if err := f.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestOpenEmptyTensorAndNoMetadata(t *testing.T) {
	file := buildFile(t, []tensorSpec{
		{name: "empty", dtype: "F32", shape: []uint64{0}, data: nil},
		{name: "x", dtype: "F16", shape: []uint64{1}, data: []byte{1, 2}},
	}, nil)
	f, err := Open(file)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	w, ok := f.Weight("empty")
	if !ok || len(w.Data) != 0 {
		t.Fatalf("empty tensor = %v, ok=%v", w, ok)
	}
	if md := f.Metadata(); len(md) != 0 {
		t.Fatalf("Metadata() = %v, want empty", md)
	}
}

func TestMapDType(t *testing.T) {
	supported := []struct {
		wire string
		dt   tensor.DType
		size int
	}{
		{"F32", tensor.F32, 4}, {"F16", tensor.F16, 2}, {"BF16", tensor.BF16, 2},
		{"I8", tensor.I8, 1}, {"I16", tensor.I16, 2}, {"I32", tensor.I32, 4}, {"I64", tensor.I64, 8},
		{"U8", tensor.U8, 1}, {"U16", tensor.U16, 2}, {"U32", tensor.U32, 4}, {"U64", tensor.U64, 8},
		{"BOOL", tensor.Bool, 1},
	}
	for _, s := range supported {
		dt, size, err := MapDType(s.wire)
		if err != nil || dt != s.dt || size != s.size || size != dt.Size() {
			t.Errorf("MapDType(%q) = %v,%d,%v", s.wire, dt, size, err)
		}
	}
	for _, wire := range []string{"F64", "F8_E4M3", "F8_E5M2", "F4_E2M1", "F6_E2M3", "C64", "C128", "BOGUS", "f32", ""} {
		if _, _, err := MapDType(wire); !errors.Is(err, ErrUnsupportedDType) {
			t.Errorf("MapDType(%q) error = %v, want ErrUnsupportedDType", wire, err)
		}
	}
}

func TestOpenValidation(t *testing.T) {
	valid4 := f32Bytes(1)
	cases := []struct {
		name string
		data []byte
		want error
	}{
		{"short file", make([]byte, 7), ErrMalformed},
		{"zero header length", make([]byte, 8), ErrMalformed},
		{"header over cap", headerLengthOnly(maxHeaderSize + 1), ErrMalformed},
		{"header longer than file", rawFile(strings.Repeat(" ", 100), nil)[:20], ErrMalformed},
		{"header not object", rawFile("[1,2]", valid4), ErrMalformed},
		{"invalid JSON", rawFile(`{"w":`, valid4), ErrMalformed},
		{"trailing garbage", rawFile(`{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}} junk`, valid4), ErrMalformed},
		{"duplicate top-level key", rawFile(`{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, valid4), ErrDuplicateKey},
		{"duplicate escaped top-level key", rawFile(`{"\u0077":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, valid4), ErrDuplicateKey},
		{"duplicate descriptor key", rawFile(`{"w":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, valid4), ErrDuplicateKey},
		{"duplicate metadata key", rawFile(`{"__metadata__":{"a":"x","a":"y"},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, valid4), ErrDuplicateKey},
		{"metadata not object", rawFile(`{"__metadata__":"x","w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, valid4), ErrMalformed},
		{"metadata value not string", rawFile(`{"__metadata__":{"a":1},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, valid4), ErrMalformed},
		{"descriptor not object", rawFile(`{"w":null}`, valid4), ErrMalformed},
		{"missing dtype", rawFile(`{"w":{"shape":[1],"data_offsets":[0,4]}}`, valid4), ErrMalformed},
		{"missing shape", rawFile(`{"w":{"dtype":"F32","data_offsets":[0,4]}}`, valid4), ErrMalformed},
		{"missing offsets", rawFile(`{"w":{"dtype":"F32","shape":[1]}}`, valid4), ErrMalformed},
		{"dtype not string", rawFile(`{"w":{"dtype":32,"shape":[1],"data_offsets":[0,4]}}`, valid4), ErrMalformed},
		{"unsupported F64", rawFile(`{"w":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}`, make([]byte, 8)), ErrUnsupportedDType},
		{"unsupported F8", rawFile(`{"w":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]}}`, []byte{0}), ErrUnsupportedDType},
		{"unsupported C64", rawFile(`{"w":{"dtype":"C64","shape":[1],"data_offsets":[0,8]}}`, make([]byte, 8)), ErrUnsupportedDType},
		{"unknown dtype", rawFile(`{"w":{"dtype":"XYZ","shape":[1],"data_offsets":[0,4]}}`, valid4), ErrUnsupportedDType},
		{"shape rank 0", rawFile(`{"w":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}`, valid4), ErrInvalidShape},
		{"shape rank 5", rawFile(`{"w":{"dtype":"F32","shape":[1,1,1,1,1],"data_offsets":[0,4]}}`, valid4), ErrInvalidShape},
		{"shape not array", rawFile(`{"w":{"dtype":"F32","shape":"1","data_offsets":[0,4]}}`, valid4), ErrInvalidShape},
		{"negative dim", rawFile(`{"w":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}`, valid4), ErrInvalidShape},
		{"fractional dim", rawFile(`{"w":{"dtype":"F32","shape":[1.5],"data_offsets":[0,4]}}`, valid4), ErrInvalidShape},
		{"null dim", rawFile(`{"w":{"dtype":"F32","shape":[null],"data_offsets":[0,4]}}`, valid4), ErrInvalidShape},
		{"dim over int64", rawFile(`{"w":{"dtype":"F32","shape":[18446744073709551615],"data_offsets":[0,4]}}`, valid4), ErrOverflow},
		{"shape product overflow", rawFile(`{"w":{"dtype":"F32","shape":[9223372036854775807,2],"data_offsets":[0,4]}}`, valid4), ErrOverflow},
		{"offsets too short", rawFile(`{"w":{"dtype":"F32","shape":[1],"data_offsets":[0]}}`, valid4), ErrMalformed},
		{"offsets too long", rawFile(`{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4,8]}}`, valid4), ErrMalformed},
		{"negative offset", rawFile(`{"w":{"dtype":"F32","shape":[1],"data_offsets":[-1,4]}}`, valid4), ErrMalformed},
		{"null offset", rawFile(`{"w":{"dtype":"F32","shape":[1],"data_offsets":[null,4]}}`, valid4), ErrMalformed},
		{"end before begin", rawFile(`{"w":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}`, valid4), ErrMalformed},
		{"end past data", rawFile(`{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,100]}}`, valid4), ErrMalformed},
		{"size mismatch", rawFile(`{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}`, valid4), ErrMalformed},
		{"overlap", rawFile(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}`, make([]byte, 6)), ErrOverlap},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := Open(tc.data)
			if err == nil {
				t.Fatalf("Open succeeded, want %v", tc.want)
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("Open error = %v, want errors.Is(_, %v)", err, tc.want)
			}
			if f != nil {
				t.Fatal("Open returned a non-nil File on error")
			}
		})
	}
}

func headerLengthOnly(n uint64) []byte {
	out := make([]byte, 8)
	binary.LittleEndian.PutUint64(out, n)
	return out
}

func TestOpenIndex(t *testing.T) {
	shardA := buildFile(t, []tensorSpec{
		{name: "a", dtype: "F32", shape: []uint64{2}, data: []byte{0, 0, 0, 0, 1, 0, 0, 0}},
	}, map[string]string{"src": "A"})
	shardB := buildFile(t, []tensorSpec{
		{name: "b", dtype: "I8", shape: []uint64{3}, data: []byte{7, 8, 9}},
		{name: "c", dtype: "F16", shape: []uint64{1, 1}, data: []byte{1, 2}},
	}, map[string]string{"src": "B", "note": "sharded"})
	index := rawIndex(`{"metadata":{"total_size":13},"weight_map":{"a":"a.safetensors","b":"b.safetensors","c":"b.safetensors"}}`)
	shards := map[string][]byte{"a.safetensors": shardA, "b.safetensors": shardB}

	f, err := OpenIndex(index, shards)
	if err != nil {
		t.Fatalf("OpenIndex: %v", err)
	}
	if got, want := f.Names(), []string{"a", "b", "c"}; !equalStrings(got, want) {
		t.Fatalf("Names() = %v, want %v", got, want)
	}
	a, ok := f.Weight("a")
	startA := fileDataStart(shardA)
	if !ok || a.DType != tensor.F32 || len(a.Data) != 8 || &a.Data[0] != &shardA[startA] {
		t.Fatalf("a = %v, ok=%v", a, ok)
	}
	b, ok := f.Weight("b")
	startB := fileDataStart(shardB)
	if !ok || b.DType != tensor.I8 || len(b.Data) != 3 || &b.Data[0] != &shardB[startB] {
		t.Fatalf("b = %v, ok=%v", b, ok)
	}
	c, ok := f.Weight("c")
	if !ok || c.DType != tensor.F16 || len(c.Shape) != 2 || c.Shape[1] != 1 ||
		len(c.Data) != 2 || &c.Data[0] != &shardB[startB+3] {
		t.Fatalf("c = %v, ok=%v", c, ok)
	}
	if md := f.Metadata(); md["src"] != "B" || md["note"] != "sharded" {
		t.Fatalf("Metadata() = %v", md)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func rawIndex(s string) []byte { return []byte(s) }

func TestOpenIndexValidation(t *testing.T) {
	good := buildFile(t, []tensorSpec{
		{name: "x", dtype: "F32", shape: []uint64{1}, data: f32Bytes(1)},
	}, nil)
	other := buildFile(t, []tensorSpec{
		{name: "y", dtype: "F32", shape: []uint64{1}, data: f32Bytes(1)},
	}, nil)
	both := buildFile(t, []tensorSpec{
		{name: "x", dtype: "F32", shape: []uint64{1}, data: f32Bytes(1)},
		{name: "y", dtype: "F32", shape: []uint64{1}, data: f32Bytes(1)},
	}, nil)
	shards := map[string][]byte{"good.safetensors": good, "other.safetensors": other, "both.safetensors": both}

	cases := []struct {
		name   string
		index  []byte
		shards map[string][]byte
		want   error
	}{
		{"empty index", nil, shards, ErrMalformed},
		{"index not object", rawIndex(`[1]`), shards, ErrMalformed},
		{"missing weight_map", rawIndex(`{"metadata":{"total_size":4}}`), shards, ErrMalformed},
		{"weight_map not object", rawIndex(`{"weight_map":"x"}`), shards, ErrMalformed},
		{"empty weight_map", rawIndex(`{"weight_map":{}}`), shards, ErrMalformed},
		{"duplicate index key", rawIndex(`{"weight_map":{},"weight_map":{}}`), shards, ErrDuplicateKey},
		{"duplicate weight_map key", rawIndex(`{"weight_map":{"x":"good.safetensors","x":"good.safetensors"}}`), shards, ErrDuplicateKey},
		{"parent traversal", rawIndex(`{"weight_map":{"x":"../good.safetensors"}}`), shards, ErrUnsafePath},
		{"embedded traversal", rawIndex(`{"weight_map":{"x":"dir/../good.safetensors"}}`), shards, ErrUnsafePath},
		{"posix absolute", rawIndex(`{"weight_map":{"x":"/tmp/good.safetensors"}}`), shards, ErrUnsafePath},
		{"windows absolute", rawIndex(`{"weight_map":{"x":"C:\\models\\good.safetensors"}}`), shards, ErrUnsafePath},
		{"windows forward absolute", rawIndex(`{"weight_map":{"x":"C:/models/good.safetensors"}}`), shards, ErrUnsafePath},
		{"unc absolute", rawIndex(`{"weight_map":{"x":"\\\\server\\share\\good.safetensors"}}`), shards, ErrUnsafePath},
		{"drive relative", rawIndex(`{"weight_map":{"x":"C:good.safetensors"}}`), shards, ErrUnsafePath},
		{"rooted windows path", rawIndex(`{"weight_map":{"x":"\\good.safetensors"}}`), shards, ErrUnsafePath},
		{"NUL in path", rawIndex("{\"weight_map\":{\"x\":\"good\\u0000.safetensors\"}}"), shards, ErrUnsafePath},
		{"missing shard", rawIndex(`{"weight_map":{"x":"absent.safetensors"}}`), shards, ErrMalformed},
		{"tensor absent from shard", rawIndex(`{"weight_map":{"x":"other.safetensors"}}`), shards, ErrMalformed},
		{"shared tensor name across shards", rawIndex(`{"weight_map":{"x":"good.safetensors","y":"both.safetensors"}}`), shards, ErrDuplicateTensor},
		{"malformed shard", rawIndex(`{"weight_map":{"x":"bad.safetensors"}}`), map[string][]byte{"bad.safetensors": []byte("not a container")}, ErrMalformed},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := OpenIndex(tc.index, tc.shards)
			if err == nil {
				t.Fatalf("OpenIndex succeeded, want %v", tc.want)
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("OpenIndex error = %v, want errors.Is(_, %v)", err, tc.want)
			}
			if f != nil {
				t.Fatal("OpenIndex returned a non-nil File on error")
			}
		})
	}
}

func TestCheckOverlapsUnsortedAndNestedRanges(t *testing.T) {
	// A long outer range and a short inner range are both caught, regardless
	// of map iteration order, because intervals are sorted first.
	header := `{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},` +
		`"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]},` +
		`"c":{"dtype":"F32","shape":[1],"data_offsets":[16,20]}}`
	if _, err := Open(rawFile(header, make([]byte, 20))); !errors.Is(err, ErrOverlap) {
		t.Fatalf("Open error = %v, want ErrOverlap", err)
	}
}

func FuzzOpen(f *testing.F) {
	f.Add(f32Bytes(1))
	f.Add(buildFile(f, []tensorSpec{
		{name: "w", dtype: "F32", shape: []uint64{2}, data: f32Bytes(2)},
	}, map[string]string{"k": "v"}))
	f.Add(rawFile(`{"w":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}`, make([]byte, 8)))
	f.Add(headerLengthOnly(math.MaxUint64))
	f.Add([]byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, '{'})

	f.Fuzz(func(t *testing.T, data []byte) {
		file, err := Open(data)
		if err != nil {
			return
		}
		for _, name := range file.Names() {
			w, ok := file.Weight(name)
			if !ok {
				t.Fatalf("Names() exposed %q but Weight did not", name)
			}
			if len(w.Data) == 0 && w.Shape == nil {
				t.Fatalf("valid weight %q has no shape", name)
			}
		}
		_ = file.Metadata()
		_ = file.Close()
	})
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
