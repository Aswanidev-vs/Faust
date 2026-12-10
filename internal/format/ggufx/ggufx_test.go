package ggufx

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"faust/internal/format"
	"faust/internal/tensor"
	"github.com/abrander/gguf"
)

// writeFixture builds a tiny v3 GGUF with the pinned writer. A temp *os.File
// is used because gguf's Bytes() memory-maps the file it was opened from.
func writeFixture(t *testing.T, meta gguf.Metadata, tensors []gguf.TensorInfo, data map[string][]byte) string {
	t.Helper()
	f, err := os.CreateTemp(t.TempDir(), "ggufx-*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	w, err := gguf.NewWriter(f, gguf.Header{Metadata: meta, Tensors: tensors})
	if err != nil {
		f.Close()
		t.Fatal(err)
	}
	for i := range tensors {
		if err := w.WriteTensor(&tensors[i], data[tensors[i].Name]); err != nil {
			f.Close()
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return f.Name()
}

func basicFixture(t *testing.T) string {
	t.Helper()
	meta := gguf.Metadata{}
	meta.Set("general.architecture", "llama")
	meta.Set[uint32]("general.alignment", 32)
	meta.Set("custom.note", "hello")
	meta.SetArray[int32]("custom.ints", []int32{7, 8, 9})
	tensors := []gguf.TensorInfo{
		{Name: "blk.0.attn_q.weight", Dimensions: []uint64{4, 4}, Type: gguf.GgmlF32},
		{Name: "blk.0.attn_k.weight", Dimensions: []uint64{32, 1}, Type: gguf.GgmlQ8_0},
		{Name: "blk.0.norm.weight", Dimensions: []uint64{4}, Type: gguf.GgmlBF16},
	}
	data := map[string][]byte{
		"blk.0.attn_q.weight": bytes.Repeat([]byte{0x2a}, 16*4),
		"blk.0.attn_k.weight": bytes.Repeat([]byte{0x5a}, 34),
		"blk.0.norm.weight":   bytes.Repeat([]byte{0x11}, 8),
	}
	return writeFixture(t, meta, tensors, data)
}

func mutate(t *testing.T, path string, fn func([]byte)) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	fn(b)
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestOpenBasic(t *testing.T) {
	path := basicFixture(t)
	m, err := Open(path, Limits{})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	if got := m.Arch(); got != "llama" {
		t.Fatalf("Arch = %q, want llama", got)
	}
	for key, want := range map[string]any{
		"general.architecture": "llama",
		"custom.note":          "hello",
	} {
		v, ok := m.Meta(key)
		if !ok || v != want {
			t.Fatalf("Meta(%q) = %v, %v; want %v", key, v, ok, want)
		}
	}
	v, ok := m.Meta("custom.ints")
	if !ok {
		t.Fatal("custom.ints missing")
	}
	ints, ok := v.([]int32)
	if !ok || len(ints) != 3 || ints[0] != 7 || ints[1] != 8 || ints[2] != 9 {
		t.Fatalf("custom.ints = %T %v", v, v)
	}
	if _, ok := m.Meta("absent"); ok {
		t.Fatal("absent metadata reported present")
	}

	wantNames := []string{"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.norm.weight"}
	names := m.Names()
	if len(names) != len(wantNames) {
		t.Fatalf("Names = %v", names)
	}
	for i := range wantNames {
		if names[i] != wantNames[i] {
			t.Fatalf("Names[%d] = %q, want %q", i, names[i], wantNames[i])
		}
	}

	weights := m.Weights()
	if len(weights) != 3 {
		t.Fatalf("Weights length = %d", len(weights))
	}
	q := weights[0]
	if q.Name != wantNames[0] || q.DType != tensor.F32 || q.Quant != nil ||
		len(q.Shape) != 2 || q.Shape[0] != 4 || q.Shape[1] != 4 ||
		len(q.Data) != 64 || q.Data[0] != 0x2a {
		t.Fatalf("F32 weight = %+v shape %v", q, []int64(q.Shape))
	}
	k := weights[1]
	if k.Name != wantNames[1] || k.DType != tensor.Q8_0 || k.Quant == nil ||
		k.Quant.Type != tensor.Q8_0 || k.Quant.BlockSize != 32 ||
		len(k.Shape) != 2 || k.Shape[0] != 32 || k.Shape[1] != 1 || len(k.Data) != 34 {
		t.Fatalf("Q8_0 weight = %+v shape %v quant %+v", k, []int64(k.Shape), k.Quant)
	}
	if n := weights[2]; n.DType != tensor.BF16 || n.Quant != nil || len(n.Data) != 8 {
		t.Fatalf("BF16 weight = %+v", n)
	}

	w, ok := m.Weight("blk.0.attn_k.weight")
	if !ok || w.DType != tensor.Q8_0 {
		t.Fatalf("Weight by name = %+v, %v", w, ok)
	}
	if _, ok := m.Weight("missing"); ok {
		t.Fatal("missing weight reported present")
	}

	// Returned metadata, names, shapes and quant info must not alias internals.
	names[0] = "mutated"
	w.Shape[0] = 999
	w.Quant.BlockSize = 999
	iv, _ := m.Meta("custom.ints")
	iv.([]int32)[0] = 999
	if m.Names()[0] != wantNames[0] {
		t.Fatal("Names aliased model state")
	}
	again, _ := m.Weight("blk.0.attn_k.weight")
	if again.Shape[0] != 32 || again.Quant.BlockSize != 32 {
		t.Fatal("Weight shape/quant aliased model state")
	}
	if v, _ := m.Meta("custom.ints"); v.([]int32)[0] != 7 {
		t.Fatal("Meta array aliased model state")
	}

	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if err := m.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

func TestOpenCaps(t *testing.T) {
	t.Run("header tensor count", func(t *testing.T) {
		path := basicFixture(t)
		mutate(t, path, func(b []byte) {
			binary.LittleEndian.PutUint64(b[8:16], uint64(DefaultLimits.MaxTensors)+1)
		})
		if _, err := Open(path, Limits{}); !errors.Is(err, errLimit) {
			t.Fatalf("Open = %v, want errLimit", err)
		}
	})
	t.Run("header metadata count", func(t *testing.T) {
		path := basicFixture(t)
		mutate(t, path, func(b []byte) {
			binary.LittleEndian.PutUint64(b[16:24], uint64(DefaultLimits.MaxMetadata)+1)
		})
		if _, err := Open(path, Limits{}); !errors.Is(err, errLimit) {
			t.Fatalf("Open = %v, want errLimit", err)
		}
	})
	t.Run("small tensor cap", func(t *testing.T) {
		if _, err := Open(basicFixture(t), Limits{MaxTensors: 2}); !errors.Is(err, errLimit) {
			t.Fatalf("Open = %v, want errLimit", err)
		}
	})
	t.Run("small metadata cap", func(t *testing.T) {
		if _, err := Open(basicFixture(t), Limits{MaxMetadata: 2}); !errors.Is(err, errLimit) {
			t.Fatalf("Open = %v, want errLimit", err)
		}
	})
	t.Run("small name cap", func(t *testing.T) {
		if _, err := Open(basicFixture(t), Limits{MaxNameLen: 5}); !errors.Is(err, errLimit) {
			t.Fatalf("Open = %v, want errLimit", err)
		}
	})
}

func TestOpenBadHeader(t *testing.T) {
	t.Run("short file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "short.gguf")
		if err := os.WriteFile(path, make([]byte, 10), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := Open(path, Limits{}); !errors.Is(err, errHeader) {
			t.Fatalf("Open = %v, want errHeader", err)
		}
	})
	t.Run("pickle", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "pickle.bin")
		if err := os.WriteFile(path, append([]byte{0x80, 0x04}, make([]byte, 64)...), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := Open(path, Limits{}); !errors.Is(err, format.ErrPickle) {
			t.Fatalf("Open = %v, want ErrPickle", err)
		}
	})
	t.Run("short pickle", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "pickle2.bin")
		if err := os.WriteFile(path, []byte{0x80, 0x02}, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := Open(path, Limits{}); !errors.Is(err, format.ErrPickle) {
			t.Fatalf("Open = %v, want ErrPickle", err)
		}
	})
	t.Run("bad magic", func(t *testing.T) {
		path := basicFixture(t)
		mutate(t, path, func(b []byte) { copy(b[:4], "BAD!") })
		if _, err := Open(path, Limits{}); !errors.Is(err, errHeader) {
			t.Fatalf("Open = %v, want errHeader", err)
		}
	})
	for _, version := range []uint32{0, 4, 99} {
		t.Run("version", func(t *testing.T) {
			path := basicFixture(t)
			mutate(t, path, func(b []byte) {
				binary.LittleEndian.PutUint32(b[4:8], version)
			})
			if _, err := Open(path, Limits{}); !errors.Is(err, errHeader) {
				t.Fatalf("Open = %v, want errHeader", err)
			}
		})
	}
	t.Run("zero tensor count", func(t *testing.T) {
		path := basicFixture(t)
		mutate(t, path, func(b []byte) { binary.LittleEndian.PutUint64(b[8:16], 0) })
		if _, err := Open(path, Limits{}); !errors.Is(err, errHeader) {
			t.Fatalf("Open = %v, want errHeader", err)
		}
	})
	t.Run("zero metadata count", func(t *testing.T) {
		path := basicFixture(t)
		mutate(t, path, func(b []byte) { binary.LittleEndian.PutUint64(b[16:24], 0) })
		if _, err := Open(path, Limits{}); !errors.Is(err, errHeader) {
			t.Fatalf("Open = %v, want errHeader", err)
		}
	})
	t.Run("truncated after header", func(t *testing.T) {
		path := basicFixture(t)
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, b[:32], 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := Open(path, Limits{}); err == nil {
			t.Fatal("Open accepted a truncated file")
		}
	})
}

func TestParseHeaderEndianness(t *testing.T) {
	le := make([]byte, 24)
	copy(le, "GGUF")
	binary.LittleEndian.PutUint32(le[4:8], 3)
	binary.LittleEndian.PutUint64(le[8:16], 7)
	binary.LittleEndian.PutUint64(le[16:24], 9)
	v, order, tc, mc, err := parseHeader(le)
	if err != nil || v != 3 || order != binary.LittleEndian || tc != 7 || mc != 9 {
		t.Fatalf("LE parse: %d %v %d %d %v", v, order, tc, mc, err)
	}

	be := make([]byte, 24)
	copy(be, "GGUF")
	binary.BigEndian.PutUint32(be[4:8], 3)
	binary.BigEndian.PutUint64(be[8:16], 7)
	binary.BigEndian.PutUint64(be[16:24], 9)
	v, order, tc, mc, err = parseHeader(be)
	if err != nil || v != 3 || order != binary.BigEndian || tc != 7 || mc != 9 {
		t.Fatalf("BE parse: %d %v %d %d %v", v, order, tc, mc, err)
	}

	// v1 counts are u32, not u64.
	v1 := make([]byte, 24)
	copy(v1, "GGUF")
	binary.LittleEndian.PutUint32(v1[4:8], 1)
	binary.LittleEndian.PutUint32(v1[8:12], 2)
	binary.LittleEndian.PutUint32(v1[12:16], 3)
	v, _, tc, mc, err = parseHeader(v1)
	if err != nil || v != 1 || tc != 2 || mc != 3 {
		t.Fatalf("v1 parse: %d %d %d %v", v, tc, mc, err)
	}
}

func TestValidateMeta(t *testing.T) {
	lim := normalizeLimits(Limits{})
	base := func() gguf.Metadata {
		m := gguf.Metadata{}
		m.Set("general.architecture", "llama")
		return m
	}
	if err := validateMeta(base(), lim); err != nil {
		t.Fatal(err)
	}
	withAlign := base()
	withAlign.Set[uint32]("general.alignment", 65536)
	if err := validateMeta(withAlign, lim); err != nil {
		t.Fatal(err)
	}
	for _, a := range []uint32{0, 48, 131072} {
		m := base()
		m.Set[uint32]("general.alignment", a)
		if err := validateMeta(m, lim); !errors.Is(err, errHeader) {
			t.Fatalf("alignment %d: %v", a, err)
		}
	}
	empty := gguf.Metadata{}
	empty.Set("general.architecture", "")
	if err := validateMeta(empty, lim); !errors.Is(err, errHeader) {
		t.Fatalf("empty arch: %v", err)
	}
	missing := gguf.Metadata{}
	missing.Set("other", "x")
	if err := validateMeta(missing, lim); !errors.Is(err, errHeader) {
		t.Fatalf("missing arch: %v", err)
	}
	long := base()
	long.Set("long.key."+string(bytes.Repeat([]byte{'x'}, 1024)), "v")
	if err := validateMeta(long, lim); !errors.Is(err, errLimit) {
		t.Fatalf("long key: %v", err)
	}
	longValue := base()
	longValue.Set("long.value", string(bytes.Repeat([]byte{'x'}, 1025)))
	if err := validateMeta(longValue, Limits{MaxStringLen: 1024, MaxArrayLen: lim.MaxArrayLen, MaxMetadata: lim.MaxMetadata, MaxNameLen: lim.MaxNameLen, MaxTensors: lim.MaxTensors}); !errors.Is(err, errLimit) {
		t.Fatalf("long value: %v", err)
	}
	many := base()
	for i := 0; i < 5; i++ {
		many.Set("key"+string(rune('a'+i)), "v")
	}
	if err := validateMeta(many, Limits{MaxMetadata: 2, MaxNameLen: 1024}); !errors.Is(err, errLimit) {
		t.Fatalf("too many metadata entries: %v", err)
	}
}

func TestValidateTensor(t *testing.T) {
	lim := normalizeLimits(Limits{})
	seen := func() map[string]struct{} { return map[string]struct{}{} }
	base := gguf.TensorInfo{Name: "t", Dimensions: []uint64{4, 4}, Type: gguf.GgmlF32}
	shape, dt, q, size, err := validateTensor(&base, 1024, seen(), lim)
	if err != nil || dt != tensor.F32 || q != nil || size != 64 ||
		len(shape) != 2 || shape[0] != 4 || shape[1] != 4 {
		t.Fatalf("valid: %v %v %v %d %v", []int64(shape), dt, q, size, err)
	}
	qk := gguf.TensorInfo{Name: "q", Dimensions: []uint64{256}, Type: gguf.GgmlQ4_K}
	_, dt, q, size, err = validateTensor(&qk, 1024, seen(), lim)
	if err != nil || dt != tensor.Q4_K || q == nil || q.BlockSize != 256 || size != 144 {
		t.Fatalf("q4_k: %v %v size %d %v", dt, q, size, err)
	}

	bads := []struct {
		name string
		ti   gguf.TensorInfo
		len  int64
	}{
		{"rank", gguf.TensorInfo{Name: "a", Dimensions: []uint64{1, 1, 1, 1, 1}, Type: gguf.GgmlF32}, 1024},
		{"zero dim", gguf.TensorInfo{Name: "b", Dimensions: []uint64{0}, Type: gguf.GgmlF32}, 1024},
		{"huge dim", gguf.TensorInfo{Name: "c", Dimensions: []uint64{math.MaxInt64 + 1}, Type: gguf.GgmlF32}, 1024},
		{"overflow", gguf.TensorInfo{Name: "d", Dimensions: []uint64{math.MaxInt64, 2}, Type: gguf.GgmlF32}, math.MaxInt64},
		{"partial block", gguf.TensorInfo{Name: "e", Dimensions: []uint64{33}, Type: gguf.GgmlQ8_0}, 1024},
		{"offset overflow", gguf.TensorInfo{Name: "f", Dimensions: []uint64{4, 4}, Type: gguf.GgmlF32, Offset: math.MaxUint64 - 4}, 1024},
		{"past eof", gguf.TensorInfo{Name: "g", Dimensions: []uint64{4, 4}, Type: gguf.GgmlF32, Offset: 1000}, 1024},
		{"unsupported type", gguf.TensorInfo{Name: "h", Dimensions: []uint64{32}, Type: gguf.GgmlQ4_2}, 1024},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) {
			if _, _, _, _, err := validateTensor(&tc.ti, tc.len, seen(), lim); err == nil {
				t.Fatal("validateTensor accepted invalid tensor")
			}
		})
	}
	dup := seen()
	dup["t"] = struct{}{}
	if _, _, _, _, err := validateTensor(&base, 1024, dup, lim); !errors.Is(err, errHeader) {
		t.Fatalf("duplicate: %v", err)
	}
}

func TestOpenUnsupportedType(t *testing.T) {
	// Q8_1 is valid in the pinned library (the writer accepts it) but has
	// no Faust dtype/kernel: the wrapper must reject it explicitly.
	meta := gguf.Metadata{}
	meta.Set("general.architecture", "llama")
	tensors := []gguf.TensorInfo{{Name: "unmapped", Dimensions: []uint64{32}, Type: gguf.GgmlQ8_1}}
	data := map[string][]byte{"unmapped": make([]byte, 36)}
	if _, err := Open(writeFixture(t, meta, tensors, data), Limits{}); !errors.Is(err, errUnsupportedGGML) {
		t.Fatalf("Open = %v, want errUnsupportedGGML", err)
	}
}

func TestMapGGML(t *testing.T) {
	supported := []struct {
		typ       gguf.GGML
		dt        tensor.DType
		blockSize int
	}{
		{gguf.GgmlF32, tensor.F32, 0},
		{gguf.GgmlF16, tensor.F16, 0},
		{gguf.GgmlBF16, tensor.BF16, 0},
		{gguf.GgmlI8, tensor.I8, 0},
		{gguf.GgmlI16, tensor.I16, 0},
		{gguf.GgmlI32, tensor.I32, 0},
		{gguf.GgmlI64, tensor.I64, 0},
		{gguf.GgmlQ8_0, tensor.Q8_0, 32},
		{gguf.GgmlQ4_0, tensor.Q4_0, 32},
		{gguf.GgmlQ4_1, tensor.Q4_1, 32},
		{gguf.GgmlQ5_0, tensor.Q5_0, 32},
		{gguf.GgmlQ5_1, tensor.Q5_1, 32},
		{gguf.GgmlQ4_K, tensor.Q4_K, 256},
		{gguf.GgmlQ5_K, tensor.Q5_K, 256},
		{gguf.GgmlQ6_K, tensor.Q6_K, 256},
	}
	for _, tc := range supported {
		dt, q, err := MapGGML(tc.typ)
		if err != nil || dt != tc.dt {
			t.Errorf("MapGGML(%v) = %v, %v; want %v", tc.typ, dt, err, tc.dt)
			continue
		}
		if tc.blockSize == 0 {
			if q != nil {
				t.Errorf("MapGGML(%v) quant = %+v, want nil", tc.typ, q)
			}
		} else if q == nil || q.Type != tc.dt || q.BlockSize != tc.blockSize {
			t.Errorf("MapGGML(%v) quant = %+v, want block %d", tc.typ, q, tc.blockSize)
		}
	}

	rejected := []gguf.GGML{
		gguf.GgmlQ4_2, gguf.GgmlQ4_3,
		gguf.GgmlQ4_0_4_4, gguf.GgmlQ4_0_4_8, gguf.GgmlQ4_0_8_8,
		gguf.GgmlIQ4_NL_4_4, gguf.GgmlIQ4_NL_4_8, gguf.GgmlIQ4_NL_8_8,
		gguf.GgmlF64, gguf.GgmlQ8_1, gguf.GgmlQ2_K, gguf.GgmlQ3_K,
		gguf.GgmlQ8_K, gguf.GgmlIQ2_XXS, gguf.GgmlTQ1_0, gguf.GgmlMXFP4,
		gguf.GgmlNVFP4, gguf.GgmlQ1_0, gguf.GgmlQ2_0,
		gguf.GGML(-1), gguf.GGML(99),
	}
	for _, typ := range rejected {
		if _, _, err := MapGGML(typ); !errors.Is(err, errUnsupportedGGML) {
			t.Errorf("MapGGML(%v) = %v, want errUnsupportedGGML", typ, err)
		}
	}
}

func FuzzGGUFHeader(f *testing.F) {
	le := make([]byte, 24)
	copy(le, "GGUF")
	binary.LittleEndian.PutUint32(le[4:8], 3)
	binary.LittleEndian.PutUint64(le[8:16], 2)
	binary.LittleEndian.PutUint64(le[16:24], 4)
	be := make([]byte, 24)
	copy(be, "GGUF")
	binary.BigEndian.PutUint32(be[4:8], 3)
	binary.BigEndian.PutUint64(be[8:16], 2)
	binary.BigEndian.PutUint64(be[16:24], 4)
	v1 := make([]byte, 24)
	copy(v1, "GGUF")
	binary.LittleEndian.PutUint32(v1[4:8], 1)
	binary.LittleEndian.PutUint32(v1[8:12], 1)
	binary.LittleEndian.PutUint32(v1[12:16], 1)
	f.Add(le)
	f.Add(be)
	f.Add(v1)
	f.Add([]byte{0x80, 0x05})
	f.Add([]byte("GGUF"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		// parseHeader must never panic on any byte string, and the
		// derived caps must be computable without allocating.
		_, _, _, _, _ = parseHeader(data)
		if len(data) >= 4 {
			_, _, _ = MapGGML(gguf.GGML(binary.LittleEndian.Uint32(data[:4])))
		}
	})
}
