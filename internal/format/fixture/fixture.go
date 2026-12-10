// Package fixture builds tiny, deterministic GGUF/Safetensors/config files for
// importer and adapter tests (ARCH §6, §19 Phase 2). It is test support only:
// the bytes it writes are valid inputs, not a second parser implementation.
package fixture

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/abrander/gguf"
)

// W is one F32 tensor in a fixture: name, row-major shape and little-endian
// float data (len(Data) must equal the product of Shape).
type W struct {
	Name  string
	Shape []int64
	Data  []float32
}

// GGUF writes a version-3 GGUF file at path with arch and the given F32 tensors.
func GGUF(path, arch string, ws []W) error {
	md := gguf.Metadata{}
	md.Set("general.architecture", arch)
	return GGUFMeta(path, md, ws)
}

// GGUFMeta writes a version-3 GGUF file with caller-supplied metadata (the
// caller sets general.architecture) and the given F32 tensors.
func GGUFMeta(path string, md gguf.Metadata, ws []W) error {
	if _, ok := md["general.alignment"]; !ok {
		md.Set("general.alignment", uint32(32))
	}
	h := gguf.Header{Metadata: md, Tensors: make([]gguf.TensorInfo, len(ws))}
	for i, w := range ws {
		dims := make([]uint64, len(w.Shape))
		for j, d := range w.Shape {
			if d <= 0 {
				return fmt.Errorf("fixture: %q: bad dim %d", w.Name, d)
			}
			dims[j] = uint64(d)
		}
		h.Tensors[i] = gguf.TensorInfo{Name: w.Name, Dimensions: dims, Type: gguf.GgmlF32}
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w, err := gguf.NewWriter(f, h)
	if err != nil {
		f.Close()
		return err
	}
	infos := make([]gguf.TensorInfo, len(ws))
	copy(infos, h.Tensors)
	for i, t := range infos {
		buf := make([]byte, 4*len(ws[i].Data))
		for j, v := range ws[i].Data {
			binary.LittleEndian.PutUint32(buf[j*4:], math.Float32bits(v))
		}
		if err := w.WriteTensor(&t, buf); err != nil {
			w.Close()
			f.Close()
			return err
		}
	}
	err = w.Close()
	if e := f.Close(); err == nil {
		err = e
	}
	return err
}

type stTensor struct {
	DType       string  `json:"dtype"`
	Shape       []int64 `json:"shape"`
	DataOffsets [2]int  `json:"data_offsets"` // JSON name matches safetensors.
}

// Safetensors builds one .safetensors file from ws.
func Safetensors(ws []W) []byte {
	header := map[string]any{}
	body := make([]byte, 0)
	for _, w := range ws {
		begin := len(body)
		for _, v := range w.Data {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			body = append(body, b[:]...)
		}
		header[w.Name] = stTensor{DType: "F32", Shape: w.Shape, DataOffsets: [2]int{begin, len(body)}}
	}
	h, err := json.Marshal(header)
	if err != nil {
		panic(err)
	}
	out := make([]byte, 8)
	binary.LittleEndian.PutUint64(out, uint64(len(h)))
	out = append(out, h...)
	return append(out, body...)
}

// IndexAndShards splits ws across n shards (round-robin) and returns the
// model.safetensors.index.json plus the shard-name → bytes map.
func IndexAndShards(ws []W, n int) ([]byte, map[string][]byte) {
	if n <= 0 {
		n = 1
	}
	groups := make(map[string][]W, n)
	weightMap := make(map[string]string, len(ws))
	for i, w := range ws {
		name := fmt.Sprintf("model-%05d-of-%05d.safetensors", i%n+1, n)
		groups[name] = append(groups[name], w)
		weightMap[w.Name] = name
	}
	shards := make(map[string][]byte, len(groups))
	for name, group := range groups {
		shards[name] = Safetensors(group)
	}
	idx, err := json.Marshal(map[string]any{"metadata": map[string]string{}, "weight_map": weightMap})
	if err != nil {
		panic(err)
	}
	return idx, shards
}

// Config returns a minimal llama config.json for the given dimensions.
func Config(hidden, layers, heads, vocab int) []byte {
	c := map[string]any{
		"model_type": "llama", "hidden_size": hidden, "intermediate_size": 2 * hidden,
		"num_hidden_layers": layers, "num_attention_heads": heads, "vocab_size": vocab,
	}
	b, err := json.Marshal(c)
	if err != nil {
		panic(err)
	}
	return b
}
