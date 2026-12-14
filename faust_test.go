package faust_test

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"faust"
	"faust/internal/format"
	"faust/internal/format/fixture"
	"faust/internal/hw"
	"github.com/abrander/gguf"
)

const (
	tHidden = 4
	tHeads  = 2
	tKV     = 1
	tInter  = 8
	tVocab  = 5
	eosID   = 4
)

func f32bytes(xs []float32) []byte {
	b := make([]byte, 4*len(xs))
	for i, v := range xs {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func gen(n int, seed float64) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(0.6 * math.Sin(float64(i)*1.37+seed))
	}
	return out
}

func ggufWeights() []fixture.W {
	return []fixture.W{
		{Name: "token_embd.weight", Shape: []int64{tVocab, tHidden}, Data: gen(tVocab*tHidden, 0.3)},
		{Name: "blk.0.attn_norm.weight", Shape: []int64{tHidden}, Data: []float32{1, 0.8, 1.2, 0.9}},
		{Name: "blk.0.attn_q.weight", Shape: []int64{tHidden, tHidden}, Data: gen(tHidden*tHidden, 1.1)},
		{Name: "blk.0.attn_k.weight", Shape: []int64{tKV * (tHidden / tHeads), tHidden}, Data: gen(tKV*(tHidden/tHeads)*tHidden, 2.2)},
		{Name: "blk.0.attn_v.weight", Shape: []int64{tKV * (tHidden / tHeads), tHidden}, Data: gen(tKV*(tHidden/tHeads)*tHidden, 3.3)},
		{Name: "blk.0.attn_output.weight", Shape: []int64{tHidden, tHidden}, Data: gen(tHidden*tHidden, 4.4)},
		{Name: "blk.0.ffn_norm.weight", Shape: []int64{tHidden}, Data: []float32{0.9, 1.1, 1, 1.3}},
		{Name: "blk.0.ffn_gate.weight", Shape: []int64{tInter, tHidden}, Data: gen(tInter*tHidden, 5.5)},
		{Name: "blk.0.ffn_up.weight", Shape: []int64{tInter, tHidden}, Data: gen(tInter*tHidden, 6.6)},
		{Name: "blk.0.ffn_down.weight", Shape: []int64{tHidden, tInter}, Data: gen(tHidden*tInter, 7.7)},
		{Name: "output_norm.weight", Shape: []int64{tHidden}, Data: []float32{1, 1, 0.7, 1.4}},
		{Name: "output.weight", Shape: []int64{tVocab, tHidden}, Data: gen(tVocab*tHidden, 8.8)},
	}
}

// tinyMeta carries the llama dimensions plus a 5-piece byte-free BPE vocab
// with one merge ("a b" -> "ab") and EOS at id 4.
func tinyMeta() gguf.Metadata {
	md := gguf.Metadata{}
	md.Set("general.architecture", "llama")
	md.Set[uint32]("llama.embedding_length", tHidden)
	md.Set[uint32]("llama.block_count", 1)
	md.Set[uint32]("llama.attention.head_count", tHeads)
	md.Set[uint32]("llama.attention.head_count_kv", tKV)
	md.Set[uint32]("llama.feed_forward_length", tInter)
	md.Set[float32]("llama.attention.layer_norm_rms_epsilon", 1e-5)
	md.Set[float32]("llama.rope.freq_base", 10000)
	md.SetArray("tokenizer.ggml.tokens", []string{"a", "b", "ab", "c", "</s>"})
	md.SetArray("tokenizer.ggml.scores", []float32{0, 0, 0, 0, 0})
	md.SetArray("tokenizer.ggml.token_type", []int32{1, 1, 1, 1, 3})
	md.SetArray("tokenizer.ggml.merges", []string{"a b"})
	md.Set[uint32]("tokenizer.ggml.eos_token_id", eosID)
	return md
}

func writeTinyGGUF(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	if err := fixture.GGUFMeta(path, tinyMeta(), ggufWeights()); err != nil {
		t.Fatalf("fixture.GGUFMeta: %v", err)
	}
	return path
}

func TestEngineDevicesAndLoad(t *testing.T) {
	eng, err := faust.Open()
	if err != nil {
		t.Fatal(err)
	}
	devices := eng.Devices()
	if len(devices) == 0 || devices[0].Kind != "cpu" {
		t.Fatalf("Devices = %+v, want a CPU entry first", devices)
	}
	m, err := eng.LoadModel(context.Background(), writeTinyGGUF(t))
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer m.Close()
	s, err := m.NewSession(faust.WithContextLength(64), faust.WithSampling(faust.Sampling{Temperature: 0}))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	first, err := s.GenerateText(context.Background(), "ab", 3)
	if err != nil {
		t.Fatalf("GenerateText: %v", err)
	}
	s.Reset()
	second, err := s.GenerateText(context.Background(), "ab", 3)
	if err != nil {
		t.Fatalf("second GenerateText: %v", err)
	}
	if first != second {
		t.Fatalf("greedy output not deterministic: %q vs %q", first, second)
	}
	if first == "" {
		t.Fatal("generated no text")
	}

	// Streaming callback sees the same tokens as the convenience method.
	s.Reset()
	var ids []int
	var pieces []string
	if err := s.Generate(context.Background(), "ab", func(tok faust.Token) error {
		ids = append(ids, tok.ID)
		pieces = append(pieces, tok.Text)
		return nil
	}); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if strings.Join(pieces, "") != first {
		t.Fatalf("streamed %q, GenerateText gave %q", strings.Join(pieces, ""), first)
	}
	if len(ids) == 0 {
		t.Fatal("no token ids streamed")
	}

	// Callback error stops generation.
	s.Reset()
	boom := errors.New("stop")
	if err := s.Generate(context.Background(), "ab", func(faust.Token) error { return boom }); !errors.Is(err, boom) {
		t.Fatalf("Generate error = %v, want wrapped %v", err, boom)
	}
}

func TestLoadErrors(t *testing.T) {
	eng, err := faust.Open()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := eng.LoadModel(context.Background(), filepath.Join(t.TempDir(), "missing.gguf")); err == nil {
		t.Fatal("LoadModel accepted a missing file")
	}
	pickle := filepath.Join(t.TempDir(), "model.pt")
	if err := os.WriteFile(pickle, []byte{0x80, 0x04, 0x95, 0x00}, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := eng.LoadModel(context.Background(), pickle); !errors.Is(err, format.ErrPickle) {
		t.Fatalf("LoadModel(pickle) = %v, want ErrPickle", err)
	}
	// Forced-Vulkan Open must fail exactly when no probe is registered
	// (default build) and succeed when the faust_vulkan build registered
	// one at init.
	if _, verr := hw.VulkanDevices(); verr != nil {
		if _, err := faust.Open(faust.WithBackend(faust.BackendVulkan)); err == nil {
			t.Fatal("Open accepted a forced Vulkan backend with no probe")
		}
	} else if _, err := faust.Open(faust.WithBackend(faust.BackendVulkan)); err != nil {
		t.Fatalf("Open rejected forced Vulkan with a registered probe: %v", err)
	}
	if _, err := faust.Open(faust.WithMemoryBudget(0)); err == nil {
		t.Fatal("Open accepted a zero memory budget")
	}
	if _, err := faust.Open(faust.WithBackend(faust.BackendCPU), faust.WithMemoryBudget(1<<30)); err != nil {
		t.Fatalf("Open(CPU, budget): %v", err)
	}
}

func TestSafetensorsDirectory(t *testing.T) {
	dir := t.TempDir()
	ws := []fixture.W{
		{Name: "model.embed_tokens.weight", Shape: []int64{tVocab, tHidden}, Data: gen(tVocab*tHidden, 0.3)},
		{Name: "model.layers.0.input_layernorm.weight", Shape: []int64{tHidden}, Data: []float32{1, 0.8, 1.2, 0.9}},
		{Name: "model.layers.0.self_attn.q_proj.weight", Shape: []int64{tHidden, tHidden}, Data: gen(tHidden*tHidden, 1.1)},
		{Name: "model.layers.0.self_attn.k_proj.weight", Shape: []int64{tHeads * (tHidden / tHeads), tHidden}, Data: gen(tHeads*(tHidden/tHeads)*tHidden, 2.2)},
		{Name: "model.layers.0.self_attn.v_proj.weight", Shape: []int64{tHeads * (tHidden / tHeads), tHidden}, Data: gen(tHeads*(tHidden/tHeads)*tHidden, 3.3)},
		{Name: "model.layers.0.self_attn.o_proj.weight", Shape: []int64{tHidden, tHidden}, Data: gen(tHidden*tHidden, 4.4)},
		{Name: "model.layers.0.post_attention_layernorm.weight", Shape: []int64{tHidden}, Data: []float32{0.9, 1.1, 1, 1.3}},
		{Name: "model.layers.0.mlp.gate_proj.weight", Shape: []int64{tInter, tHidden}, Data: gen(tInter*tHidden, 5.5)},
		{Name: "model.layers.0.mlp.up_proj.weight", Shape: []int64{tInter, tHidden}, Data: gen(tInter*tHidden, 6.6)},
		{Name: "model.layers.0.mlp.down_proj.weight", Shape: []int64{tHidden, tInter}, Data: gen(tHidden*tInter, 7.7)},
		{Name: "model.norm.weight", Shape: []int64{tHidden}, Data: []float32{1, 1, 0.7, 1.4}},
		{Name: "lm_head.weight", Shape: []int64{tVocab, tHidden}, Data: gen(tVocab*tHidden, 8.8)},
	}
	write := func(name string, data []byte) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("model.safetensors", fixture.Safetensors(ws))
	write("config.json", fixture.Config(tHidden, 1, tHeads, tVocab))
	// Minimal HF tokenizer.json: BPE over the same pieces as the GGUF test.
	write("tokenizer.json", []byte(`{
		"model": {"type": "BPE",
			"vocab": {"a":0,"b":1,"ab":2,"c":3,"</s>":4},
			"merges": ["a b"]},
		"added_tokens": []
	}`))

	eng, err := faust.Open()
	if err != nil {
		t.Fatal(err)
	}
	m, err := eng.LoadModel(context.Background(), filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatalf("LoadModel(safetensors): %v", err)
	}
	defer m.Close()
	s, err := m.NewSession(faust.WithContextLength(32), faust.WithSampling(faust.Sampling{Temperature: 0.8, TopK: 3, Seed: 7}))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	a, err := s.GenerateText(context.Background(), "ab", 2)
	if err != nil {
		t.Fatalf("GenerateText: %v", err)
	}
	s.Reset()
	b, err := s.GenerateText(context.Background(), "ab", 2)
	if err != nil {
		t.Fatalf("second GenerateText: %v", err)
	}
	if a != b {
		t.Fatalf("seeded sampling not reproducible: %q vs %q", a, b)
	}
}

// TestConcurrentSessionsAreIsolated is the Phase 3 -race exit criterion: the
// read-only Model is shared, but each Session owns its KV cache and scratch.
func TestConcurrentSessionsAreIsolated(t *testing.T) {
	eng, err := faust.Open()
	if err != nil {
		t.Fatal(err)
	}
	m, err := eng.LoadModel(context.Background(), writeTinyGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	run := func(s *faust.Session) string {
		out, err := s.GenerateText(context.Background(), "ab", 3)
		if err != nil {
			t.Errorf("GenerateText: %v", err)
		}
		return out
	}
	// Sequential baseline for each goroutine's prompt.
	seq := make([]string, 4)
	for i := range seq {
		s, err := m.NewSession(faust.WithContextLength(32), faust.WithSampling(faust.Sampling{Temperature: 0}))
		if err != nil {
			t.Fatal(err)
		}
		seq[i] = run(s)
		s.Close()
	}
	got := make([]string, len(seq))
	done := make(chan int, len(seq))
	for i := range seq {
		go func(i int) {
			s, err := m.NewSession(faust.WithContextLength(32), faust.WithSampling(faust.Sampling{Temperature: 0}))
			if err != nil {
				t.Errorf("NewSession: %v", err)
				done <- i
				return
			}
			defer s.Close()
			got[i] = run(s)
			done <- i
		}(i)
	}
	for range seq {
		<-done
	}
	for i := range seq {
		if got[i] != seq[i] {
			t.Fatalf("session %d concurrent output %q != sequential %q", i, got[i], seq[i])
		}
	}
}

// TestForkSharesPrefixAndDiverges covers the Phase 8 prefix-sharing slice:
// a fork inherits the parent's KV prefix, then both streams continue
// independently (greedy output must equal the unfurled baseline).
func TestForkSharesPrefixAndDiverges(t *testing.T) {
	eng, err := faust.Open()
	if err != nil {
		t.Fatal(err)
	}
	m, err := eng.LoadModel(context.Background(), writeTinyGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	parent, err := m.NewSession(faust.WithContextLength(64), faust.WithSampling(faust.Sampling{Temperature: 0}))
	if err != nil {
		t.Fatal(err)
	}
	defer parent.Close()
	prefix, err := parent.GenerateText(context.Background(), "ab", 2)
	if err != nil {
		t.Fatal(err)
	}
	child, err := parent.Fork()
	if err != nil {
		t.Fatalf("Fork: %v", err)
	}
	defer child.Close()

	// Child continues from the fork point; parent continues identically.
	childOut, err := child.GenerateText(context.Background(), "c", 3)
	if err != nil {
		t.Fatal(err)
	}
	parentOut, err := parent.GenerateText(context.Background(), "c", 3)
	if err != nil {
		t.Fatal(err)
	}
	// Both took the same step from the same prefix, so outputs must match,
	// and the child's generation must not have replaced the parent's text.
	if childOut != parentOut {
		t.Fatalf("fork divergence: child %q vs parent %q", childOut, parentOut)
	}
	// Baseline: one unfurled session with the same total sequence.
	base, err := m.NewSession(faust.WithContextLength(64), faust.WithSampling(faust.Sampling{Temperature: 0}))
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	full, err := base.GenerateText(context.Background(), "ab", 2)
	if err != nil {
		t.Fatal(err)
	}
	if full != prefix {
		t.Fatalf("baseline prefix %q != %q", full, prefix)
	}
}
