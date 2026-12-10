package session_test

import (
	"context"
	"encoding/binary"
	"math"
	"sort"
	"testing"

	"faust/internal/format"
	"faust/internal/format/hfconfig"
	"faust/internal/session"
	"faust/internal/tensor"
)

const (
	tHidden = 4
	tHeads  = 2
	tKV     = 1
	tHeadD  = 2
	tInter  = 8
	tVocab  = 6
)

type memStore map[string]format.Weight

func (s memStore) Names() []string {
	out := make([]string, 0, len(s))
	for n := range s {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}
func (s memStore) Weight(name string) (format.Weight, bool) { w, ok := s[name]; return w, ok }
func (s memStore) Close() error                             { return nil }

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

// tinyStore returns F32 weights for a 1-layer GQA model, keyed by HF names.
func tinyStore() (memStore, map[string][]float32) {
	w := map[string][]float32{
		"model.embed_tokens.weight":                      gen(tVocab*tHidden, 0.3),
		"model.layers.0.input_layernorm.weight":          {1, 0.8, 1.2, 0.9},
		"model.layers.0.self_attn.q_proj.weight":         gen(tHidden*tHidden, 1.1),
		"model.layers.0.self_attn.k_proj.weight":         gen(tKV*tHeadD*tHidden, 2.2),
		"model.layers.0.self_attn.v_proj.weight":         gen(tKV*tHeadD*tHidden, 3.3),
		"model.layers.0.self_attn.o_proj.weight":         gen(tHidden*tHidden, 4.4),
		"model.layers.0.post_attention_layernorm.weight": {0.9, 1.1, 1, 1.3},
		"model.layers.0.mlp.gate_proj.weight":            gen(tInter*tHidden, 5.5),
		"model.layers.0.mlp.up_proj.weight":              gen(tInter*tHidden, 6.6),
		"model.layers.0.mlp.down_proj.weight":            gen(tHidden*tInter, 7.7),
		"model.norm.weight":                              {1, 1, 0.7, 1.4},
		"lm_head.weight":                                 gen(tVocab*tHidden, 8.8),
	}
	shapes := map[string]tensor.Shape{
		"model.embed_tokens.weight":                      {tVocab, tHidden},
		"model.layers.0.input_layernorm.weight":          {tHidden},
		"model.layers.0.self_attn.q_proj.weight":         {tHidden, tHidden},
		"model.layers.0.self_attn.k_proj.weight":         {tKV * tHeadD, tHidden},
		"model.layers.0.self_attn.v_proj.weight":         {tKV * tHeadD, tHidden},
		"model.layers.0.self_attn.o_proj.weight":         {tHidden, tHidden},
		"model.layers.0.post_attention_layernorm.weight": {tHidden},
		"model.layers.0.mlp.gate_proj.weight":            {tInter, tHidden},
		"model.layers.0.mlp.up_proj.weight":              {tInter, tHidden},
		"model.layers.0.mlp.down_proj.weight":            {tHidden, tInter},
		"model.norm.weight":                              {tHidden},
		"lm_head.weight":                                 {tVocab, tHidden},
	}
	store := memStore{}
	for name, xs := range w {
		store[name] = format.Weight{Name: name, DType: tensor.F32, Shape: shapes[name], Data: f32bytes(xs)}
	}
	return store, w
}

func tinyCfg() *hfconfig.Config {
	return &hfconfig.Config{
		HiddenSize: tHidden, IntermediateSize: tInter, NumHiddenLayers: 1,
		NumAttentionHeads: tHeads, NumKeyValueHeads: tKV,
		RMSNormEps: 1e-5, RopeTheta: 10000, VocabSize: tVocab, EOS: -1,
	}
}

// --- float64 reference implementation (independent of kern/session) ---

type refState struct {
	w      map[string][]float32
	kcache [][]float64
	vcache [][]float64
	pos    int
}

func rms(x []float64, scale []float32, eps float64) []float64 {
	var ss float64
	for _, v := range x {
		ss += v * v
	}
	r := math.Sqrt(ss/float64(len(x)) + eps)
	out := make([]float64, len(x))
	for i := range x {
		out[i] = x[i] / r * float64(scale[i])
	}
	return out
}

func matvec(w []float32, x []float64, rows, cols int) []float64 {
	out := make([]float64, rows)
	for i := 0; i < rows; i++ {
		var s float64
		for j := 0; j < cols; j++ {
			s += float64(w[i*cols+j]) * x[j]
		}
		out[i] = s
	}
	return out
}

func rope(x []float64, pos int, heads, hd int, theta float64) {
	for h := 0; h < heads; h++ {
		for i := 0; i < hd/2; i++ {
			ang := float64(pos) * math.Pow(theta, -2*float64(i)/float64(hd))
			c, s := math.Cos(ang), math.Sin(ang)
			a, b := x[h*hd+2*i], x[h*hd+2*i+1]
			x[h*hd+2*i] = a*c - b*s
			x[h*hd+2*i+1] = b*c + a*s
		}
	}
}

func (r *refState) step(id int) []float64 {
	w := r.w
	emb := w["model.embed_tokens.weight"]
	x := make([]float64, tHidden)
	for i := range x {
		x[i] = float64(emb[id*tHidden+i])
	}
	h := rms(x, w["model.layers.0.input_layernorm.weight"], 1e-5)
	q := matvec(w["model.layers.0.self_attn.q_proj.weight"], h, tHidden, tHidden)
	k := matvec(w["model.layers.0.self_attn.k_proj.weight"], h, tKV*tHeadD, tHidden)
	v := matvec(w["model.layers.0.self_attn.v_proj.weight"], h, tKV*tHeadD, tHidden)
	rope(q, r.pos, tHeads, tHeadD, 10000)
	rope(k, r.pos, tKV, tHeadD, 10000)
	r.kcache = append(r.kcache, k)
	r.vcache = append(r.vcache, v)
	attn := make([]float64, tHidden)
	for head := 0; head < tHeads; head++ {
		kvHead := head / (tHeads / tKV)
		scores := make([]float64, len(r.kcache))
		max := math.Inf(-1)
		for p := range r.kcache {
			var dot float64
			for d := 0; d < tHeadD; d++ {
				dot += q[head*tHeadD+d] * r.kcache[p][kvHead*tHeadD+d]
			}
			scores[p] = dot / math.Sqrt(tHeadD)
			if scores[p] > max {
				max = scores[p]
			}
		}
		var sum float64
		for p := range scores {
			scores[p] = math.Exp(scores[p] - max)
			sum += scores[p]
		}
		for d := 0; d < tHeadD; d++ {
			var acc float64
			for p := range scores {
				acc += scores[p] / sum * r.vcache[p][kvHead*tHeadD+d]
			}
			attn[head*tHeadD+d] = acc
		}
	}
	o := matvec(w["model.layers.0.self_attn.o_proj.weight"], attn, tHidden, tHidden)
	for i := range x {
		x[i] += o[i]
	}
	h2 := rms(x, w["model.layers.0.post_attention_layernorm.weight"], 1e-5)
	gate := matvec(w["model.layers.0.mlp.gate_proj.weight"], h2, tInter, tHidden)
	up := matvec(w["model.layers.0.mlp.up_proj.weight"], h2, tInter, tHidden)
	mid := make([]float64, tInter)
	for i := range mid {
		mid[i] = gate[i] / (1 + math.Exp(-gate[i])) * up[i]
	}
	down := matvec(w["model.layers.0.mlp.down_proj.weight"], mid, tHidden, tInter)
	for i := range x {
		x[i] += down[i]
	}
	hn := rms(x, w["model.norm.weight"], 1e-5)
	r.pos++
	return matvec(w["lm_head.weight"], hn, tVocab, tHidden)
}

func argmax(xs []float64) int {
	best := 0
	for i := 1; i < len(xs); i++ {
		if xs[i] > xs[best] {
			best = i
		}
	}
	return best
}

func TestGoldenGreedyMatchesReference(t *testing.T) {
	store, w := tinyStore()
	m, err := session.LoadModel(tinyCfg(), store)
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	s, err := session.NewSession(m, nil, session.Sampling{}, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	prompt := []int{1, 2}
	got, err := s.GenerateIDs(context.Background(), prompt, 3, nil)
	if err != nil {
		t.Fatalf("GenerateIDs: %v", err)
	}
	ref := &refState{w: w}
	var logits []float64
	for _, id := range prompt {
		logits = ref.step(id)
	}
	var want []int
	for i := 0; i < 3; i++ {
		n := argmax(logits)
		want = append(want, n)
		if i < 2 {
			logits = ref.step(n)
		}
	}
	if len(got) != len(want) {
		t.Fatalf("generated %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("token %d = %d, want %d (got %v want %v)", i, got[i], want[i], got, want)
		}
	}
}

func TestSessionValidationAndCancel(t *testing.T) {
	store, _ := tinyStore()
	m, err := session.LoadModel(tinyCfg(), store)
	if err != nil {
		t.Fatal(err)
	}
	s, err := session.NewSession(m, nil, session.Sampling{}, 8)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if _, err := s.GenerateIDs(context.Background(), nil, 1, nil); err == nil {
		t.Fatal("accepted empty prompt")
	}
	if _, err := s.GenerateIDs(context.Background(), []int{99}, 1, nil); err == nil {
		t.Fatal("accepted out-of-vocab id")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := s.GenerateIDs(ctx, []int{1}, 2, nil); err == nil {
		t.Fatal("ignored cancelled context")
	}
	if _, err := s.GenerateIDs(context.Background(), []int{1, 2, 3}, 6, nil); err == nil {
		t.Fatal("accepted context overflow")
	}
	// Callback error propagates wrapped and stops generation.
	boom := context.DeadlineExceeded
	if _, err := s.GenerateIDs(context.Background(), []int{1}, 3, func(int) error { return boom }); err == nil {
		t.Fatal("swallowed callback error")
	}
	s.Reset()
	if _, err := s.GenerateIDs(context.Background(), []int{1}, 1, nil); err != nil {
		t.Fatalf("after Reset: %v", err)
	}
}

// TestTuningPreservesOutput: threads and KV block size trade memory/speed
// only; the generated tokens must be identical to the default configuration.
func TestTuningPreservesOutput(t *testing.T) {
	store, _ := tinyStore()
	m, err := session.LoadModel(tinyCfg(), store)
	if err != nil {
		t.Fatal(err)
	}
	run := func(opts ...session.Option) []int {
		s, err := session.NewSession(m, nil, session.Sampling{}, 64, opts...)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		ids, err := s.GenerateIDs(context.Background(), []int{1, 2}, 4, nil)
		if err != nil {
			t.Fatal(err)
		}
		return ids
	}
	base := run()
	tuned := run(session.WithThreads(2), session.WithKVBlockTokens(2))
	if len(base) != len(tuned) {
		t.Fatalf("tuned generated %d tokens, default %d", len(tuned), len(base))
	}
	for i := range base {
		if base[i] != tuned[i] {
			t.Fatalf("token %d differs: tuned %d vs default %d", i, tuned[i], base[i])
		}
	}
	if _, err := session.NewSession(m, nil, session.Sampling{}, 8, session.WithThreads(0)); err == nil {
		t.Fatal("accepted zero threads")
	}
	if _, err := session.NewSession(m, nil, session.Sampling{}, 8, session.WithKVBlockTokens(0)); err == nil {
		t.Fatal("accepted zero KV block tokens")
	}
}
