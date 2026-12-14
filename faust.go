// Package faust is Faust's public inference API (ARCHITECTURE.md §13): open an
// engine, load a model, run a session. Everything below it is internal, so
// this file is the whole supported surface and the only place API stability
// promises apply.
//
// Phase 3 scope: Llama-class GGUF/Safetensors models on the CPU backend with
// greedy or seeded sampling. Vulkan is probed but not executable until Phase 5;
// asking for it explicitly is an error, auto placement falls back to CPU.
package faust

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"

	"faust/internal/format"
	"faust/internal/format/ggufx"
	"faust/internal/format/hfconfig"
	"faust/internal/format/safetensors"
	"faust/internal/hw"
	"faust/internal/mmapx"
	"faust/internal/session"
	"faust/internal/tokenizer"
)

// Backend selects the execution backend.
type Backend uint8

const (
	// BackendAuto uses the GPU when a usable one exists, else the CPU.
	BackendAuto Backend = iota
	// BackendCPU forces the CPU backend (always available).
	BackendCPU
	// BackendVulkan forces Vulkan; it errors while the Phase 5 backend is absent.
	BackendVulkan
)

// DeviceInfo describes one available device.
type DeviceInfo struct {
	Kind string `json:"kind"` // "cpu" or "vulkan"
	Name string `json:"name"`
}

// Sampling configures token choice. Temperature 0 is greedy; TopK/TopP <= 0
// disable their filters; Seed makes stochastic sampling reproducible.
type Sampling struct {
	Temperature float64
	TopK        int
	TopP        float64
	Seed        int64
}

// Token is one generated token: its id and decoded text piece.
type Token struct {
	ID   int
	Text string
}

// ErrClosed reports use of a Model or Session after Close.
var ErrClosed = errors.New("faust: closed")

// --- Engine ---

type engineOptions struct {
	backend   Backend
	budget    int64
	hasBudget bool
	gcPercent int // 0 = default policy (200 with a budget, otherwise untouched)
	gpuLayers int // 0 = unset/none (CPU only); -1 = all fitting the GPU budget; >0 = last N layers
}

// Option configures Open.
type Option func(*engineOptions) error

// WithBackend selects the execution backend.
func WithBackend(b Backend) Option {
	return func(o *engineOptions) error {
		if b != BackendAuto && b != BackendCPU && b != BackendVulkan {
			return fmt.Errorf("faust: unknown backend %d", b)
		}
		o.backend = b
		return nil
	}
}

// WithMemoryBudget sets a soft Go heap limit (and bounds weight mappings).
// Zero or negative budgets are rejected: Faust always runs with a known
// deployment budget rather than an unbounded heap (ARCH §8).
func WithMemoryBudget(bytes int64) Option {
	return func(o *engineOptions) error {
		if bytes <= 0 {
			return fmt.Errorf("faust: memory budget must be positive, got %d", bytes)
		}
		o.budget, o.hasBudget = bytes, true
		return nil
	}
}

// WithGPUOffloadLayers offloads quantized layer weights to the GPU backend
// at LoadModel time: -1 offloads as many layers as fit the GPU memory
// budget, n > 0 offloads the last n layers (plus the output matrix, budget
// permitting), and 0 (the default) keeps everything on the CPU. It errors
// when no GPU backend is registered (build with -tags faust_vulkan).
func WithGPUOffloadLayers(n int) Option {
	return func(o *engineOptions) error {
		if n < -1 {
			return fmt.Errorf("faust: GPU offload layers must be >= -1, got %d", n)
		}
		o.gpuLayers = n
		return nil
	}
}

// applyOffload uploads GPU layers for m when configured. On error m is closed
// (releasing any GPU handles and the underlying store session.LoadModel
// retains) before the error is returned, so LoadModel never leaks a
// half-offloaded model.
func (o engineOptions) applyOffload(m *Model) error {
	if o.gpuLayers == 0 || m == nil || m.sm == nil {
		return nil
	}
	if _, _, err := m.sm.OffloadGPULayers(o.gpuLayers); err != nil {
		_ = m.Close()
		return err
	}
	return nil
}

// WithGCPercent overrides the heap growth target. The GC always stays on:
// non-positive values are rejected (ARCH §8 never disables the GC).
func WithGCPercent(p int) Option {
	return func(o *engineOptions) error {
		if p <= 0 {
			return fmt.Errorf("faust: GC percent must be positive, got %d", p)
		}
		o.gcPercent = p
		return nil
	}
}

// Engine owns device availability and load configuration.
type Engine struct {
	opts engineOptions
}

// Open prepares an Engine. It never fails because a GPU is absent; it fails
// only for invalid options or an explicitly forced unavailable backend.
func Open(opts ...Option) (*Engine, error) {
	o := engineOptions{backend: BackendAuto, budget: -1}
	for i, opt := range opts {
		if opt == nil {
			return nil, fmt.Errorf("faust: option %d is nil", i)
		}
		if err := opt(&o); err != nil {
			return nil, err
		}
	}
	if o.backend == BackendVulkan {
		if _, err := hw.VulkanDevices(); err != nil {
			return nil, fmt.Errorf("faust: Vulkan backend requested but unavailable: %w", err)
		}
	}
	if o.hasBudget {
		// Phase-0 B8: with a memory limit always set, GOGC 200 cut GC time
		// roughly in half versus the default 100 while the limit kept the
		// process safe under pressure (ARCH §8 point 1). GC stays on.
		debug.SetMemoryLimit(o.budget)
	}
	switch {
	case o.gcPercent > 0:
		debug.SetGCPercent(o.gcPercent)
	case o.hasBudget:
		debug.SetGCPercent(200)
	}
	return &Engine{opts: o}, nil
}

// Devices lists the CPU plus any Vulkan devices a registered probe reports.
func (e *Engine) Devices() []DeviceInfo {
	c := hw.Info()
	out := []DeviceInfo{{Kind: "cpu", Name: c.GOARCH + "/" + strconv.Itoa(c.NumCPU) + " logical CPUs"}}
	if gpus, err := hw.VulkanDevices(); err == nil {
		for _, g := range gpus {
			out = append(out, DeviceInfo{Kind: "vulkan", Name: g.Name})
		}
	}
	return out
}

// LoadModel validates and loads path (.gguf, or .safetensors with its
// config.json/tokenizer.json siblings) into a ready Model. Every failure is
// reported here, before any session exists (ARCH §13).
func (e *Engine) LoadModel(ctx context.Context, path string) (*Model, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if e == nil {
		return nil, fmt.Errorf("faust: nil engine")
	}
	head := make([]byte, 32)
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("faust: open %q: %w", path, err)
	}
	n, readErr := f.Read(head)
	_ = f.Close()
	if readErr != nil && n == 0 {
		return nil, fmt.Errorf("faust: read %q: %w", path, readErr)
	}
	switch format.Sniff(head[:n]) {
	case format.GGUF:
		m, err := loadGGUF(path)
		if err != nil {
			return nil, err
		}
		if err := e.opts.applyOffload(m); err != nil {
			return nil, err
		}
		return m, nil
	case format.Safetensors:
		m, err := loadSafetensors(path, e.opts.budget)
		if err != nil {
			return nil, err
		}
		if err := e.opts.applyOffload(m); err != nil {
			return nil, err
		}
		return m, nil
	case format.Pickle:
		return nil, fmt.Errorf("faust: %q: %w (convert .pt/.bin offline first)", path, format.ErrPickle)
	default:
		return nil, fmt.Errorf("faust: %q: unrecognized model container", path)
	}
}

func loadGGUF(path string) (*Model, error) {
	g, err := ggufx.Open(path, ggufx.Limits{})
	if err != nil {
		return nil, err
	}
	cfg, err := configFromGGUF(g)
	if err != nil {
		_ = g.Close()
		return nil, err
	}
	bpe, err := tokenizerFromGGUF(g)
	if err != nil {
		_ = g.Close()
		return nil, err
	}
	sm, err := session.LoadModel(cfg, g)
	if err != nil {
		// session.LoadModel closed g before returning; do not close again.
		return nil, err
	}
	return &Model{sm: sm, bpe: bpe}, nil
}

// safetensorsOwnedStore wraps a safetensors store and the mmap it borrows,
// closing the store first and the mapping second.
type safetensorsOwnedStore struct {
	st     format.Store // the safetensors store
	mapped *mmapx.File  // mapping returned by mmapx.Open
}

func (s safetensorsOwnedStore) Names() []string { return s.st.Names() }

func (s safetensorsOwnedStore) Weight(name string) (format.Weight, bool) {
	return s.st.Weight(name)
}

func (s safetensorsOwnedStore) Close() error {
	err := s.st.Close()
	if cerr := s.mapped.Close(); err == nil {
		err = cerr
	}
	return err
}

func loadSafetensors(path string, budget int64) (*Model, error) {
	dir := filepath.Dir(path)
	cfgData, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("faust: safetensors requires config.json beside it: %w", err)
	}
	cfg, err := hfconfig.Load(cfgData)
	if err != nil {
		return nil, err
	}
	tokData, err := os.ReadFile(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, fmt.Errorf("faust: safetensors requires tokenizer.json beside it: %w", err)
	}
	v, err := tokenizer.FromHFJSON(tokData)
	if err != nil {
		return nil, err
	}
	bpe, err := tokenizer.NewBPE(v, nil, true)
	if err != nil {
		return nil, err
	}
	mapped, err := mmapx.Open(path, budget)
	if err != nil {
		return nil, err
	}
	st, err := safetensors.Open(mapped.Bytes())
	if err != nil {
		_ = mapped.Close()
		return nil, err
	}
	owned := safetensorsOwnedStore{st: st, mapped: mapped}
	sm, err := session.LoadModel(cfg, owned)
	if err != nil {
		// session.LoadModel closed owned (st, then mapped) before returning.
		return nil, err
	}
	return &Model{sm: sm, bpe: bpe}, nil
}

// configFromGGUF reads model hyperparameters GGUF stores under the
// architecture namespace into the same Config the HF json path produces.
func configFromGGUF(g *ggufx.Model) (*hfconfig.Config, error) {
	rawArch, _ := g.Meta("general.architecture")
	archStr, _ := rawArch.(string)
	if archStr == "" {
		archStr = "llama"
	}
	if archStr != "llama" && archStr != "lfm3" {
		return nil, fmt.Errorf("faust: unsupported GGUF architecture %q (only llama, lfm3)", archStr)
	}
	metaInt := func(key string) int {
		v, _ := g.Meta(key)
		return toInt(v)
	}
	metaFloat := func(key string, def float64) float64 {
		v, ok := g.Meta(key)
		if !ok {
			return def
		}
		return toFloat(v)
	}
	prefix := archStr + "."

	if archStr == "llama" {
		cfg := &hfconfig.Config{
			ModelType:         "llama",
			HiddenSize:        metaInt(prefix + "embedding_length"),
			IntermediateSize:  metaInt(prefix + "feed_forward_length"),
			NumHiddenLayers:   metaInt(prefix + "block_count"),
			NumAttentionHeads: metaInt(prefix + "attention.head_count"),
			NumKeyValueHeads:  metaInt(prefix + "attention.head_count_kv"),
			RMSNormEps:        metaFloat(prefix+"attention.layer_norm_rms_epsilon", 1e-5),
			RopeTheta:         metaFloat(prefix+"rope.freq_base", 10000),
			EOS:               metaIntDefault(g, "tokenizer.ggml.eos_token_id", -1),
		}
		if cfg.NumKeyValueHeads <= 0 {
			cfg.NumKeyValueHeads = cfg.NumAttentionHeads
		}
		if cfg.HiddenSize <= 0 || cfg.IntermediateSize <= 0 || cfg.NumHiddenLayers <= 0 ||
			cfg.NumAttentionHeads <= 0 || cfg.NumKeyValueHeads <= 0 {
			return nil, fmt.Errorf("faust: GGUF is missing llama dimensions (hidden=%d ffn=%d layers=%d heads=%d kv=%d)",
				cfg.HiddenSize, cfg.IntermediateSize, cfg.NumHiddenLayers, cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
		}
		if cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 {
			return nil, fmt.Errorf("faust: heads %d not a multiple of kv heads %d", cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
		}
		return cfg, nil
	}

	// lfm3
	kvHeads := 0
	if raw, ok := g.Meta(prefix + "attention.head_count_kv"); ok {
		switch v := raw.(type) {
		case []int32:
			for _, x := range v {
				if x > 0 {
					kvHeads = int(x)
					break
				}
			}
		case int32:
			if v > 0 {
				kvHeads = int(v)
			}
		default:
			kvHeads = toInt(raw)
		}
	}
	if kvHeads <= 0 {
		kvHeads = 4
	}
	headDim := metaInt(prefix + "attention.key_length")
	if headDim <= 0 {
		hc := metaInt(prefix + "attention.head_count")
		if hc > 0 {
			headDim = metaInt(prefix+"embedding_length") / hc
		}
	}
	convL := metaInt(prefix + "shortconv.l_cache")
	if convL <= 0 {
		convL = 7
	}
	sliding := metaInt(prefix + "attention.sliding_window")
	if sliding <= 0 {
		sliding = 256
	}
	cfg := &hfconfig.Config{
		ModelType:         "lfm3",
		HiddenSize:        metaInt(prefix + "embedding_length"),
		IntermediateSize:  metaInt(prefix + "feed_forward_length"),
		NumHiddenLayers:   metaInt(prefix + "block_count"),
		NumAttentionHeads: metaInt(prefix + "attention.head_count"),
		NumKeyValueHeads:  kvHeads,
		RMSNormEps:        metaFloat(prefix+"attention.layer_norm_rms_epsilon", 1e-5),
		RopeTheta:         metaFloat(prefix+"rope.freq_base", 1e6),
		EOS:               metaIntDefault(g, "tokenizer.ggml.eos_token_id", -1),
		TieWordEmbeddings: true,
		HeadDim:           headDim,
		SlidingWindow:     sliding,
		ConvLCache:        convL,
	}
	if cfg.HiddenSize <= 0 || cfg.IntermediateSize <= 0 || cfg.NumHiddenLayers <= 0 ||
		cfg.NumAttentionHeads <= 0 || cfg.NumKeyValueHeads <= 0 {
		return nil, fmt.Errorf("faust: GGUF is missing lfm3 dimensions (hidden=%d ffn=%d layers=%d heads=%d kv=%d)",
			cfg.HiddenSize, cfg.IntermediateSize, cfg.NumHiddenLayers, cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
	}
	if cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 {
		return nil, fmt.Errorf("faust: heads %d not a multiple of kv heads %d", cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
	}
	t := true
	cfg.UseSandwichNorm = &t
	cfg.UseAttentionGate = &t
	// layer types derived in hfconfig.Load; for direct GGUF, derive here too.
	if cfg.LayerTypes == nil {
		cfg.LayerTypes = make([]string, cfg.NumHiddenLayers)
		for i := 0; i < cfg.NumHiddenLayers; i++ {
			if i%4 == 2 {
				cfg.LayerTypes[i] = "full_attention"
			} else if i%4 == 0 && i > 0 {
				cfg.LayerTypes[i] = "sliding_attention"
			} else {
				cfg.LayerTypes[i] = "conv"
			}
		}
	}
	return cfg, nil
}

func tokenizerFromGGUF(g *ggufx.Model) (*tokenizer.BPE, error) {
	v, err := tokenizer.FromGGUF(g.Meta)
	if err != nil {
		return nil, err
	}
	var merges [][2]string
	if raw, ok := g.Meta("tokenizer.ggml.merges"); ok {
		if list, ok := raw.([]string); ok {
			for _, line := range list {
				a, b, found := strings.Cut(line, " ")
				if !found || a == "" || b == "" {
					return nil, fmt.Errorf("faust: malformed GGUF merge %q", line)
				}
				merges = append(merges, [2]string{a, b})
			}
		}
	}
	// Byte fallback is the last resort for a rune the vocabulary lacks; it
	// only errors when the vocabulary also has no byte pieces.
	return tokenizer.NewBPE(v, merges, true)
}

func metaIntDefault(g *ggufx.Model, key string, def int) int {
	v, ok := g.Meta(key)
	if !ok {
		return def
	}
	return toInt(v)
}

func toInt(v any) int {
	switch x := v.(type) {
	case int:
		return x
	case int32:
		return int(x)
	case int64:
		return int(x)
	case uint32:
		return int(x)
	case uint64:
		return int(x)
	case float32:
		return int(x)
	case float64:
		return int(x)
	}
	return 0
}

func toFloat(v any) float64 {
	switch x := v.(type) {
	case float32:
		return float64(x)
	case float64:
		return x
	case int:
		return float64(x)
	case int32:
		return float64(x)
	case int64:
		return float64(x)
	case uint32:
		return float64(x)
	case uint64:
		return float64(x)
	}
	return 0
}

// --- Model ---

// Model is a fully validated, loaded weight set. It is immutable and safe for
// concurrent use; each Session gets its own mutable state.
type Model struct {
	sm  *session.Model
	bpe *tokenizer.BPE

	mu     sync.Mutex
	closed bool
}

// Close releases the model. It is idempotent; existing Sessions keep their own
// state but NewSession afterwards returns ErrClosed.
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
	if m.sm == nil {
		return nil
	}
	return m.sm.Close()
}

// NewSession creates an independent decode session over m.
func (m *Model) NewSession(opts ...SessionOption) (*Session, error) {
	if m == nil {
		return nil, fmt.Errorf("faust: nil model")
	}
	m.mu.Lock()
	closed := m.closed
	m.mu.Unlock()
	if closed {
		return nil, ErrClosed
	}
	o := sessionOptions{ctxLen: 0, sampling: Sampling{}}
	for i, opt := range opts {
		if opt == nil {
			return nil, fmt.Errorf("faust: session option %d is nil", i)
		}
		if err := opt(&o); err != nil {
			return nil, err
		}
	}
	var sopts []session.Option
	if o.threads > 0 {
		sopts = append(sopts, session.WithThreads(o.threads))
	}
	if o.blockTokens > 0 {
		sopts = append(sopts, session.WithKVBlockTokens(o.blockTokens))
	}
	s, err := session.NewSession(m.sm, m.bpe, session.Sampling{
		Temperature: o.sampling.Temperature,
		TopK:        o.sampling.TopK,
		TopP:        o.sampling.TopP,
		Seed:        o.sampling.Seed,
	}, o.ctxLen, sopts...)
	if err != nil {
		return nil, err
	}
	return &Session{s: s}, nil
}

// --- Session ---

type sessionOptions struct {
	ctxLen      int
	sampling    Sampling
	threads     int
	blockTokens int
}

// SessionOption configures NewSession.
type SessionOption func(*sessionOptions) error

// WithContextLength sets the session's token capacity (prompt + generated).
func WithContextLength(n int) SessionOption {
	return func(o *sessionOptions) error {
		if n <= 0 {
			return fmt.Errorf("faust: context length must be positive, got %d", n)
		}
		o.ctxLen = n
		return nil
	}
}

// WithSampling selects token sampling for the session.
func WithSampling(s Sampling) SessionOption {
	return func(o *sessionOptions) error {
		if s.Temperature < 0 || s.TopK < 0 || s.TopP < 0 || s.TopP > 1 {
			return fmt.Errorf("faust: invalid sampling %+v", s)
		}
		o.sampling = s
		return nil
	}
}

// WithThreads sets decode worker count (>1 splits wide MatVec rows across
// goroutines; the default when unset is all logical CPUs capped at 16).
// Tuning changes speed and memory only, never generated tokens.
func WithThreads(n int) SessionOption {
	return func(o *sessionOptions) error {
		if n <= 0 {
			return fmt.Errorf("faust: threads must be positive, got %d", n)
		}
		o.threads = n
		return nil
	}
}

// WithKVBlockTokens sets the KV-cache block size: small blocks waste less on
// short sequences, large blocks mean fewer blocks per shared prefix.
func WithKVBlockTokens(n int) SessionOption {
	return func(o *sessionOptions) error {
		if n <= 0 {
			return fmt.Errorf("faust: KV block tokens must be positive, got %d", n)
		}
		o.blockTokens = n
		return nil
	}
}

// Session is one decode stream. It is NOT safe for concurrent use; use one
// Session per goroutine (ARCH §13).
type Session struct {
	s *session.Session
}

// Generate streams tokens for prompt until EOS, context exhaustion, ctx
// cancellation, or fn returning an error. Prompt+generation share the KV cache,
// so consecutive calls continue the same conversation; call Reset to restart.
func (s *Session) Generate(ctx context.Context, prompt string, fn func(Token) error) error {
	if s == nil || s.s == nil {
		return ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	remaining := s.s.Remaining()
	if remaining <= 0 {
		return fmt.Errorf("faust: context is full")
	}
	return s.s.Generate(ctx, prompt, remaining, func(id int, piece string) error {
		if fn == nil {
			return nil
		}
		return fn(Token{ID: id, Text: piece})
	})
}

// GenerateText generates up to maxNew tokens and returns their concatenated
// text.
func (s *Session) GenerateText(ctx context.Context, prompt string, maxNew int) (string, error) {
	if s == nil || s.s == nil {
		return "", ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	var b strings.Builder
	if err := s.s.Generate(ctx, prompt, maxNew, func(_ int, piece string) error {
		b.WriteString(piece)
		return nil
	}); err != nil {
		return b.String(), err
	}
	return b.String(), nil
}

// Fork creates a session sharing this session's KV prefix. The two sessions
// diverge copy-on-write: generating in one never disturbs the other.
func (s *Session) Fork() (*Session, error) {
	if s == nil || s.s == nil {
		return nil, ErrClosed
	}
	child, err := s.s.Fork()
	if err != nil {
		return nil, err
	}
	return &Session{s: child}, nil
}

// Reset drops the KV cache so the next Generate starts a fresh sequence.
func (s *Session) Reset() {
	if s != nil && s.s != nil {
		s.s.Reset()
	}
}

// Close releases the session. It is idempotent.
func (s *Session) Close() error {
	if s == nil || s.s == nil {
		return nil
	}
	return s.s.Close()
}

// CountTokens returns how many tokens prompt encodes to under the model's
// tokenizer (the same count Generate uses internally).
func (s *Session) CountTokens(prompt string) (int, error) {
	if s == nil || s.s == nil {
		return 0, ErrClosed
	}
	return s.s.CountTokens(prompt)
}
