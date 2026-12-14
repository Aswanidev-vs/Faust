package session

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"runtime"

	"faust/internal/kern"
	"faust/internal/kvcache"
	"faust/internal/tokenizer"
)

// DefaultContextLen is used when NewSession is given a non-positive length.
const DefaultContextLen = 2048

// Session is one decode stream: KV cache, scratch buffers and RNG. It is NOT
// safe for concurrent use (ARCH §13); concurrent sessions must use separate
// Session values sharing the read-only Model.
type Session struct {
	m        *Model
	bpe      *tokenizer.BPE
	sampling Sampling
	rng      *rand.Rand
	ctxLen   int
	kv       *kvcache.Cache
	pos      int
	closed   bool
	threads  int

	args   [3][]float32
	x      []float32
	h      []float32
	q      []float32
	k      []float32
	v      []float32
	attn   []float32
	aux    []float32 // output-projection and down-projection result
	gate   []float32
	up     []float32
	mid    []float32
	tmp    []float32
	cosT   []float32
	sinT   []float32
	cosK   []float32
	sinK   []float32
	scores []float32
	kScr   []float32
	vScr   []float32
	logits []float32
	probs  []float32

	// LFM3 conv state per layer: (L-1)*hidden floats.
	convStates [][]float32
}

// Option tunes a Session at construction. Tuning must never change the
// generated tokens: it only trades memory against speed (asserted by tests
// comparing tuned and default greedy output).
type Option func(*options) error

type options struct {
	threads     int // >1 enables parallel MatVec rows
	blockTokens int // KV cache block size (0 = kvcache default)
}

// DefaultThreads is the worker count used when WithThreads is not given:
// every logical CPU, capped at 16. Like llama.cpp's decode threadpool it
// defaults to the machine (a single-threaded default made generation
// ~3x slower for no correctness benefit: row-split matvecs compute each
// row's dot in the same order regardless of worker count, so tokens are
// unchanged). runRows still serializes small ops below its work
// threshold, so tiny models pay no fan-out cost.
func DefaultThreads() int {
	return min(max(runtime.NumCPU(), 1), 16)
}

// WithThreads sets the worker count for wide MatVec ops. Omitting it
// selects DefaultThreads; 1 keeps the single-threaded path.
func WithThreads(n int) Option {
	return func(o *options) error {
		if n <= 0 {
			return fmt.Errorf("session: threads must be positive, got %d", n)
		}
		o.threads = n
		return nil
	}
}

// WithKVBlockTokens sets the KV cache block size: smaller blocks waste less
// memory on short sequences, larger blocks mean fewer blocks per prefix.
func WithKVBlockTokens(n int) Option {
	return func(o *options) error {
		if n <= 0 {
			return fmt.Errorf("session: KV block tokens must be positive, got %d", n)
		}
		o.blockTokens = n
		return nil
	}
}

// NewSession prepares decode state for m. bpe may be nil when only token ids
// are generated (GenerateIDs); text generation requires it. ctxLen <= 0
// selects DefaultContextLen. Options tune memory/speed, never results.
func NewSession(m *Model, bpe *tokenizer.BPE, sampling Sampling, ctxLen int, opts ...Option) (*Session, error) {
	if m == nil {
		return nil, fmt.Errorf("session: nil model")
	}
	if ctxLen <= 0 {
		ctxLen = DefaultContextLen
	}
	var o options
	for i, opt := range opts {
		if opt == nil {
			return nil, fmt.Errorf("session: option %d is nil", i)
		}
		if err := opt(&o); err != nil {
			return nil, err
		}
	}
	kv, err := kvcache.New(len(m.layers), m.kvHeads, m.headDim, ctxLen, o.blockTokens)
	if err != nil {
		return nil, err
	}
	kvWidth := m.kvHeads * m.headDim
	threads := o.threads
	if threads <= 0 {
		threads = DefaultThreads()
	}
	s := &Session{
		m: m, bpe: bpe, sampling: sampling, ctxLen: ctxLen, kv: kv,
		rng:     rand.New(rand.NewSource(sampling.Seed)),
		threads: threads,
		x:       make([]float32, m.hidden),
		h:       make([]float32, m.hidden),
		q:       make([]float32, m.hidden),
		k:       make([]float32, kvWidth),
		v:       make([]float32, kvWidth),
		attn:    make([]float32, m.hidden),
		aux:     make([]float32, max(m.hidden, m.inter)),
		gate:    make([]float32, m.inter),
		up:      make([]float32, m.inter),
		mid:     make([]float32, m.inter),
		tmp:     make([]float32, max(m.inter, 3*m.hidden)),
		cosT:    make([]float32, m.hidden),
		sinT:    make([]float32, m.hidden),
		scores:  make([]float32, ctxLen),
		kScr:    make([]float32, kvWidth*ctxLen),
		vScr:    make([]float32, kvWidth*ctxLen),
		logits:  make([]float32, m.vocab),
		probs:   make([]float32, m.vocab),
	}
	if m.modelType == "lfm3" {
		s.convStates = make([][]float32, len(m.layers))
		for li := range m.layers {
			if m.layers[li].layerType != "conv" {
				continue
			}
			L := m.convLCache
			if L <= 1 {
				L = 2
			}
			s.convStates[li] = make([]float32, (L-1)*m.hidden)
		}
	}
	return s, nil
}

// Remaining returns how many tokens can still be appended before the context
// length is exhausted.
func (s *Session) Remaining() int { return s.ctxLen - s.pos }

// Fork returns a session that shares this session's KV prefix (block-shared,
// copy-on-write) and continues from the same position with fresh scratch and
// a freshly seeded RNG. Writes in either session clone shared blocks first,
// so the two streams diverge without corrupting the shared prefix. This is
// the Phase 8 prefix-sharing primitive; hash-keyed prefix reuse across
// sessions is layered on top by callers.
func (s *Session) Fork() (*Session, error) {
	if s.closed {
		return nil, fmt.Errorf("session: closed")
	}
	child, err := NewSession(s.m, s.bpe, s.sampling, s.ctxLen, WithThreads(s.threads))
	if err != nil {
		return nil, err
	}
	forked, err := s.kv.Fork()
	if err != nil {
		child.Close()
		return nil, err
	}
	child.kv.Close() // unused empty cache from NewSession
	child.kv = forked
	child.pos = s.pos
	for li := range child.convStates {
		if s.convStates[li] != nil {
			copy(child.convStates[li], s.convStates[li])
		}
	}
	return child, nil
}

// Reset drops all cached context: the next Generate starts at position 0.
func (s *Session) Reset() {
	if s.closed {
		return
	}
	s.kv.Close()
	kv, err := kvcache.New(len(s.m.layers), s.m.kvHeads, s.m.headDim, s.ctxLen, 0)
	if err == nil {
		s.kv = kv
	}
	s.pos = 0
	for li := range s.convStates {
		clear(s.convStates[li])
	}
	// Reseed so a reset sequence is reproducible with the same sampling seed.
	s.rng = rand.New(rand.NewSource(s.sampling.Seed))
}

// Close releases the KV cache. It is idempotent.
func (s *Session) Close() error {
	if s.closed || s == nil {
		return nil
	}
	s.closed = true
	s.kv.Close()
	return nil
}

// GenerateIDs prefills ids, then streams up to maxNew sampled tokens to fn.
// ctx is checked between steps; an fn error stops generation and is returned
// wrapped. Generation stops early after an EOS token is emitted.
func (s *Session) GenerateIDs(ctx context.Context, ids []int, maxNew int, fn func(id int) error) ([]int, error) {
	if s.closed {
		return nil, fmt.Errorf("session: closed")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("session: empty prompt")
	}
	if maxNew <= 0 {
		return nil, fmt.Errorf("session: maxNew %d must be positive", maxNew)
	}
	if s.pos+len(ids)+maxNew > s.ctxLen {
		return nil, fmt.Errorf("session: prompt+maxNew exceeds context length %d", s.ctxLen)
	}
	for _, id := range ids {
		if id < 0 || id >= s.m.vocab {
			return nil, fmt.Errorf("session: token id %d out of range [0,%d)", id, s.m.vocab)
		}
	}
	var logits []float32
	if s.m.modelType == "lfm3" && len(ids) > 1 {
		l, err := s.prefillLFM3(ctx, ids)
		if err != nil {
			return nil, err
		}
		logits = l
	} else {
		for _, id := range ids {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			l, err := s.step(id)
			if err != nil {
				return nil, err
			}
			logits = l
		}
	}
	var out []int
	for i := 0; i < maxNew; i++ {
		if err := ctx.Err(); err != nil {
			return out, err
		}
		next, err := sampleToken(logits, s.probs, s.sampling, s.rng)
		if err != nil {
			return out, err
		}
		out = append(out, next)
		if fn != nil {
			if err := fn(next); err != nil {
				return out, fmt.Errorf("session: token callback: %w", err)
			}
		}
		if next == s.m.eos && s.m.eos >= 0 {
			break
		}
		if i+1 < maxNew {
			l, err := s.step(next)
			if err != nil {
				return out, err
			}
			logits = l
		}
	}
	return out, nil
}

// Generate encodes prompt with the session BPE, then streams (id, piece)
// pairs. Pieces come from the BPE vocabulary; a generated id with no piece
// is an error rather than an empty string.
func (s *Session) Generate(ctx context.Context, prompt string, maxNew int, fn func(id int, piece string) error) error {
	if s.bpe == nil {
		return fmt.Errorf("session: text generation requires a tokenizer")
	}
	ids, err := s.bpe.Encode(prompt)
	if err != nil {
		return err
	}
	// Text generation is open-ended: clamp to the context instead of
	// demanding an exact budget (GenerateIDs keeps the strict check).
	if avail := s.ctxLen - s.pos - len(ids); maxNew > avail {
		maxNew = avail
	}
	if maxNew <= 0 {
		return fmt.Errorf("session: context is full")
	}
	_, err = s.GenerateIDs(ctx, ids, maxNew, func(id int) error {
		if fn == nil {
			return nil
		}
		text, err := s.bpe.Decode([]int{id})
		if err != nil {
			return err
		}
		return fn(id, text)
	})
	return err
}

// step advances one token through the transformer and returns the logits
// buffer (valid until the next step).
func (s *Session) step(tokenID int) ([]float32, error) {
	if s.m.modelType == "lfm3" {
		return s.stepLFM3(tokenID)
	}
	m := s.m
	pos := s.pos
	if err := m.emb.EmbRow(s.x, tokenID, m.hidden); err != nil {
		return nil, fmt.Errorf("session: embedding: %w", err)
	}
	theta := m.cfg.RopeTheta
	if theta == 0 {
		theta = 10000
	}
	s.ropeTables(pos, theta)
	for li := range m.layers {
		lw := &m.layers[li]
		// RMSNorm → Q/K/V.
		s.args[0], s.args[1] = s.x, lw.norm
		if err := kern.ScalarRMSNorm(s.h, s.args[:2], kern.Attrs{Cols: m.hidden, Eps: m.eps}); err != nil {
			return nil, fmt.Errorf("session: layer %d rmsnorm: %w", li, err)
		}
		kvRows := m.kvHeads * m.headDim
		if err := s.matvec(s.q, lw.q, s.h, m.hidden, m.hidden); err != nil {
			return nil, fmt.Errorf("session: layer %d q: %w", li, err)
		}
		if err := s.matvec(s.k, lw.k, s.h, kvRows, m.hidden); err != nil {
			return nil, fmt.Errorf("session: layer %d k: %w", li, err)
		}
		if err := s.matvec(s.v, lw.v, s.h, kvRows, m.hidden); err != nil {
			return nil, fmt.Errorf("session: layer %d v: %w", li, err)
		}
		// RoPE over Q/K (interleaved pairs; cos/sin repeat per head).
		{
			s.args[0], s.args[1], s.args[2] = s.q, s.cosT, s.sinT
			if err := kern.ScalarRoPE(s.q, s.args[:3], kern.Attrs{}); err != nil {
				return nil, fmt.Errorf("session: layer %d rope q: %w", li, err)
			}
		}
		{
			// K is kvWidth long; build per-head tables sized kvWidth by
			// reusing the head-dimension angles across KV heads.
			s.args[0] = s.k
			cosK, sinK := s.kvCosSin()
			s.args[1], s.args[2] = cosK, sinK
			if err := kern.ScalarRoPE(s.k, s.args[:3], kern.Attrs{}); err != nil {
				return nil, fmt.Errorf("session: layer %d rope k: %w", li, err)
			}
		}
		if _, err := s.kv.Append(li, s.k, s.v); err != nil {
			return nil, fmt.Errorf("session: layer %d kv append: %w", li, err)
		}
		if err := s.kv.Gather(li, pos+1, s.kScr, s.vScr); err != nil {
			return nil, fmt.Errorf("session: layer %d kv gather: %w", li, err)
		}
		if err := kern.Attention(s.attn, s.q, s.kScr, s.vScr, s.scores, m.heads, m.kvHeads, m.headDim, pos+1); err != nil {
			return nil, fmt.Errorf("session: layer %d attention: %w", li, err)
		}
		if err := s.matvec(s.aux[:m.hidden], lw.o, s.attn, m.hidden, m.hidden); err != nil {
			return nil, fmt.Errorf("session: layer %d o: %w", li, err)
		}
		s.args[0], s.args[1] = s.x, s.aux[:m.hidden]
		if err := kern.ScalarAdd(s.x, s.args[:2], kern.Attrs{}); err != nil {
			return nil, fmt.Errorf("session: layer %d residual: %w", li, err)
		}
		// SwiGLU MLP.
		s.args[0], s.args[1] = s.x, lw.ffnNorm
		if err := kern.ScalarRMSNorm(s.h, s.args[:2], kern.Attrs{Cols: m.hidden, Eps: m.eps}); err != nil {
			return nil, fmt.Errorf("session: layer %d ffn rmsnorm: %w", li, err)
		}
		if err := s.matvec(s.gate, lw.gate, s.h, m.inter, m.hidden); err != nil {
			return nil, fmt.Errorf("session: layer %d gate: %w", li, err)
		}
		if err := s.matvec(s.up, lw.up, s.h, m.inter, m.hidden); err != nil {
			return nil, fmt.Errorf("session: layer %d up: %w", li, err)
		}
		s.args[0] = s.gate
		if err := kern.ScalarSiLU(s.tmp[:m.inter], s.args[:1], kern.Attrs{}); err != nil {
			return nil, fmt.Errorf("session: layer %d silu: %w", li, err)
		}
		s.args[0], s.args[1] = s.tmp[:m.inter], s.up
		if err := kern.ScalarMul(s.mid, s.args[:2], kern.Attrs{}); err != nil {
			return nil, fmt.Errorf("session: layer %d mul: %w", li, err)
		}
		if err := s.matvec(s.aux[:m.hidden], lw.down, s.mid, m.hidden, m.inter); err != nil {
			return nil, fmt.Errorf("session: layer %d down: %w", li, err)
		}
		s.args[0], s.args[1] = s.x, s.aux[:m.hidden]
		if err := kern.ScalarAdd(s.x, s.args[:2], kern.Attrs{}); err != nil {
			return nil, fmt.Errorf("session: layer %d residual2: %w", li, err)
		}
	}
	s.args[0], s.args[1] = s.x, m.finalNorm
	if err := kern.ScalarRMSNorm(s.h, s.args[:2], kern.Attrs{Cols: m.hidden, Eps: m.eps}); err != nil {
		return nil, fmt.Errorf("session: final rmsnorm: %w", err)
	}
	head := m.lmHead
	if head.IsZero() {
		head = m.emb
	}
	if err := s.matvec(s.logits, head, s.h, m.vocab, m.hidden); err != nil {
		return nil, fmt.Errorf("session: lm head: %w", err)
	}
	s.pos++
	return s.logits, nil
}

// ropeTables fills cosT/sinT (len hidden) for position pos, repeating the
// per-head angles across query heads. Only even entries are read by
// ScalarRoPE, but both slots of a pair are set so the tables stay honest.
func (s *Session) ropeTables(pos int, theta float64) {
	hd := s.m.headDim
	for h := 0; h < s.m.heads; h++ {
		for i := 0; i < hd/2; i++ {
			angle := float64(pos) * math.Pow(theta, -2*float64(i)/float64(hd))
			c, sn := float32(math.Cos(angle)), float32(math.Sin(angle))
			idx := h*hd + 2*i
			s.cosT[idx], s.cosT[idx+1] = c, c
			s.sinT[idx], s.sinT[idx+1] = sn, sn
		}
	}
}

// kvCosSin returns angle tables sized for the K cache width. kvHeads may be
// smaller than heads, so a dedicated slice is sized once per session lazily
// through the same scratch fields (allocated on first use).
func (s *Session) kvCosSin() ([]float32, []float32) {
	kvWidth := s.m.kvHeads * s.m.headDim
	if len(s.cosK) != kvWidth {
		s.cosK = make([]float32, kvWidth)
		s.sinK = make([]float32, kvWidth)
	}
	hd := s.m.headDim
	theta := s.m.cfg.RopeTheta
	if theta == 0 {
		theta = 10000
	}
	for h := 0; h < s.m.kvHeads; h++ {
		for i := 0; i < hd/2; i++ {
			angle := float64(s.pos) * math.Pow(theta, -2*float64(i)/float64(hd))
			c, sn := float32(math.Cos(angle)), float32(math.Sin(angle))
			idx := h*hd + 2*i
			s.cosK[idx], s.cosK[idx+1] = c, c
			s.sinK[idx], s.sinK[idx+1] = sn, sn
		}
	}
	return s.cosK, s.sinK
}

// matvec runs one matrix-vector product. The session's worker count selects
// row parallelism inside the fused kernel; results are unchanged.
func (s *Session) matvec(dst []float32, w matWeight, in []float32, rows, cols int) error {
	return w.MatVec(dst, in, rows, cols, s.threads)
}

// CountTokens returns the token count of text under the session's BPE. It
// reuses the same encoder as generation, so a reported input count matches
// what Generate actually fed to the model.
func (s *Session) CountTokens(text string) (int, error) {
	if s.bpe == nil {
		return 0, fmt.Errorf("session: no tokenizer")
	}
	ids, err := s.bpe.Encode(text)
	if err != nil {
		return 0, err
	}
	return len(ids), nil
}
