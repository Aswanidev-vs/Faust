package kern

import (
	"fmt"
	"math"
)

// Attention is the scalar multi-head attention kernel over a contiguous KV
// cache. It is not a registry op: cache layout and position change every
// decode step, so the session runtime calls it directly (Phase 3); a graph
// Attention op belongs to the Phase 5/8 fused-kernel work.
//
// Layouts (all row-major, no padding):
//   - q:       [heads*headDim], head h at q[h*headDim:(h+1)*headDim]
//   - kCache:  [kvHeads*positions*headDim], (kvHead, pos) block contiguous
//   - vCache:  same layout as kCache
//   - scores:  caller scratch, len(scores) >= positions
//   - dst:     [heads*headDim]
//
// Head h attends to KV head h/(heads/kvHeads) (GQA grouping). Scale is
// 1/sqrt(headDim) with max-subtracted softmax, matching ScalarSoftmax.
func Attention(dst, q, kCache, vCache, scores []float32, heads, kvHeads, headDim, positions int) error {
	return AttentionStrided(dst, q, kCache, vCache, scores, heads, kvHeads, headDim, positions, positions)
}

// AttentionStrided is Attention over a cache gathered at a larger stride:
// each KV head block holds stride positions, but only the first positions
// are attended. Batched prefill gathers once at the chunk-end stride and
// queries causal prefixes of it.
func AttentionStrided(dst, q, kCache, vCache, scores []float32, heads, kvHeads, headDim, positions, stride int) error {
	if heads <= 0 || kvHeads <= 0 || headDim <= 0 || positions <= 0 {
		return fmt.Errorf("Attention: heads/kvHeads/headDim/positions must be positive: %w", ErrShape)
	}
	if stride < positions {
		return fmt.Errorf("Attention: stride %d < positions %d: %w", stride, positions, ErrShape)
	}
	if heads%kvHeads != 0 {
		return fmt.Errorf("Attention: heads %d not a multiple of kvHeads %d: %w", heads, kvHeads, ErrShape)
	}
	qLen := heads * headDim
	kvLen := kvHeads * stride * headDim
	if err := checkLen("Attention", "dst", len(dst), qLen); err != nil {
		return err
	}
	if err := checkLen("Attention", "q", len(q), qLen); err != nil {
		return err
	}
	// Cache buffers are context-sized scratch in the session runtime; only
	// the first kvHeads*positions*headDim entries are read.
	if len(kCache) < kvLen {
		return fmt.Errorf("Attention: kCache: %w: got %d, want >= %d", ErrShape, len(kCache), kvLen)
	}
	if len(vCache) < kvLen {
		return fmt.Errorf("Attention: vCache: %w: got %d, want >= %d", ErrShape, len(vCache), kvLen)
	}
	if len(scores) < positions {
		return fmt.Errorf("Attention: scores: %w: got %d, want >= %d", ErrShape, len(scores), positions)
	}

	group := heads / kvHeads
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	sc := scores[:positions]
	for h := 0; h < heads; h++ {
		kvHead := h / group
		qh := q[h*headDim : (h+1)*headDim]
		base := kvHead * stride * headDim
		max := float32(math.Inf(-1))
		for p := 0; p < positions; p++ {
			kh := kCache[base+p*headDim : base+(p+1)*headDim]
			var dot float32
			for d := 0; d < headDim; d++ {
				dot += qh[d] * kh[d]
			}
			s := dot * scale
			sc[p] = s
			if s > max {
				max = s
			}
		}
		var sum float32
		for p := 0; p < positions; p++ {
			e := float32(math.Exp(float64(sc[p] - max)))
			sc[p] = e
			sum += e
		}
		out := dst[h*headDim : (h+1)*headDim]
		for d := range out {
			out[d] = 0
		}
		for p := 0; p < positions; p++ {
			w := sc[p] / sum
			vh := vCache[base+p*headDim : base+(p+1)*headDim]
			for d := 0; d < headDim; d++ {
				out[d] += w * vh[d]
			}
		}
	}
	return nil
}
