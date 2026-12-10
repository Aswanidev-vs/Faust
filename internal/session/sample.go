package session

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

// Sampling configures token choice. Zero Temperature means greedy (argmax);
// TopK/TopP <= 0 disable their filters. Seed makes stochastic sampling
// reproducible: the same seed and logits always yield the same token.
type Sampling struct {
	Temperature float64
	TopK        int
	TopP        float64
	Seed        int64
}

// sampleToken picks one token id from logits. probs is caller scratch of
// len(logits); it is fully overwritten. Determinism: ties break toward the
// lowest id, and the RNG is the session's seeded source.
func sampleToken(logits, probs []float32, cfg Sampling, rng *rand.Rand) (int, error) {
	if len(logits) == 0 {
		return 0, fmt.Errorf("session: empty logits")
	}
	if len(probs) < len(logits) {
		return 0, fmt.Errorf("session: probs scratch %d < logits %d", len(probs), len(logits))
	}
	if cfg.Temperature < 0 || cfg.TopK < 0 || cfg.TopP < 0 || cfg.TopP > 1 {
		return 0, fmt.Errorf("session: invalid sampling %+v", cfg)
	}
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	if cfg.Temperature == 0 {
		return best, nil
	}
	temp := float32(cfg.Temperature)
	max := logits[best]
	var sum float64
	for i, l := range logits {
		e := math.Exp(float64((l - max) / temp))
		probs[i] = float32(e)
		sum += e
	}
	for i := range probs[:len(logits)] {
		probs[i] = float32(float64(probs[i]) / sum)
	}
	if cfg.TopK > 0 && cfg.TopK < len(logits) {
		keep := topKThreshold(probs[:len(logits)], cfg.TopK)
		for i := range probs[:len(logits)] {
			if probs[i] < keep {
				probs[i] = 0
			}
		}
	}
	if cfg.TopP > 0 && cfg.TopP < 1 {
		applyTopP(probs[:len(logits)], cfg.TopP)
	}
	// Renormalize after filtering, then draw.
	var total float64
	for _, p := range probs[:len(logits)] {
		total += float64(p)
	}
	if total <= 0 {
		return best, nil
	}
	r := rng.Float64() * total
	var cum float64
	for i, p := range probs[:len(logits)] {
		cum += float64(p)
		if r < cum {
			return i, nil
		}
	}
	return len(logits) - 1, nil
}

// topKThreshold returns the k-th largest probability: entries below it are
// filtered out (ties at the threshold survive, which only widens the set).
func topKThreshold(probs []float32, k int) float32 {
	sorted := append([]float32(nil), probs...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] > sorted[j] })
	return sorted[k-1]
}

// applyTopP zeroes the smallest-probability tail beyond the nucleus mass.
func applyTopP(probs []float32, p float64) {
	idx := make([]int, len(probs))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return probs[idx[a]] > probs[idx[b]] })
	var cum float64
	for _, id := range idx {
		cum += float64(probs[id])
		if cum > p {
			probs[id] = 0
		}
	}
}
