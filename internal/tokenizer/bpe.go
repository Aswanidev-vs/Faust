package tokenizer

import (
	"fmt"
	"sort"
	"strings"
	"unicode/utf8"
)

type pairKey struct{ left, right int }

// BPE is a greedy merge encoder over a Vocab. Merge pairs are ranked by their
// position in the supplied list: at each step the lowest-ranked adjacent pair
// is merged everywhere it occurs. Iterations are strictly bounded by a
// quadratic function of the symbol count, so no hostile merge set can spin.
type BPE struct {
	vocab          *Vocab
	ranks          map[pairKey]int
	mergeResult    map[pairKey]int
	byteFallback   bool
	specialByFirst map[byte][]specialToken
	specialIDs     map[int]struct{}
}

type specialToken struct {
	id    int
	piece string
}

// The GPT-2 bytes_to_unicode table: printable ASCII/Latin-1 map to
// themselves, the rest to code points starting at 256. It is a deterministic
// standard mapping, used only as a second candidate spelling for byte pieces
// when byteFallback is enabled.
var (
	bytePiece   [256]string
	byteUnicode [256]rune
)

func init() {
	for i := range bytePiece {
		bytePiece[i] = string([]byte{byte(i)})
	}
	var seen [256]bool
	mark := func(b int) {
		seen[b] = true
		byteUnicode[b] = rune(b)
	}
	for b := 33; b <= 126; b++ {
		mark(b)
	}
	for b := 161; b <= 172; b++ {
		mark(b)
	}
	for b := 174; b <= 255; b++ {
		mark(b)
	}
	n := 0
	for b := 0; b < 256; b++ {
		if !seen[b] {
			seen[b] = true
			byteUnicode[b] = rune(256 + n)
			n++
		}
	}
}

// NewBPE validates the merge list against the vocabulary. When merges is nil,
// the ranks parsed from HF tokenizer.json by FromHFJSON are used; this keeps
// the caller-facing API to a single constructor while still making those
// ranks useful. Every merge pair must also have a concatenated piece in the
// vocabulary, otherwise it cannot produce a token id.
func NewBPE(v *Vocab, merges [][2]string, byteFallback bool) (*BPE, error) {
	if v == nil {
		return nil, fmt.Errorf("%w: nil vocabulary", errInvalid)
	}
	if merges == nil {
		merges = v.merges
	}
	if len(merges) > maxMergePairs {
		return nil, fmt.Errorf("%w: %d merges (cap %d)", errLimit, len(merges), maxMergePairs)
	}
	ranks := make(map[pairKey]int, len(merges))
	results := make(map[pairKey]int, len(merges))
	for i, m := range merges {
		if m[0] == "" || m[1] == "" {
			return nil, fmt.Errorf("%w: merge %d has an empty piece", errInvalid, i)
		}
		a, okA := v.ID(m[0])
		b, okB := v.ID(m[1])
		if !okA || !okB {
			return nil, fmt.Errorf("%w: merge %d references a piece outside the vocabulary", errInvalid, i)
		}
		merged, ok := v.ID(m[0] + m[1])
		if !ok {
			return nil, fmt.Errorf("%w: merge %d result %q is not in the vocabulary", errInvalid, i, m[0]+m[1])
		}
		key := pairKey{a, b}
		if _, dup := ranks[key]; dup {
			return nil, fmt.Errorf("%w: duplicate merge pair (%q, %q)", errInvalid, m[0], m[1])
		}
		ranks[key] = i
		results[key] = merged
	}
	specialByFirst := make(map[byte][]specialToken)
	specialIDs := make(map[int]struct{})
	for id := 0; id < len(v.byID); id++ {
		tok, ok := v.Token(id)
		if !ok || (tok.Type != 3 && tok.Type != 4) {
			continue
		}
		special := specialToken{id: id, piece: tok.Piece}
		specialByFirst[tok.Piece[0]] = append(specialByFirst[tok.Piece[0]], special)
		specialIDs[id] = struct{}{}
	}
	for first := range specialByFirst {
		sort.SliceStable(specialByFirst[first], func(i, j int) bool {
			return len(specialByFirst[first][i].piece) > len(specialByFirst[first][j].piece)
		})
	}
	return &BPE{
		vocab:          v,
		ranks:          ranks,
		mergeResult:    results,
		byteFallback:   byteFallback,
		specialByFirst: specialByFirst,
		specialIDs:     specialIDs,
	}, nil
}

// Encode splits text into vocabulary pieces (UTF-8 runes, or single bytes
// with byteFallback), then applies bounded greedy merges. Missing pieces are
// errors, never silent substitutions.
func (b *BPE) Encode(text string) ([]int, error) {
	if b == nil {
		return nil, fmt.Errorf("%w: nil BPE", errInvalid)
	}
	if len(text) > maxInputBytes {
		return nil, fmt.Errorf("%w: input is %d bytes (cap %d)", errLimit, len(text), maxInputBytes)
	}
	symbols := make([]int, 0, len(text))
	for i := 0; i < len(text); {
		if id, size, ok := b.specialAt(text[i:]); ok {
			symbols = append(symbols, id)
			i += size
			continue
		}
		_, size := utf8.DecodeRuneInString(text[i:])
		if size <= 0 {
			size = 1 // defensive: DecodeRuneInString reports 1 for invalid bytes
		}
		piece := text[i : i+size]
		if id, ok := b.vocab.ID(piece); ok {
			symbols = append(symbols, id)
			i += size
			continue
		}
		if !b.byteFallback {
			return nil, fmt.Errorf("%w: piece %q is not in the vocabulary", errInvalid, piece)
		}
		for j := 0; j < size; j++ {
			by := piece[j]
			id, ok := b.vocab.ID(bytePiece[by])
			if !ok {
				id, ok = b.vocab.ID(string(byteUnicode[by]))
			}
			if !ok {
				return nil, fmt.Errorf("%w: no byte fallback piece for byte %d", errInvalid, by)
			}
			symbols = append(symbols, id)
		}
		i += size
	}
	return b.encodeBounded(symbols, mergeBound(len(symbols)))
}

func (b *BPE) specialAt(text string) (id, size int, ok bool) {
	if b == nil || len(text) == 0 {
		return 0, 0, false
	}
	for _, special := range b.specialByFirst[text[0]] {
		if strings.HasPrefix(text, special.piece) {
			return special.id, len(special.piece), true
		}
	}
	return 0, 0, false
}

// mergeBound is O(n^2) in the number of initial symbols. Each successful
// merge removes at least one symbol, so the real iteration count is at most
// n-1; the looser quadratic ceiling is the documented hard bound.
func mergeBound(n int) uint64 {
	u := uint64(n)
	if u > 1<<32 { // avoid overflow for callers of the internal helper
		return ^uint64(0)
	}
	return u*u + 2*u + 1
}

func (b *BPE) encodeBounded(symbols []int, bound uint64) ([]int, error) {
	for iters := uint64(0); len(symbols) > 1; {
		if iters >= bound {
			return nil, fmt.Errorf("%w: exceeded %d merge iterations", errMergeLimit, bound)
		}
		bestRank, bestAt := maxInt, -1
		for i := 0; i+1 < len(symbols); i++ {
			if _, special := b.specialIDs[symbols[i]]; special {
				continue
			}
			if _, special := b.specialIDs[symbols[i+1]]; special {
				continue
			}
			if rank, ok := b.ranks[pairKey{symbols[i], symbols[i+1]}]; ok && rank < bestRank {
				bestRank, bestAt = rank, i
			}
		}
		if bestAt < 0 {
			break
		}
		merged := make([]int, 0, len(symbols)-1)
		for i := 0; i < len(symbols); {
			if i+1 < len(symbols) {
				key := pairKey{symbols[i], symbols[i+1]}
				rank, ok := b.ranks[key]
				if ok && rank == bestRank {
					merged = append(merged, b.mergeResult[key])
					i += 2
					continue
				}
			}
			merged = append(merged, symbols[i])
			i++
		}
		symbols = merged
		iters++
	}
	return symbols, nil
}

// Decode maps ids back to their pieces and concatenates them. It does not
// apply any inverse byte↔unicode mapping or detokenization; that belongs to a
// later phase once a conformance corpus exists.
func (b *BPE) Decode(ids []int) (string, error) {
	if b == nil {
		return "", fmt.Errorf("%w: nil BPE", errInvalid)
	}
	var out strings.Builder
	for _, id := range ids {
		tok, ok := b.vocab.Token(id)
		if !ok {
			return "", fmt.Errorf("%w: token id %d is not in the vocabulary", errInvalid, id)
		}
		piece := tok.Piece
		piece = strings.ReplaceAll(piece, "Ġ", " ")
		piece = strings.ReplaceAll(piece, "Ċ", "\n")
		out.WriteString(piece)
	}
	return out.String(), nil
}
