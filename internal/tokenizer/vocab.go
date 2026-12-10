package tokenizer

import (
	"errors"
	"fmt"
)

// Phase 2 caps. They bound allocations for attacker-controlled vocabularies
// and file inputs before any slice or map is grown (R3 §8).
const (
	maxVocab      = 200_000
	maxMergePairs = 350_000
	maxInputBytes = 100 << 20 // 100 MiB, same ceiling as the JSON format readers
)

// Sentinel errors are kept package-private: callers classify failures by
// error text at this phase; the exported surface is the exact contract API.
var (
	errInvalid     = errors.New("tokenizer: invalid input")
	errUnsupported = errors.New("tokenizer: unsupported input")
	errLimit       = errors.New("tokenizer: limit exceeded")
	errMissing     = errors.New("tokenizer: missing key")
	errMergeLimit  = errors.New("tokenizer: merge loop bound exceeded")
)

// Token is one vocabulary entry. ID is the model-visible token id, Piece is
// its surface string, Score is the format-provided score (0 when absent) and
// Type is the format-provided token type (0 when absent).
type Token struct {
	ID    int
	Piece string
	Score float32
	Type  int
}

// Vocab is an immutable id↔piece index. It is built only through NewVocab or
// one of the format readers, so its invariants (unique non-negative ids,
// non-empty unique pieces) hold for every consumer.
type Vocab struct {
	byID    []vocabSlot // indexed by id; holes are allowed and reported as absent
	byPiece map[string]int
	merges  [][2]string // optional BPE ranks captured from HF tokenizer.json
}

type vocabSlot struct {
	token Token
	set   bool
}

// NewVocab validates and indexes tokens. Duplicate ids or pieces, negative or
// out-of-range ids, and empty pieces are errors rather than being silently
// overwritten: a wrong id↔piece mapping would corrupt inference output.
func NewVocab(tokens []Token) (*Vocab, error) {
	if len(tokens) > maxVocab {
		return nil, fmt.Errorf("%w: %d tokens (cap %d)", errLimit, len(tokens), maxVocab)
	}
	byPiece := make(map[string]int, len(tokens))
	seenID := make(map[int]struct{}, len(tokens))
	maxID := -1
	for _, t := range tokens {
		if t.ID < 0 || t.ID >= maxVocab {
			return nil, fmt.Errorf("%w: token id %d out of range [0,%d)", errInvalid, t.ID, maxVocab)
		}
		if t.Piece == "" {
			return nil, fmt.Errorf("%w: empty piece for id %d", errInvalid, t.ID)
		}
		if _, dup := seenID[t.ID]; dup {
			return nil, fmt.Errorf("%w: duplicate token id %d", errInvalid, t.ID)
		}
		if old, dup := byPiece[t.Piece]; dup {
			return nil, fmt.Errorf("%w: piece %q used by ids %d and %d", errInvalid, t.Piece, old, t.ID)
		}
		seenID[t.ID] = struct{}{}
		byPiece[t.Piece] = t.ID
		if t.ID > maxID {
			maxID = t.ID
		}
	}

	byID := make([]vocabSlot, maxID+1) // maxID < maxVocab, so this is bounded
	for _, t := range tokens {
		byID[t.ID] = vocabSlot{token: t, set: true}
	}
	return &Vocab{byID: byID, byPiece: byPiece}, nil
}

// Size reports the number of distinct pieces in the vocabulary. With sparse
// ids it can be smaller than the largest id plus one.
func (v *Vocab) Size() int {
	if v == nil {
		return 0
	}
	return len(v.byPiece)
}

// Token looks up a token by id. Unknown or negative ids return false.
func (v *Vocab) Token(id int) (Token, bool) {
	if v == nil || id < 0 || id >= len(v.byID) {
		return Token{}, false
	}
	s := v.byID[id]
	return s.token, s.set
}

// ID looks up the id of a piece. Unknown pieces return false.
func (v *Vocab) ID(piece string) (int, bool) {
	if v == nil {
		return 0, false
	}
	id, ok := v.byPiece[piece]
	return id, ok
}

// setMerges attaches HF BPE ranks to a freshly built vocab. NewBPE uses them
// when the caller supplies no explicit merge list.
func (v *Vocab) setMerges(merges [][2]string) {
	if v != nil {
		v.merges = merges
	}
}
