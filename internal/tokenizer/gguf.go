package tokenizer

import "fmt"

const (
	ggufTokensKey = "tokenizer.ggml.tokens"
	ggufScoresKey = "tokenizer.ggml.scores"
	ggufTypesKey  = "tokenizer.ggml.token_type"
)

// FromGGUF builds a vocabulary from GGUF tokenizer metadata. The metadata
// getter is supplied by the GGUF reader (ggufx.Model.Meta in a later task),
// keeping this package independent of the container parser.
//
// Token ids follow the order of the tokens array, as specified by GGUF.
// Scores and token types are optional; when present their lengths must match
// the tokens array exactly. BPE ranks are not returned by this API: callers
// pass them to NewBPE separately.
func FromGGUF(meta func(string) (any, bool)) (*Vocab, error) {
	if meta == nil {
		return nil, fmt.Errorf("%w: nil GGUF metadata getter", errInvalid)
	}
	rawTokens, ok := meta(ggufTokensKey)
	if !ok {
		return nil, fmt.Errorf("%w: %s", errMissing, ggufTokensKey)
	}
	pieces, err := stringSlice(rawTokens, ggufTokensKey)
	if err != nil {
		return nil, err
	}
	if len(pieces) == 0 {
		return nil, fmt.Errorf("%w: %s is empty", errInvalid, ggufTokensKey)
	}

	var scores []float32
	if rawScores, found := meta(ggufScoresKey); found {
		scores, err = float32Slice(rawScores, ggufScoresKey)
		if err != nil {
			return nil, err
		}
		if len(scores) != len(pieces) {
			return nil, fmt.Errorf("%w: %s has %d entries, %s has %d", errInvalid,
				ggufScoresKey, len(scores), ggufTokensKey, len(pieces))
		}
	}
	var types []int
	if rawTypes, found := meta(ggufTypesKey); found {
		types, err = intSlice(rawTypes, ggufTypesKey)
		if err != nil {
			return nil, err
		}
		if len(types) != len(pieces) {
			return nil, fmt.Errorf("%w: %s has %d entries, %s has %d", errInvalid,
				ggufTypesKey, len(types), ggufTokensKey, len(pieces))
		}
	}

	tokens := make([]Token, len(pieces))
	for i, piece := range pieces {
		tokens[i] = Token{ID: i, Piece: piece}
		if scores != nil {
			tokens[i].Score = scores[i]
		}
		if types != nil {
			tokens[i].Type = types[i]
		}
	}
	return NewVocab(tokens)
}
