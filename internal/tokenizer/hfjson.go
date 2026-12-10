package tokenizer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// fromHFJSON is the bounded implementation; FromHFJSON fixes the production
// byte cap. Keeping the cap as a parameter makes the limit testable without
// allocating 100 MiB in a unit test.
func FromHFJSON(data []byte) (*Vocab, error) {
	return fromHFJSON(data, maxInputBytes)
}

type hfFile struct {
	Model       hfModel         `json:"model"`
	AddedTokens json.RawMessage `json:"added_tokens"`
}

type hfModel struct {
	Type   string          `json:"type"`
	Vocab  json.RawMessage `json:"vocab"`
	Merges json.RawMessage `json:"merges"`
}

type hfAddedToken struct {
	ID      int    `json:"id"`
	Content string `json:"content"`
	Special bool   `json:"special"`
}

// fromHFJSON reads the inference-relevant subset of tokenizer.json: the model
// type, vocabulary, BPE merges and added tokens. Pipeline stages (normalizer,
// pre-tokenizer, post-processor) are deliberately ignored — this is not a
// conformance implementation of HF fast tokenizers (R3 §5.4, §7.3a).
func fromHFJSON(data []byte, maxBytes int) (*Vocab, error) {
	if len(data) == 0 {
		return nil, fmt.Errorf("%w: empty tokenizer.json", errInvalid)
	}
	if len(data) > maxBytes {
		return nil, fmt.Errorf("%w: tokenizer.json is %d bytes (cap %d)", errLimit, len(data), maxBytes)
	}
	var file hfFile
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("%w: tokenizer.json: %v", errInvalid, err)
	}
	switch file.Model.Type {
	case "BPE", "WordPiece":
		// Supported subset; everything else must fail loudly (no guessing).
	default:
		return nil, fmt.Errorf("%w: model.type %q (only BPE and WordPiece are supported)",
			errUnsupported, file.Model.Type)
	}

	vocabMap, err := decodeHFVocab(file.Model.Vocab)
	if err != nil {
		return nil, err
	}
	merges, err := decodeHFMerges(file.Model.Merges)
	if err != nil {
		return nil, err
	}
	added, err := decodeHFAddedTokens(file.AddedTokens)
	if err != nil {
		return nil, err
	}

	byID := make(map[int]string, len(vocabMap))
	tokens := make([]Token, 0, len(vocabMap)+len(added))
	for piece, id := range vocabMap {
		byID[id] = piece
		tokens = append(tokens, Token{ID: id, Piece: piece})
	}
	for _, at := range added {
		if at.Content == "" {
			return nil, fmt.Errorf("%w: added token with empty content", errInvalid)
		}
		if at.ID < 0 || at.ID >= maxVocab {
			return nil, fmt.Errorf("%w: added token id %d out of range", errInvalid, at.ID)
		}
		if old, dup := byID[at.ID]; dup {
			if old != at.Content {
				return nil, fmt.Errorf("%w: added token id %d conflicts with %q", errInvalid, at.ID, old)
			}
			continue // HF files legitimately repeat base tokens in added_tokens
		}
		byID[at.ID] = at.Content
		tokenType := 0
		if at.Special {
			tokenType = 3
		}
		tokens = append(tokens, Token{ID: at.ID, Piece: at.Content, Type: tokenType})
	}

	v, err := NewVocab(tokens)
	if err != nil {
		return nil, err
	}
	v.setMerges(merges)
	return v, nil
}

func jsonDelim(dec *json.Decoder, want json.Delim) error {
	tok, err := dec.Token()
	if err != nil {
		return fmt.Errorf("%w: malformed JSON: %v", errInvalid, err)
	}
	got, ok := tok.(json.Delim)
	if !ok || got != want {
		return fmt.Errorf("%w: expected JSON %q", errInvalid, string(want))
	}
	return nil
}

// decodeHFVocab streams the vocab object so that duplicate keys are caught and
// the entry count is capped before the destination map grows.
func decodeHFVocab(raw json.RawMessage) (map[string]int, error) {
	if len(raw) == 0 {
		return nil, fmt.Errorf("%w: missing model.vocab", errMissing)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err := jsonDelim(dec, '{'); err != nil {
		return nil, fmt.Errorf("model.vocab: %w", err)
	}
	m := make(map[string]int)
	for dec.More() {
		if len(m) >= maxVocab {
			return nil, fmt.Errorf("%w: model.vocab exceeds %d entries", errLimit, maxVocab)
		}
		tok, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("%w: model.vocab key: %v", errInvalid, err)
		}
		key, ok := tok.(string)
		if !ok {
			return nil, fmt.Errorf("%w: model.vocab key is not a string", errInvalid)
		}
		var id int
		if err := dec.Decode(&id); err != nil {
			return nil, fmt.Errorf("%w: model.vocab[%q]: %v", errInvalid, key, err)
		}
		if _, dup := m[key]; dup {
			return nil, fmt.Errorf("%w: duplicate vocab piece %q", errInvalid, key)
		}
		m[key] = id
	}
	if err := jsonDelim(dec, '}'); err != nil {
		return nil, fmt.Errorf("model.vocab: %w", err)
	}
	return m, nil
}

// decodeHFMerges accepts both ["a", "b"] pairs and the older "a b" string
// spelling. Both are stored as ordered ranks: earlier pairs win.
func decodeHFMerges(raw json.RawMessage) ([][2]string, error) {
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil, nil
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err := jsonDelim(dec, '['); err != nil {
		return nil, fmt.Errorf("model.merges: %w", err)
	}
	out := make([][2]string, 0)
	for dec.More() {
		if len(out) >= maxMergePairs {
			return nil, fmt.Errorf("%w: model.merges exceeds %d pairs", errLimit, maxMergePairs)
		}
		var elem json.RawMessage
		if err := dec.Decode(&elem); err != nil {
			return nil, fmt.Errorf("%w: model.merges entry: %v", errInvalid, err)
		}
		pair, err := parseHFMerge(elem)
		if err != nil {
			return nil, err
		}
		out = append(out, pair)
	}
	if err := jsonDelim(dec, ']'); err != nil {
		return nil, fmt.Errorf("model.merges: %w", err)
	}
	return out, nil
}

func parseHFMerge(elem json.RawMessage) ([2]string, error) {
	s := bytes.TrimSpace(elem)
	if len(s) == 0 {
		return [2]string{}, fmt.Errorf("%w: empty model.merges entry", errInvalid)
	}
	if s[0] == '[' {
		var pair []string
		if err := json.Unmarshal(s, &pair); err != nil {
			return [2]string{}, fmt.Errorf("%w: model.merges pair: %v", errInvalid, err)
		}
		if len(pair) != 2 || pair[0] == "" || pair[1] == "" {
			return [2]string{}, fmt.Errorf("%w: model.merges pair must have two non-empty strings", errInvalid)
		}
		return [2]string{pair[0], pair[1]}, nil
	}
	var text string
	if err := json.Unmarshal(s, &text); err != nil {
		return [2]string{}, fmt.Errorf("%w: model.merges entry is neither pair nor string", errInvalid)
	}
	a, b, ok := strings.Cut(text, " ")
	if !ok || a == "" || b == "" {
		return [2]string{}, fmt.Errorf("%w: model.merges string %q is not \"a b\"", errInvalid, text)
	}
	return [2]string{a, b}, nil
}

func decodeHFAddedTokens(raw json.RawMessage) ([]hfAddedToken, error) {
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil, nil
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err := jsonDelim(dec, '['); err != nil {
		return nil, fmt.Errorf("added_tokens: %w", err)
	}
	out := make([]hfAddedToken, 0)
	for dec.More() {
		if len(out) >= maxVocab {
			return nil, fmt.Errorf("%w: added_tokens exceeds %d entries", errLimit, maxVocab)
		}
		var at hfAddedToken
		if err := dec.Decode(&at); err != nil {
			return nil, fmt.Errorf("%w: added_tokens entry: %v", errInvalid, err)
		}
		out = append(out, at)
	}
	if err := jsonDelim(dec, ']'); err != nil {
		return nil, fmt.Errorf("added_tokens: %w", err)
	}
	return out, nil
}
