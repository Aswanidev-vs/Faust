package tokenizer

import (
	"errors"
	"math"
	"testing"
)

func ggufMeta(m map[string]any) func(string) (any, bool) {
	return func(key string) (any, bool) {
		v, ok := m[key]
		return v, ok
	}
}

func TestFromGGUFTypedArrays(t *testing.T) {
	v, err := FromGGUF(ggufMeta(map[string]any{
		ggufTokensKey: []string{"<s>", "a", "b"},
		ggufScoresKey: []float32{0, 1.25, -2},
		ggufTypesKey:  []int32{3, 1, 1},
	}))
	if err != nil {
		t.Fatalf("FromGGUF: %v", err)
	}
	if v.Size() != 3 {
		t.Fatalf("Size = %d, want 3", v.Size())
	}
	tok, ok := v.Token(1)
	if !ok || tok.Piece != "a" || tok.Score != 1.25 || tok.Type != 1 {
		t.Fatalf("Token(1) = %+v, %v", tok, ok)
	}
	if id, ok := v.ID("b"); !ok || id != 2 {
		t.Fatalf("ID(b) = %d, %v", id, ok)
	}
}

func TestFromGGUFAnyArraysAndOptionalFields(t *testing.T) {
	v, err := FromGGUF(ggufMeta(map[string]any{
		ggufTokensKey: []any{"x", "y"},
		ggufScoresKey: []any{float64(1.5), int32(2)},
		ggufTypesKey:  []any{int64(1), uint32(5)},
	}))
	if err != nil {
		t.Fatalf("FromGGUF: %v", err)
	}
	tok, _ := v.Token(0)
	if tok.Score != 1.5 || tok.Type != 1 {
		t.Fatalf("Token(0) = %+v", tok)
	}
	tok, _ = v.Token(1)
	if tok.Score != 2 || tok.Type != 5 {
		t.Fatalf("Token(1) = %+v", tok)
	}

	v, err = FromGGUF(ggufMeta(map[string]any{ggufTokensKey: []string{"only"}}))
	if err != nil {
		t.Fatalf("FromGGUF without optional arrays: %v", err)
	}
	tok, _ = v.Token(0)
	if tok.Score != 0 || tok.Type != 0 {
		t.Fatalf("defaults = %+v", tok)
	}
}

func TestFromGGUFRejectsBadMetadata(t *testing.T) {
	cases := []struct {
		name string
		meta map[string]any
		want error
	}{
		{"missing tokens", map[string]any{}, errMissing},
		{"empty tokens", map[string]any{ggufTokensKey: []string{}}, errInvalid},
		{"non-slice tokens", map[string]any{ggufTokensKey: "a"}, errInvalid},
		{"wrong element type", map[string]any{ggufTokensKey: []any{"a", 7}}, errInvalid},
		{"duplicate pieces", map[string]any{ggufTokensKey: []string{"a", "a"}}, errInvalid},
		{"scores length", map[string]any{
			ggufTokensKey: []string{"a", "b"},
			ggufScoresKey: []float32{1},
		}, errInvalid},
		{"types length", map[string]any{
			ggufTokensKey: []string{"a", "b"},
			ggufTypesKey:  []int32{1},
		}, errInvalid},
		{"non-numeric score", map[string]any{
			ggufTokensKey: []string{"a"},
			ggufScoresKey: []any{"x"},
		}, errInvalid},
		{"NaN score", map[string]any{
			ggufTokensKey: []string{"a"},
			ggufScoresKey: []float64{math.NaN()},
		}, errInvalid},
		{"negative type", map[string]any{
			ggufTokensKey: []string{"a"},
			ggufTypesKey:  []int32{-1},
		}, errInvalid},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := FromGGUF(ggufMeta(tc.meta))
			if !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}

	if _, err := FromGGUF(nil); !errors.Is(err, errInvalid) {
		t.Fatalf("nil getter error = %v", err)
	}

	tooMany := make([]string, maxVocab+1)
	if _, err := FromGGUF(ggufMeta(map[string]any{ggufTokensKey: tooMany})); !errors.Is(err, errLimit) {
		t.Fatalf("oversized tokens error = %v", err)
	}
}
