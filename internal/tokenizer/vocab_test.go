package tokenizer

import (
	"errors"
	"testing"
)

func TestNewVocabLookups(t *testing.T) {
	v, err := NewVocab([]Token{
		{ID: 2, Piece: "b", Score: 1.5, Type: 3},
		{ID: 0, Piece: "a"},
	})
	if err != nil {
		t.Fatalf("NewVocab: %v", err)
	}
	if got := v.Size(); got != 2 {
		t.Fatalf("Size = %d, want 2", got)
	}
	tok, ok := v.Token(2)
	if !ok || tok.Piece != "b" || tok.Score != 1.5 || tok.Type != 3 {
		t.Fatalf("Token(2) = %+v, %v", tok, ok)
	}
	if _, ok := v.Token(1); ok { // sparse id gap must be reported as absent
		t.Fatal("Token(1) unexpectedly present")
	}
	if id, ok := v.ID("a"); !ok || id != 0 {
		t.Fatalf("ID(a) = %d, %v", id, ok)
	}
	if _, ok := v.ID("z"); ok {
		t.Fatal("ID(z) unexpectedly present")
	}

	var nilVocab *Vocab
	if nilVocab.Size() != 0 {
		t.Fatal("nil Vocab Size != 0")
	}
	if _, ok := nilVocab.Token(0); ok {
		t.Fatal("nil Vocab returned a token")
	}
	if _, ok := nilVocab.ID("a"); ok {
		t.Fatal("nil Vocab returned an id")
	}
}

func TestNewVocabRejects(t *testing.T) {
	cases := []struct {
		name   string
		tokens []Token
		want   error
	}{
		{"duplicate id", []Token{{ID: 0, Piece: "a"}, {ID: 0, Piece: "b"}}, errInvalid},
		{"duplicate piece", []Token{{ID: 0, Piece: "a"}, {ID: 1, Piece: "a"}}, errInvalid},
		{"negative id", []Token{{ID: -1, Piece: "a"}}, errInvalid},
		{"empty piece", []Token{{ID: 0, Piece: ""}}, errInvalid},
		{"id at cap", []Token{{ID: maxVocab, Piece: "a"}}, errInvalid},
		{"too many tokens", make([]Token, maxVocab+1), errLimit},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := NewVocab(tc.tokens)
			if !errors.Is(err, tc.want) {
				t.Fatalf("NewVocab error = %v, want %v", err, tc.want)
			}
		})
	}
}
