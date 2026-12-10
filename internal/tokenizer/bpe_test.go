package tokenizer

import (
	"errors"
	"testing"
)

func bpeTestVocab() *Vocab {
	v, err := NewVocab([]Token{
		{ID: 0, Piece: "a"},
		{ID: 1, Piece: "b"},
		{ID: 2, Piece: "ab"},
		{ID: 3, Piece: "c"},
		{ID: 4, Piece: "abc"},
	})
	if err != nil {
		panic(err) // hand-built fixture; a failure here is a test bug
	}
	return v
}

func TestBPERoundtrip(t *testing.T) {
	b, err := NewBPE(bpeTestVocab(), [][2]string{{"a", "b"}, {"ab", "c"}}, false)
	if err != nil {
		t.Fatalf("NewBPE: %v", err)
	}
	cases := map[string]int{
		"ab":  2,
		"abc": 4,
		"a":   0,
	}
	for text, wantID := range cases {
		ids, err := b.Encode(text)
		if err != nil {
			t.Fatalf("Encode(%q): %v", text, err)
		}
		if len(ids) != 1 || ids[0] != wantID {
			t.Fatalf("Encode(%q) = %v, want [%d]", text, ids, wantID)
		}
		got, err := b.Decode(ids)
		if err != nil || got != text {
			t.Fatalf("Decode(%v) = %q, %v; want %q", ids, got, err, text)
		}
	}

	ids, err := b.Encode("abcab")
	if err != nil {
		t.Fatalf("Encode(abcab): %v", err)
	}
	got, err := b.Decode(ids)
	if err != nil || got != "abcab" {
		t.Fatalf("multi-token roundtrip = %q, %v", got, err)
	}

	if _, err := b.Encode("z"); !errors.Is(err, errInvalid) {
		t.Fatalf("missing piece error = %v", err)
	}
	if _, err := b.Decode([]int{99}); !errors.Is(err, errInvalid) {
		t.Fatalf("unknown id error = %v", err)
	}
}

func TestBPEUsesHFMergesWhenNil(t *testing.T) {
	v, err := FromHFJSON([]byte(hfBPEFixture))
	if err != nil {
		t.Fatalf("FromHFJSON: %v", err)
	}
	b, err := NewBPE(v, nil, false)
	if err != nil {
		t.Fatalf("NewBPE: %v", err)
	}
	ids, err := b.Encode("ab")
	if err != nil || len(ids) != 1 || ids[0] != 2 {
		t.Fatalf("Encode(ab) = %v, %v", ids, err)
	}
	got, err := b.Decode(ids)
	if err != nil || got != "ab" {
		t.Fatalf("Decode = %q, %v", got, err)
	}
}

func TestBPEByteFallback(t *testing.T) {
	v, err := NewVocab([]Token{
		{ID: 0, Piece: "x"},
		{ID: 1, Piece: "y"},
		{ID: 2, Piece: "xy"},
		{ID: 3, Piece: string([]byte{0xff})},
	})
	if err != nil {
		t.Fatalf("NewVocab: %v", err)
	}
	b, err := NewBPE(v, [][2]string{{"x", "y"}}, true)
	if err != nil {
		t.Fatalf("NewBPE: %v", err)
	}
	ids, err := b.Encode("xy")
	if err != nil || len(ids) != 1 || ids[0] != 2 {
		t.Fatalf("Encode(xy) = %v, %v", ids, err)
	}
	raw := string([]byte{0xff})
	ids, err = b.Encode(raw)
	if err != nil || len(ids) != 1 || ids[0] != 3 {
		t.Fatalf("Encode(raw byte) = %v, %v", ids, err)
	}
	got, err := b.Decode(ids)
	if err != nil || got != raw {
		t.Fatalf("Decode = %q, %v", got, err)
	}

	// GPT-2 spelling: space is represented by the unicode piece "Ġ".
	v2, err := NewVocab([]Token{{ID: 0, Piece: "Ġ"}, {ID: 1, Piece: "Ġa"}, {ID: 2, Piece: "a"}})
	if err != nil {
		t.Fatalf("NewVocab: %v", err)
	}
	b2, err := NewBPE(v2, [][2]string{{"Ġ", "a"}}, true)
	if err != nil {
		t.Fatalf("NewBPE: %v", err)
	}
	ids, err = b2.Encode(" a")
	if err != nil || len(ids) != 1 || ids[0] != 1 {
		t.Fatalf("Encode(\" a\") = %v, %v", ids, err)
	}

	noFallback, err := NewBPE(v, nil, false)
	if err != nil {
		t.Fatalf("NewBPE: %v", err)
	}
	if _, err := noFallback.Encode("z"); !errors.Is(err, errInvalid) {
		t.Fatalf("no-fallback error = %v", err)
	}
}

func TestBPESpecialTokensAreAtomic(t *testing.T) {
	v, err := NewVocab([]Token{
		{ID: 0, Piece: "a"},
		{ID: 1, Piece: "b"},
		{ID: 2, Piece: "<|im_start|>", Type: 3},
		{ID: 3, Piece: "<think>", Type: 4},
	})
	if err != nil {
		t.Fatalf("NewVocab: %v", err)
	}
	b, err := NewBPE(v, nil, true)
	if err != nil {
		t.Fatalf("NewBPE: %v", err)
	}
	ids, err := b.Encode("a<|im_start|><think>b")
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	want := []int{0, 2, 3, 1}
	if len(ids) != len(want) {
		t.Fatalf("Encode IDs = %v, want %v", ids, want)
	}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("Encode IDs = %v, want %v", ids, want)
		}
	}
}

func TestBPEBoundAndConstructorErrors(t *testing.T) {
	v := bpeTestVocab()
	b, err := NewBPE(v, [][2]string{{"a", "b"}}, false)
	if err != nil {
		t.Fatalf("NewBPE: %v", err)
	}
	if _, err := b.encodeBounded([]int{0, 1}, 0); !errors.Is(err, errMergeLimit) {
		t.Fatalf("bounded encode error = %v", err)
	}
	ids, err := b.encodeBounded([]int{3, 0}, 4) // "c","a": no applicable merge
	if err != nil || len(ids) != 2 {
		t.Fatalf("no-merge encode = %v, %v", ids, err)
	}

	cases := []struct {
		name   string
		vocab  *Vocab
		merges [][2]string
	}{
		{"nil vocab", nil, nil},
		{"empty pair", v, [][2]string{{"", "b"}}},
		{"unknown piece", v, [][2]string{{"a", "z"}}},
		{"missing result", v, [][2]string{{"a", "c"}}},
		{"duplicate pair", v, [][2]string{{"a", "b"}, {"a", "b"}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewBPE(tc.vocab, tc.merges, false); !errors.Is(err, errInvalid) {
				t.Fatalf("error = %v, want %v", err, errInvalid)
			}
		})
	}

	var nilBPE *BPE
	if _, err := nilBPE.Encode("a"); !errors.Is(err, errInvalid) {
		t.Fatalf("nil Encode error = %v", err)
	}
	if _, err := nilBPE.Decode(nil); !errors.Is(err, errInvalid) {
		t.Fatalf("nil Decode error = %v", err)
	}
}
