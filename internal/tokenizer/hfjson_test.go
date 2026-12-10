package tokenizer

import (
	"errors"
	"fmt"
	"testing"
)

const hfBPEFixture = `{
  "model": {
    "type": "BPE",
    "vocab": {"a": 0, "b": 1, "ab": 2},
    "merges": [["a", "b"]]
  },
  "added_tokens": [{"id": 3, "content": "<|end|>", "special": true}]
}`

func TestFromHFJSONBPE(t *testing.T) {
	v, err := FromHFJSON([]byte(hfBPEFixture))
	if err != nil {
		t.Fatalf("FromHFJSON: %v", err)
	}
	if v.Size() != 4 {
		t.Fatalf("Size = %d, want 4", v.Size())
	}
	if id, ok := v.ID("<|end|>"); !ok || id != 3 {
		t.Fatalf("added token id = %d, %v", id, ok)
	}
	if len(v.merges) != 1 || v.merges[0] != [2]string{"a", "b"} {
		t.Fatalf("merges = %v", v.merges)
	}
	b, err := NewBPE(v, nil, true)
	if err != nil {
		t.Fatalf("NewBPE: %v", err)
	}
	ids, err := b.Encode("a<|end|>b")
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	want := []int{0, 3, 1}
	if len(ids) != len(want) {
		t.Fatalf("Encode IDs = %v, want %v", ids, want)
	}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("Encode IDs = %v, want %v", ids, want)
		}
	}
}

func TestFromHFJSONMergesAsStringAndWordPiece(t *testing.T) {
	fixture := `{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]}}`
	v, err := FromHFJSON([]byte(fixture))
	if err != nil {
		t.Fatalf("string merges: %v", err)
	}
	if len(v.merges) != 1 || v.merges[0] != [2]string{"a", "b"} {
		t.Fatalf("merges = %v", v.merges)
	}

	fixture = `{"model":{"type":"WordPiece","vocab":{"hello":0,"##world":1}},"added_tokens":[]}`
	v, err = FromHFJSON([]byte(fixture))
	if err != nil {
		t.Fatalf("WordPiece: %v", err)
	}
	if v.Size() != 2 {
		t.Fatalf("Size = %d, want 2", v.Size())
	}
	if id, ok := v.ID("##world"); !ok || id != 1 {
		t.Fatalf("ID(##world) = %d, %v", id, ok)
	}
}

func TestFromHFJSONRejectsUnsupportedModel(t *testing.T) {
	for _, typ := range []string{"Unigram", "WordLevel", "", "Bpe"} {
		t.Run(typ, func(t *testing.T) {
			data := []byte(fmt.Sprintf(`{"model":{"type":%q,"vocab":{"a":0}}}`, typ))
			if _, err := FromHFJSON(data); !errors.Is(err, errUnsupported) {
				t.Fatalf("error = %v, want %v", err, errUnsupported)
			}
		})
	}
}

func TestFromHFJSONRejectsMalformed(t *testing.T) {
	cases := []struct {
		name string
		data string
		want error
	}{
		{"empty", "", errInvalid},
		{"bad JSON", "{", errInvalid},
		{"missing vocab", `{"model":{"type":"BPE"}}`, errMissing},
		{"vocab not object", `{"model":{"type":"BPE","vocab":[]}}`, errInvalid},
		{"duplicate vocab key", `{"model":{"type":"BPE","vocab":{"a":0,"a":1}}}`, errInvalid},
		{"negative id", `{"model":{"type":"BPE","vocab":{"a":-1}}}`, errInvalid},
		{"bad merge pair", `{"model":{"type":"BPE","vocab":{"a":0},"merges":[["a"]]}}`, errInvalid},
		{"bad merge string", `{"model":{"type":"BPE","vocab":{"a":0},"merges":["a"]}}`, errInvalid},
		{"merge not array", `{"model":{"type":"BPE","vocab":{"a":0},"merges":{}}}`, errInvalid},
		{"added token empty", `{"model":{"type":"BPE","vocab":{"a":0}},"added_tokens":[{"id":1,"content":""}]}`, errInvalid},
		{"added token id conflict", `{"model":{"type":"BPE","vocab":{"a":0}},"added_tokens":[{"id":0,"content":"b"}]}`, errInvalid},
		{"added tokens not array", `{"model":{"type":"BPE","vocab":{"a":0}},"added_tokens":{}}`, errInvalid},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := FromHFJSON([]byte(tc.data))
			if !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}

	data := []byte(hfBPEFixture)
	if _, err := fromHFJSON(data, len(data)-1); !errors.Is(err, errLimit) {
		t.Fatalf("byte cap error = %v", err)
	}
}

func TestFromHFJSONAddedTokenIdenticalToBase(t *testing.T) {
	// HF files commonly repeat a base token in added_tokens; that is not a conflict.
	data := []byte(`{"model":{"type":"BPE","vocab":{"a":0}},"added_tokens":[{"id":0,"content":"a"}]}`)
	v, err := FromHFJSON(data)
	if err != nil {
		t.Fatalf("FromHFJSON: %v", err)
	}
	if v.Size() != 1 {
		t.Fatalf("Size = %d, want 1", v.Size())
	}
}
