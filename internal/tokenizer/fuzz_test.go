package tokenizer

import "testing"

// Every parser in this package has a fuzz target. The only invariant asserted
// is "no panic and no success with a nil result": malformed inputs are
// expected to return ordinary errors.
func FuzzFromSentencePiece(f *testing.F) {
	f.Add([]byte(nil))
	f.Add([]byte{0x08, 0x80})
	f.Add(spPieceEntry("a", 1.5, 1))
	f.Add(append(spVarintField(1, 3), spPieceEntry("ab", 0, 2)...))
	f.Fuzz(func(t *testing.T, data []byte) {
		v, err := FromSentencePiece(data)
		if err != nil && v != nil {
			t.Fatal("error returned together with a vocabulary")
		}
		if err == nil && v == nil {
			t.Fatal("success returned a nil vocabulary")
		}
	})
}

func FuzzFromHFJSON(f *testing.F) {
	f.Add([]byte(nil))
	f.Add([]byte("{"))
	f.Add([]byte(hfBPEFixture))
	f.Add([]byte(`{"model":{"type":"Unigram","vocab":{"a":0}}}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		v, err := FromHFJSON(data)
		if err != nil && v != nil {
			t.Fatal("error returned together with a vocabulary")
		}
		if err == nil && v == nil {
			t.Fatal("success returned a nil vocabulary")
		}
	})
}
