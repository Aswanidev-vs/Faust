package tokenizer

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"
)

// Minimal in-test protobuf encoders: enough to build ModelProto bytes without
// depending on generated SentencePiece bindings.
func spUvarint(v uint64) []byte {
	var buf [binary.MaxVarintLen64]byte
	n := binary.PutUvarint(buf[:], v)
	return append([]byte(nil), buf[:n]...)
}

func spTag(field int, wire byte) []byte {
	return spUvarint(uint64(field)<<3 | uint64(wire))
}

func spVarintField(field int, val uint64) []byte {
	return append(spTag(field, 0), spUvarint(val)...)
}

func spBytesField(field int, payload []byte) []byte {
	out := spTag(field, 2)
	out = append(out, spUvarint(uint64(len(payload)))...)
	return append(out, payload...)
}

func spFixed32Field(field int, f float32) []byte {
	out := spTag(field, 5)
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], math.Float32bits(f))
	return append(out, b[:]...)
}

func spPieceEntry(piece string, score float32, typ int) []byte {
	msg := spBytesField(1, []byte(piece))
	msg = append(msg, spFixed32Field(2, score)...)
	msg = append(msg, spVarintField(3, uint64(typ))...)
	return spBytesField(4, msg)
}

func TestFromSentencePiece(t *testing.T) {
	model := spVarintField(1, 3) // vocab_size, skipped
	model = append(model, spPieceEntry("a", 1.5, 1)...)
	model = append(model, spBytesField(9, []byte("ignored"))...)
	model = append(model, spPieceEntry("b", -2, 1)...)
	model = append(model, spFixed32Field(10, 3.25)...)
	model = append(model, spPieceEntry("ab", 0, 2)...)

	v, err := FromSentencePiece(model)
	if err != nil {
		t.Fatalf("FromSentencePiece: %v", err)
	}
	if v.Size() != 3 {
		t.Fatalf("Size = %d, want 3", v.Size())
	}
	want := []Token{{ID: 0, Piece: "a", Score: 1.5, Type: 1}, {ID: 1, Piece: "b", Score: -2, Type: 1}, {ID: 2, Piece: "ab", Type: 2}}
	for i, wt := range want {
		got, ok := v.Token(i)
		if !ok || got != wt {
			t.Fatalf("Token(%d) = %+v, %v; want %+v", i, got, ok, wt)
		}
	}
}

func TestFromSentencePieceRejectsMalformed(t *testing.T) {
	cases := []struct {
		name string
		data []byte
		want error
	}{
		{"empty", nil, errInvalid},
		{"truncated tag", []byte{0x08, 0x80}, errInvalid},
		{"invalid field zero", []byte{0x00}, errInvalid},
		{"unsupported wire type", spTag(5, 3), errInvalid},
		{"pieces wrong wire type", spVarintField(4, 1), errInvalid},
		{"truncated pieces length", append(spTag(4, 2), spUvarint(100)...), errInvalid},
		{"missing piece field", spBytesField(4, spVarintField(3, 1)), errInvalid},
		{"empty piece", spBytesField(4, spBytesField(1, nil)), errInvalid},
		{"score wrong wire type", spBytesField(4, append(spBytesField(1, []byte("a")), spVarintField(2, 1)...)), errInvalid},
		{"truncated score", spBytesField(4, append(spBytesField(1, []byte("a")), spTag(2, 5)...)), errInvalid},
		{"type wrong wire type", spBytesField(4, append(spBytesField(1, []byte("a")), spBytesField(3, []byte{1})...)), errInvalid},
		{"duplicate pieces", append(spPieceEntry("a", 0, 1), spPieceEntry("a", 0, 1)...), errInvalid},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := FromSentencePiece(tc.data); !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}

	model := spPieceEntry("a", 0, 1)
	if _, err := fromSentencePiece(model, len(model)-1); !errors.Is(err, errLimit) {
		t.Fatalf("byte cap error = %v", err)
	}
}

func TestFromSentencePiecePieceCap(t *testing.T) {
	// Unique pieces so the piece-count cap (not duplicate detection) fires.
	model := make([]byte, 0, 14*(maxVocab+1))
	for i := 0; i <= maxVocab; i++ {
		model = append(model, spPieceEntry(string(rune(0x4e00+i)), 0, 1)...)
	}
	if _, err := FromSentencePiece(model); !errors.Is(err, errLimit) {
		t.Fatalf("piece cap error = %v", err)
	}
}
