package tokenizer

import (
	"encoding/binary"
	"fmt"
	"math"
)

// FromSentencePiece parses a SentencePiece ModelProto with a minimal stdlib
// protobuf wire reader. Only ModelProto.pieces (field 4) is consumed: each
// length-delimited SentencePiece carries piece (field 1, string), score
// (field 2, fixed32 float) and type (field 3, varint enum). Unknown scalar /
// length-delimited fields are skipped; groups and truncated or malformed
// wire data are errors. No model-supplied data is ever executed.
func FromSentencePiece(data []byte) (*Vocab, error) {
	return fromSentencePiece(data, maxInputBytes)
}

func fromSentencePiece(data []byte, maxBytes int) (*Vocab, error) {
	if len(data) == 0 {
		return nil, fmt.Errorf("%w: empty SentencePiece model", errInvalid)
	}
	if len(data) > maxBytes {
		return nil, fmt.Errorf("%w: SentencePiece model is %d bytes (cap %d)", errLimit, len(data), maxBytes)
	}

	// Start small and check the cap before every append: a hostile model must
	// not make us allocate up to the byte cap's worth of Token structs.
	tokens := make([]Token, 0, 16)
	p := 0
	for p < len(data) {
		field, wire, err := wireTag(data, &p)
		if err != nil {
			return nil, err
		}
		if field == 4 {
			if wire != 2 {
				return nil, fmt.Errorf("%w: ModelProto.pieces has wire type %d", errInvalid, wire)
			}
			msg, err := wireBytes(data, &p)
			if err != nil {
				return nil, fmt.Errorf("ModelProto.pieces: %w", err)
			}
			tok, err := parseSPPiece(msg)
			if err != nil {
				return nil, err
			}
			if len(tokens) >= maxVocab {
				return nil, fmt.Errorf("%w: more than %d SentencePiece entries", errLimit, maxVocab)
			}
			tok.ID = len(tokens)
			tokens = append(tokens, tok)
			continue
		}
		if err := wireSkip(data, &p, wire); err != nil {
			return nil, err
		}
	}
	return NewVocab(tokens)
}

func parseSPPiece(msg []byte) (Token, error) {
	var tok Token
	sawPiece := false
	p := 0
	for p < len(msg) {
		field, wire, err := wireTag(msg, &p)
		if err != nil {
			return Token{}, fmt.Errorf("SentencePiece: %w", err)
		}
		switch field {
		case 1: // piece: string
			if wire != 2 {
				return Token{}, fmt.Errorf("%w: SentencePiece.piece has wire type %d", errInvalid, wire)
			}
			b, err := wireBytes(msg, &p)
			if err != nil {
				return Token{}, fmt.Errorf("SentencePiece.piece: %w", err)
			}
			tok.Piece = string(b)
			sawPiece = true
		case 2: // score: float (32-bit, wire type 5)
			if wire != 5 {
				return Token{}, fmt.Errorf("%w: SentencePiece.score has wire type %d", errInvalid, wire)
			}
			if len(msg)-p < 4 {
				return Token{}, fmt.Errorf("%w: truncated SentencePiece.score", errInvalid)
			}
			tok.Score = math.Float32frombits(binary.LittleEndian.Uint32(msg[p : p+4]))
			p += 4
		case 3: // type: enum varint
			if wire != 0 {
				return Token{}, fmt.Errorf("%w: SentencePiece.type has wire type %d", errInvalid, wire)
			}
			v, err := wireVarint(msg, &p)
			if err != nil {
				return Token{}, fmt.Errorf("SentencePiece.type: %w", err)
			}
			if v > uint64(maxInt) {
				return Token{}, fmt.Errorf("%w: SentencePiece.type=%d out of range", errInvalid, v)
			}
			tok.Type = int(v)
		default:
			if err := wireSkip(msg, &p, wire); err != nil {
				return Token{}, fmt.Errorf("SentencePiece: %w", err)
			}
		}
	}
	if !sawPiece || tok.Piece == "" {
		return Token{}, fmt.Errorf("%w: SentencePiece without a non-empty piece", errInvalid)
	}
	return tok, nil
}

func wireTag(data []byte, p *int) (int, byte, error) {
	v, n := binary.Uvarint(data[*p:])
	if n <= 0 {
		return 0, 0, fmt.Errorf("%w: truncated or overflowing protobuf tag at %d", errInvalid, *p)
	}
	*p += n
	field := v >> 3
	if field == 0 || field > uint64(maxInt) {
		return 0, 0, fmt.Errorf("%w: invalid protobuf field number %d", errInvalid, field)
	}
	return int(field), byte(v & 7), nil
}

func wireVarint(data []byte, p *int) (uint64, error) {
	v, n := binary.Uvarint(data[*p:])
	if n <= 0 {
		return 0, fmt.Errorf("%w: truncated or overflowing protobuf varint at %d", errInvalid, *p)
	}
	*p += n
	return v, nil
}

func wireBytes(data []byte, p *int) ([]byte, error) {
	n, err := wireVarint(data, p)
	if err != nil {
		return nil, err
	}
	if n > uint64(len(data)-*p) {
		return nil, fmt.Errorf("%w: length-delimited field runs past the buffer", errInvalid)
	}
	start := *p
	*p += int(n)
	return data[start:*p], nil
}

func wireSkip(data []byte, p *int, wire byte) error {
	switch wire {
	case 0: // varint
		_, err := wireVarint(data, p)
		return err
	case 1: // 64-bit
		if len(data)-*p < 8 {
			return fmt.Errorf("%w: truncated 64-bit protobuf field", errInvalid)
		}
		*p += 8
		return nil
	case 2: // length-delimited
		_, err := wireBytes(data, p)
		return err
	case 5: // 32-bit
		if len(data)-*p < 4 {
			return fmt.Errorf("%w: truncated 32-bit protobuf field", errInvalid)
		}
		*p += 4
		return nil
	default: // groups (3/4) and reserved wire types are not part of ModelProto
		return fmt.Errorf("%w: unsupported protobuf wire type %d", errInvalid, wire)
	}
}
