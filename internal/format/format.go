// Package format holds the shared, format-agnostic boundary every importer
// produces: validated weight views with one lifetime, plus magic sniffing that
// refuses pickle containers before any parser touches them (ARCH §6, §15).
package format

import (
	"bytes"
	"encoding/binary"
	"errors"

	"faust/internal/tensor"
)

// ErrPickle is returned when a pickle-backed container reaches an importer.
// PyTorch .pt/.bin files are converted offline (cmd/faust-convert), never
// loaded in-process.
var ErrPickle = errors.New("format: pickle container refused")

// Weight is a borrowed, validated tensor view. Data belongs to the Store that
// produced it and is valid until Store.Close (ARCH §5.1).
type Weight struct {
	Name  string
	DType tensor.DType
	Shape tensor.Shape // owned copy, never aliasing importer internals
	Data  []byte
	Quant *tensor.QuantInfo
}

// Store is a weight container with a single explicit lifetime.
type Store interface {
	Names() []string
	Weight(name string) (Weight, bool)
	Close() error
}

// Kind is the container identified by a leading magic slice.
type Kind uint8

const (
	Unknown Kind = iota
	GGUF
	Safetensors
	Pickle
)

// Sniff identifies a container by its header magic. It returns Pickle for
// pickle protocol 2–5 (0x80 0x02..0x05), GGUF for "GGUF", and Safetensors for
// a plausible 8-byte LE header length followed by '{'. Ambiguous or short
// input is Unknown; callers must reject Unknown rather than guess.
func Sniff(data []byte) Kind {
	if len(data) >= 2 && data[0] == 0x80 && data[1] >= 0x02 && data[1] <= 0x05 {
		return Pickle
	}
	if bytes.HasPrefix(data, []byte("GGUF")) {
		return GGUF
	}
	const maxHeader = 100 << 20 // same cap as the Safetensors reader
	if len(data) >= 9 {
		// Only the prefix is checked: callers sniff a bounded head of the
		// file, and the reader validates 8+n against the real length.
		n := binary.LittleEndian.Uint64(data[:8])
		if n > 0 && n <= maxHeader && data[8] == '{' {
			return Safetensors
		}
	}
	return Unknown
}
