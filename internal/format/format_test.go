package format

import (
	"encoding/binary"
	"testing"
)

func TestSniff(t *testing.T) {
	st := make([]byte, 8)
	binary.LittleEndian.PutUint64(st, 2)
	st = append(st, '{', '}')

	tests := []struct {
		name string
		data []byte
		want Kind
	}{
		{"pickle v2", []byte{0x80, 0x02, 0x00}, Pickle},
		{"pickle v4", []byte{0x80, 0x04, 0x00}, Pickle},
		{"pickle v5", []byte{0x80, 0x05, 0x00}, Pickle},
		{"not pickle", []byte{0x80, 0x01}, Unknown},
		{"gguf", []byte("GGUF\x03\x00\x00\x00"), GGUF},
		{"safetensors", st, Safetensors},
		{"short", []byte{0x80}, Unknown},
		{"random", []byte("hello world"), Unknown},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := Sniff(tt.data); got != tt.want {
				t.Fatalf("Sniff() = %v, want %v", got, tt.want)
			}
		})
	}
}
