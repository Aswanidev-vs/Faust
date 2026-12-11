package session

import (
	"encoding/binary"
	"testing"

	"faust/internal/format"
	"faust/internal/quant"
	"faust/internal/tensor"
)

func TestWeightToF32ParallelMatchesSequential(t *testing.T) {
	// Q4_0: many patterned blocks so the parallel path triggers.
	const q4Blocks = 8192
	q4src := make([]byte, q4Blocks*quant.Q4_0BlockBytes)
	for b := 0; b < q4Blocks; b++ {
		off := b * quant.Q4_0BlockBytes
		binary.LittleEndian.PutUint16(q4src[off:], 0x3800) // d = 0.5
		for i := 2; i < quant.Q4_0BlockBytes; i++ {
			q4src[off+i] = byte(b*7 + i*13)
		}
	}
	q4w := format.Weight{
		Name: "q4", DType: tensor.Q4_0,
		Shape: tensor.Shape{q4Blocks * quant.Q4_0BlockValues},
		Data:  q4src,
	}
	got, err := weightToF32(q4w)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float32, q4Blocks*quant.Q4_0BlockValues)
	if err := quant.DequantQ4_0(want, q4src); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("Q4_0 [%d] = %g, want %g", i, got[i], want[i])
		}
	}

	// Q6_K: patterned blocks.
	const q6Blocks = 2048
	q6src := make([]byte, q6Blocks*210)
	for b := 0; b < q6Blocks; b++ {
		off := b * 210
		for i := 0; i < 208; i++ {
			q6src[off+i] = byte(b*11 + i*5)
		}
		binary.LittleEndian.PutUint16(q6src[off+208:], 0x3800)
	}
	q6w := format.Weight{
		Name: "q6", DType: tensor.Q6_K,
		Shape: tensor.Shape{q6Blocks * 256},
		Data:  q6src,
	}
	got, err = weightToF32(q6w)
	if err != nil {
		t.Fatal(err)
	}
	want = make([]float32, q6Blocks*256)
	if err := dequantQ6_K(want, q6src); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("Q6_K [%d] = %g, want %g", i, got[i], want[i])
		}
	}

	// Malformed input keeps the sequential error.
	bad := format.Weight{Name: "bad", DType: tensor.Q4_0, Shape: tensor.Shape{64}, Data: make([]byte, 10)}
	if _, err := weightToF32(bad); err == nil {
		t.Fatal("malformed Q4_0 accepted")
	}
}
