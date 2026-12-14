package quant_test

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"faust/internal/kern"
	"faust/internal/native"
	"faust/internal/quant"
	"faust/internal/tensor"
)

// block builds one Q8_0 block: d as f16 bits (1.0 = 0x3c00) and 32 int8 values.
func block(dBits uint16, qs []int8) []byte {
	out := make([]byte, quant.Q8_0BlockBytes)
	binary.LittleEndian.PutUint16(out, dBits)
	for i, q := range qs {
		out[2+i] = byte(q)
	}
	return out
}

func TestF16ToF32(t *testing.T) {
	tests := []struct {
		in   uint16
		want float32
	}{
		{0x0000, 0},
		{0x8000, float32(math.Copysign(0, -1))},
		{0x3c00, 1},
		{0xbc00, -1},
		{0x4000, 2},
		{0x3555, 0.333251953125}, // 1/3 rounded to half precision
		{0x0001, 5.960464477539063e-08},
		{0x7c00, float32(math.Inf(1))},
		{0xfc00, float32(math.Inf(-1))},
	}
	for _, tt := range tests {
		got := quant.F16ToF32(tt.in)
		if got != tt.want && !(math.IsNaN(float64(got)) && math.IsNaN(float64(tt.want))) {
			t.Errorf("F16ToF32(%#04x) = %g, want %g", tt.in, got, tt.want)
		}
	}
	if got := quant.F16ToF32(0x7e00); !math.IsNaN(float64(got)) {
		t.Errorf("F16ToF32(NaN) = %g, want NaN", got)
	}
}

func TestDequantQ8_0(t *testing.T) {
	qs := make([]int8, 32)
	for i := range qs {
		qs[i] = int8(i - 16)
	}
	src := block(0x3c00, qs) // d = 1
	dst := make([]float32, 32)
	if err := quant.DequantQ8_0(dst, src); err != nil {
		t.Fatal(err)
	}
	for i, v := range dst {
		if want := float32(qs[i]); v != want {
			t.Fatalf("dst[%d] = %g, want %g", i, v, want)
		}
	}
	if err := quant.DequantQ8_0(dst[:31], src); !errors.Is(err, quant.ErrLayout) {
		t.Fatalf("short dst = %v, want ErrLayout", err)
	}
	if err := quant.DequantQ8_0(dst, src[:33]); !errors.Is(err, quant.ErrLayout) {
		t.Fatalf("truncated src = %v, want ErrLayout", err)
	}
}

func TestMatVecQ8_0MatchesDequantThenScalar(t *testing.T) {
	const rows, cols = 3, 64
	blocksPerRow := cols / quant.Q8_0BlockValues
	w := make([]byte, 0, rows*blocksPerRow*quant.Q8_0BlockBytes)
	for r := 0; r < rows; r++ {
		for b := 0; b < blocksPerRow; b++ {
			d := uint16(0x3c00 + r*0x0100 + b*0x0020) // distinct nonzero scales
			qs := make([]int8, 32)
			for i := range qs {
				qs[i] = int8((i*7+r*13+b*3)%250 - 125)
			}
			w = append(w, block(d, qs)...)
		}
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(math.Sin(float64(i) * 0.7))
	}
	got := make([]float32, rows)
	if err := quant.MatVecQ8_0(got, w, x, rows, cols); err != nil {
		t.Fatal(err)
	}

	// Oracle: dequantize everything, then the scalar float32 MatVec.
	dq := make([]float32, rows*cols)
	if err := quant.DequantQ8_0(dq, w); err != nil {
		t.Fatal(err)
	}
	want := make([]float32, rows)
	if err := kern.ScalarMatVec(want, [][]float32{dq, x}, kern.Attrs{Rows: rows, Cols: cols}); err != nil {
		t.Fatal(err)
	}
	// Deterministic activation-quantization bound (see q4_0_test): per
	// element error <= max|x_blk|/254 with 32-value blocks.
	for i := range want {
		var bound float64
		for blk := 0; blk < blocksPerRow; blk++ {
			var maxX, sumW float64
			for j := 0; j < quant.Q8_0BlockValues; j++ {
				idx := blk*quant.Q8_0BlockValues + j
				if a := math.Abs(float64(x[idx])); a > maxX {
					maxX = a
				}
				sumW += math.Abs(float64(dq[i*cols+idx]))
			}
			bound += maxX / 254 * sumW
		}
		if diff := math.Abs(float64(got[i] - want[i])); diff > bound+1e-4 {
			t.Fatalf("MatVecQ8_0[%d] = %g, want %g (diff %g > bound %g)", i, got[i], want[i], diff, bound)
		}
	}

	// See TestMatVecQ4_0MatchesDequantThenScalar for the native-tier
	// single-allocation allowance (purego.SyscallN argument slice).
	wantAllocs := 0.0
	if native.Available() {
		wantAllocs = 1
	}
	if allocs := testing.AllocsPerRun(100, func() { _ = quant.MatVecQ8_0(got, w, x, rows, cols) }); allocs != wantAllocs {
		t.Errorf("MatVecQ8_0 allocs = %g, want %g", allocs, wantAllocs)
	}
}

func TestMatVecQ8_0Errors(t *testing.T) {
	x := make([]float32, 64)
	dst := make([]float32, 3)
	w := make([]byte, 3*2*quant.Q8_0BlockBytes)
	for name, err := range map[string]error{
		"bad cols":  quant.MatVecQ8_0(dst, w, x, 3, 33),
		"short w":   quant.MatVecQ8_0(dst, w[:len(w)-1], x, 3, 64),
		"short x":   quant.MatVecQ8_0(dst, w, x[:63], 3, 64),
		"short dst": quant.MatVecQ8_0(dst[:2], w, x, 3, 64),
		"zero rows": quant.MatVecQ8_0(dst, w, x, 0, 64),
	} {
		if !errors.Is(err, quant.ErrLayout) {
			t.Errorf("%s: err = %v, want ErrLayout", name, err)
		}
	}
}

func TestRegistry(t *testing.T) {
	r := quant.NewRegistry()
	codec := quant.Codec{BlockValues: 32, BlockBytes: 34, Dequant: quant.DequantQ8_0}
	if err := r.Register(tensor.Q8_0, codec); err != nil {
		t.Fatal(err)
	}
	if err := r.Register(tensor.Q8_0, codec); err == nil {
		t.Fatal("duplicate registration accepted")
	}
	if err := r.Register(tensor.Q4_0, quant.Codec{BlockValues: 0, BlockBytes: 18, Dequant: quant.DequantQ8_0}); err == nil {
		t.Fatal("zero block values accepted")
	}
	if _, ok := r.Lookup(tensor.Q8_0); !ok {
		t.Fatal("Q8_0 not registered")
	}
	if _, ok := r.Lookup(tensor.Q4_0); ok {
		t.Fatal("Q4_0 unexpectedly registered")
	}
	if _, ok := quant.DefaultRegistry.Lookup(tensor.Q8_0); !ok {
		t.Fatal("default registry lacks Q8_0")
	}
}
