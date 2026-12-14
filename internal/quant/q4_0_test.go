package quant_test

import (
	"errors"
	"math"
	"testing"

	"faust/internal/kern"
	"faust/internal/native"
	"faust/internal/quant"
	"faust/internal/tensor"
)

// q4Block builds one block with d = 1 (f16 0x3c00) and qs[j] = j | j<<4, so
// value k < 16 is k-8 and value k >= 16 is (k-16)-8 after the bias.
func q4Block() []byte {
	out := make([]byte, quant.Q4_0BlockBytes)
	out[0], out[1] = 0x00, 0x3c
	for j := 0; j < 16; j++ {
		out[2+j] = byte(j | j<<4)
	}
	return out
}

func TestDequantQ4_0(t *testing.T) {
	dst := make([]float32, 32)
	if err := quant.DequantQ4_0(dst, q4Block()); err != nil {
		t.Fatal(err)
	}
	for k := 0; k < 32; k++ {
		want := float32(k - 8)
		if k >= 16 {
			want = float32(k - 16 - 8)
		}
		if dst[k] != want {
			t.Fatalf("dst[%d] = %g, want %g", k, dst[k], want)
		}
	}
	if err := quant.DequantQ4_0(dst[:31], q4Block()); !errors.Is(err, quant.ErrLayout) {
		t.Fatalf("short dst = %v, want ErrLayout", err)
	}
	if err := quant.DequantQ4_0(dst, q4Block()[:17]); !errors.Is(err, quant.ErrLayout) {
		t.Fatalf("truncated src = %v, want ErrLayout", err)
	}
}

func TestMatVecQ4_0MatchesDequantThenScalar(t *testing.T) {
	const rows, cols = 3, 64
	blocksPerRow := cols / quant.Q4_0BlockValues
	w := make([]byte, 0, rows*blocksPerRow*quant.Q4_0BlockBytes)
	for r := 0; r < rows; r++ {
		for b := 0; b < blocksPerRow; b++ {
			blk := q4Block()
			// Distinct scales per (row, block), all exact halves.
			scale := uint16(0x3c00 + (r*blocksPerRow+b)*0x0100)
			blk[0] = byte(scale)
			blk[1] = byte(scale >> 8)
			w = append(w, blk...)
		}
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(math.Sin(float64(i) * 0.7))
	}
	got := make([]float32, rows)
	if err := quant.MatVecQ4_0(got, w, x, rows, cols); err != nil {
		t.Fatal(err)
	}
	dq := make([]float32, rows*cols)
	if err := quant.DequantQ4_0(dq, w); err != nil {
		t.Fatal(err)
	}
	want := make([]float32, rows)
	if err := kern.ScalarMatVec(want, [][]float32{dq, x}, kern.Attrs{Rows: rows, Cols: cols}); err != nil {
		t.Fatal(err)
	}
	// Activations are quantized to 8-bit blocks (error <= max|x_blk|/254
	// per element), so the got-vs-oracle diff is bounded deterministically
	// by sum over blocks of (max|x_blk|/254) * sum|w_blk|; a kernel bug
	// (wrong code, wrong scale) exceeds it by orders of magnitude.
	for i := range want {
		var bound float64
		for blk := 0; blk < blocksPerRow; blk++ {
			var maxX, sumW float64
			for j := 0; j < quant.Q4_0BlockValues; j++ {
				idx := blk*quant.Q4_0BlockValues + j
				if a := math.Abs(float64(x[idx])); a > maxX {
					maxX = a
				}
				sumW += math.Abs(float64(dq[i*cols+idx]))
			}
			bound += maxX / 254 * sumW
		}
		scale := math.Max(1, math.Abs(float64(want[i])))
		if diff := math.Abs(float64(got[i] - want[i])); diff > bound+1e-4*scale {
			t.Fatalf("MatVecQ4_0[%d] = %g, want %g (diff %g > bound %g)", i, got[i], want[i], diff, bound)
		}
	}
	// The pure-Go tier is allocation-free. The native tier makes one
	// purego.SyscallN call per matvec, whose variadic argument slice is
	// the single allowed allocation.
	wantAllocs := 0.0
	if native.Available() {
		wantAllocs = 1
	}
	if allocs := testing.AllocsPerRun(100, func() { _ = quant.MatVecQ4_0(got, w, x, rows, cols) }); allocs != wantAllocs {
		t.Errorf("MatVecQ4_0 allocs = %g, want %g", allocs, wantAllocs)
	}
}

func TestMatVecQ4_0Errors(t *testing.T) {
	x := make([]float32, 64)
	dst := make([]float32, 3)
	w := make([]byte, 3*2*quant.Q4_0BlockBytes)
	for name, err := range map[string]error{
		"bad cols":  quant.MatVecQ4_0(dst, w, x, 3, 33),
		"short w":   quant.MatVecQ4_0(dst, w[:len(w)-1], x, 3, 64),
		"short x":   quant.MatVecQ4_0(dst, w, x[:63], 3, 64),
		"short dst": quant.MatVecQ4_0(dst[:2], w, x, 3, 64),
	} {
		if !errors.Is(err, quant.ErrLayout) {
			t.Errorf("%s: err = %v, want ErrLayout", name, err)
		}
	}
	if _, ok := quant.DefaultRegistry.Lookup(tensor.Q4_0); !ok {
		t.Error("Q4_0 not registered in the default registry")
	}
}
