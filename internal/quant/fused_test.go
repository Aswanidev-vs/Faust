package quant_test

import (
	"encoding/binary"
	"math"
	"testing"

	"faust/internal/quant"
)

// q4BlockBytes builds one Q4_0 block with scale d=0.5 and patterned nibbles.
func q4BlockBytes(seed int) []byte {
	out := make([]byte, quant.Q4_0BlockBytes)
	binary.LittleEndian.PutUint16(out, 0x3800)
	for j := range out[2:] {
		out[2+j] = byte(seed*13 + j*7)
	}
	return out
}

func TestQ6KHandValues(t *testing.T) {
	blk := make([]byte, quant.Q6_KBlockBytes)
	for i := 192; i < 208; i++ {
		blk[i] = 1 // all scales 1
	}
	binary.LittleEndian.PutUint16(blk[208:], 0x3c00) // d = 1.0
	// All-zero quants decode to (0|0)-32 = -32 everywhere.
	dst := make([]float32, quant.Q6_KBlockValues)
	if err := quant.DequantQ6_K(dst, blk); err != nil {
		t.Fatal(err)
	}
	for i, v := range dst {
		if v != -32 {
			t.Fatalf("zero-quant [%d] = %g, want -32", i, v)
		}
	}
	// ql[0]=0x21 (lo nibble 1, hi 2), qh[0]=0x02 (lane0=2): y[0]=(1|(2<<4))-32=1,
	// y[64]=2-32=-30 with scale 1.
	blk[0] = 0x21
	blk[128] = 0x02
	if err := quant.DequantQ6_K(dst, blk); err != nil {
		t.Fatal(err)
	}
	if dst[0] != 1 || dst[64] != -30 {
		t.Fatalf("patterned: y[0]=%g y[64]=%g, want 1/-30", dst[0], dst[64])
	}
	if _, ok := quant.DefaultRegistry.Lookup(6); ok { // placeholder kind check below
		_ = ok
	}
}

func TestQ6KMatVecMatchesDequant(t *testing.T) {
	const blocks = 8 // one row of 8 blocks = 2048 cols
	cols := blocks * quant.Q6_KBlockValues
	rows := 5
	w := make([]byte, 0, rows*blocks*quant.Q6_KBlockBytes)
	for r := 0; r < rows; r++ {
		for b := 0; b < blocks; b++ {
			blk := make([]byte, quant.Q6_KBlockBytes)
			for i := 0; i < 208; i++ {
				blk[i] = byte(r*31 + b*17 + i*3)
			}
			for i := 192; i < 208; i++ {
				blk[i] = byte((r+b)%3 + 1)
			}
			binary.LittleEndian.PutUint16(blk[208:], 0x3800)
			w = append(w, blk...)
		}
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(math.Sin(float64(i)*0.7)) * 0.05
	}
	deq := make([]float32, rows*cols)
	if err := quant.DequantQ6_K(deq, w); err != nil {
		t.Fatal(err)
	}
	want := make([]float32, rows)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			want[i] += deq[i*cols+j] * x[j]
		}
	}
	got := make([]float32, rows)
	if err := quant.MatVecQ6_KParallel(got, w, x, rows, cols, 4); err != nil {
		t.Fatal(err)
	}
	// Deterministic activation-quantization bound with 256-value Q8_K
	// blocks (see q4_0_test): error <= sum_super (max|x_super|/254) *
	// sum|w_super|.
	for i := range want {
		var bound float64
		for blk := 0; blk < blocks; blk++ {
			var maxX, sumW float64
			for j := 0; j < quant.Q6_KBlockValues; j++ {
				idx := blk*quant.Q6_KBlockValues + j
				if a := math.Abs(float64(x[idx])); a > maxX {
					maxX = a
				}
				sumW += math.Abs(float64(deq[i*cols+idx]))
			}
			bound += maxX / 254 * sumW
		}
		if math.Abs(float64(got[i]-want[i])) > bound+1e-3*math.Max(1, math.Abs(float64(want[i]))) {
			t.Fatalf("Q6_K matvec par [%d] = %g, want %g (bound %g)", i, got[i], want[i], bound)
		}
	}
	scalar := make([]float32, rows)
	if err := quant.MatVecQ6_K(scalar, w, x, rows, cols); err != nil {
		t.Fatal(err)
	}
	for i := range scalar {
		if scalar[i] != got[i] {
			t.Fatalf("parallel != scalar at %d: %g vs %g", i, got[i], scalar[i])
		}
	}
}

func TestFusedParallelMatchesScalar(t *testing.T) {
	// Q4_0: rows x cols large enough to trigger fan-out.
	const rows, cols = 256, 512
	w := make([]byte, 0, rows*cols/32*quant.Q4_0BlockBytes)
	for i := 0; i < rows*cols/32; i++ {
		w = append(w, q4BlockBytes(i)...)
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(math.Cos(float64(i)*0.3)) * 0.1
	}
	want := make([]float32, rows)
	if err := quant.MatVecQ4_0(want, w, x, rows, cols); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, rows)
	if err := quant.MatVecQ4_0Parallel(got, w, x, rows, cols, 8); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("Q4_0 parallel [%d] = %g, want %g", i, got[i], want[i])
		}
	}
	// Batched: per-token results must equal scalar matvec exactly.
	const tokens = 7
	xs := make([]float32, tokens*cols)
	for i := range xs {
		xs[i] = float32(math.Sin(float64(i)*1.1)) * 0.1
	}
	batched := make([]float32, tokens*rows)
	if err := quant.MatMulQ4_0Parallel(batched, w, xs, tokens, rows, cols, 8); err != nil {
		t.Fatal(err)
	}
	for tt := 0; tt < tokens; tt++ {
		one := make([]float32, rows)
		if err := quant.MatVecQ4_0(one, w, xs[tt*cols:(tt+1)*cols], rows, cols); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < rows; i++ {
			if batched[tt*rows+i] != one[i] {
				t.Fatalf("batched t=%d i=%d: %g vs %g", tt, i, batched[tt*rows+i], one[i])
			}
		}
	}
	// Q8_0 parallel == scalar.
	const q8rows, q8cols = 128, 256
	w8 := make([]byte, 0, q8rows*q8cols/32*quant.Q8_0BlockBytes)
	for i := 0; i < q8rows*q8cols/32; i++ {
		blk := make([]byte, quant.Q8_0BlockBytes)
		binary.LittleEndian.PutUint16(blk, 0x3800)
		for j := 2; j < quant.Q8_0BlockBytes; j++ {
			blk[j] = byte(i*7 + j)
		}
		w8 = append(w8, blk...)
	}
	x8 := make([]float32, q8cols)
	for i := range x8 {
		x8[i] = float32(math.Sin(float64(i)*0.9)) * 0.1
	}
	want8 := make([]float32, q8rows)
	if err := quant.MatVecQ8_0(want8, w8, x8, q8rows, q8cols); err != nil {
		t.Fatal(err)
	}
	got8 := make([]float32, q8rows)
	if err := quant.MatVecQ8_0Parallel(got8, w8, x8, q8rows, q8cols, 8); err != nil {
		t.Fatal(err)
	}
	for i := range want8 {
		if got8[i] != want8[i] {
			t.Fatalf("Q8_0 parallel [%d] = %g, want %g", i, got8[i], want8[i])
		}
	}
	// Error paths.
	if err := quant.MatMulQ4_0Parallel(make([]float32, 3), w, xs, tokens, rows, cols, 1); err == nil {
		t.Fatal("short dst accepted")
	}
	if err := quant.MatVecQ6_K(make([]float32, rows), w, x, rows, cols); err == nil {
		t.Fatal("Q4 bytes accepted as Q6_K")
	}
}
