//go:build faust_vulkan

package vkbackend

import (
	"math"
	"testing"

	"faust/internal/quant"
)

// f16 bits for the exact binary scales used below (0.5, 0.25, 1.0).
var testScales = []uint16{0x3800, 0x3400, 0x3c00, 0x3800}

func makeQ4Weights(rows, cols int) []byte {
	blocksPerRow := cols / quant.Q4_0BlockValues
	w := make([]byte, 0, rows*blocksPerRow*quant.Q4_0BlockBytes)
	for blk := 0; blk < rows*blocksPerRow; blk++ {
		b := make([]byte, quant.Q4_0BlockBytes)
		d := testScales[blk%len(testScales)]
		b[0], b[1] = byte(d), byte(d>>8)
		for j := 0; j < 16; j++ {
			lo := byte((blk*7 + j*3) % 16)
			hi := byte((blk + j*5) % 16)
			b[2+j] = lo | hi<<4
		}
		w = append(w, b...)
	}
	return w
}

func makeQ6Weights(rows, cols int) []byte {
	blocksPerRow := cols / quant.Q6_KBlockValues
	w := make([]byte, 0, rows*blocksPerRow*quant.Q6_KBlockBytes)
	scales := []int8{-2, -1, 1, 2}
	for blk := 0; blk < rows*blocksPerRow; blk++ {
		b := make([]byte, quant.Q6_KBlockBytes)
		for i := 0; i < 128; i++ {
			b[i] = byte((blk*13 + i*5) % 256)
		}
		for i := 0; i < 64; i++ {
			b[128+i] = byte((blk*7 + i*3) % 256)
		}
		for i := 0; i < 16; i++ {
			b[192+i] = byte(scales[(blk+i)%len(scales)])
		}
		d := testScales[blk%len(testScales)]
		b[208], b[209] = byte(d), byte(d>>8)
		w = append(w, b...)
	}
	return w
}

func ramp(n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32((i*37)%17-8) * 0.25
	}
	return x
}

// oracleMatVec dequantizes w (dequant fills rows*cols) and does a float64
// dot per row. GPU activations are F32 and weights are dequantized
// identically, so the only difference is summation order.
func oracleMatVec(t *testing.T, dequant func(dst []float32, src []byte) error, w []byte, x []float32, rows, cols int) []float64 {
	t.Helper()
	dq := make([]float32, rows*cols)
	if err := dequant(dq, w); err != nil {
		t.Fatalf("oracle dequant: %v", err)
	}
	want := make([]float64, rows)
	for i := 0; i < rows; i++ {
		var s float64
		for j := 0; j < cols; j++ {
			s += float64(dq[i*cols+j]) * float64(x[j])
		}
		want[i] = s
	}
	return want
}

func checkRows(t *testing.T, name string, got []float32, want []float64) {
	t.Helper()
	for i := range want {
		tol := 1e-3 * math.Max(1, math.Abs(want[i]))
		if diff := math.Abs(float64(got[i]) - want[i]); diff > tol {
			t.Errorf("%s row %d: got %g want %g (diff %g > tol %g)", name, i, got[i], want[i], diff, tol)
		}
	}
}

func TestGPUBackendMatVec(t *testing.T) {
	backend := NewGPUBackend()

	// Bad layouts are rejected before any device work, so these assertions
	// hold even on machines without Vulkan.
	if _, err := backend.UploadQ4_0(make([]byte, 1), 8, 255); err == nil {
		t.Fatal("UploadQ4_0 with cols=255 (not a multiple of 32) accepted")
	}
	if _, err := backend.UploadQ6_K(make([]byte, 1), 4, 384); err == nil {
		t.Fatal("UploadQ6_K with cols=384 (not a multiple of 256) accepted")
	}
	if _, err := backend.UploadQ4_0(make([]byte, 17), 8, 256); err == nil {
		t.Fatal("UploadQ4_0 with short weights accepted")
	}

	// --- Q4_0: rows=8, cols=256 ---
	const q4Rows, q4Cols = 8, 256
	w4 := makeQ4Weights(q4Rows, q4Cols)
	x4 := ramp(q4Cols)
	h4, err := backend.UploadQ4_0(w4, q4Rows, q4Cols)
	if err != nil {
		t.Skipf("GPU backend unavailable here: %v", err)
	}
	if backend.DeviceName() == "" {
		t.Fatal("uploaded successfully but DeviceName is empty")
	}
	if backend.BudgetBytes() <= 0 {
		t.Fatalf("uploaded successfully but BudgetBytes=%d", backend.BudgetBytes())
	}
	got4 := make([]float32, q4Rows)
	if !backend.MatVecQ4_0(h4, got4, x4) {
		t.Fatal("MatVecQ4_0 returned false on a valid Q4_0 handle")
	}
	checkRows(t, "Q4_0", got4, oracleMatVec(t, quant.DequantQ4_0, w4, x4, q4Rows, q4Cols))

	// Wrong-kind handle and short slices must be declined, not dispatched.
	got6tmp := make([]float32, 4)
	if backend.MatVecQ6_K(h4, got6tmp, ramp(512)) {
		t.Fatal("MatVecQ6_K accepted a Q4_0 handle")
	}
	if backend.MatVecQ4_0(h4, got4[:q4Rows-1], x4) {
		t.Fatal("MatVecQ4_0 accepted a short dst")
	}
	if backend.MatVecQ4_0(h4, got4, x4[:q4Cols-1]) {
		t.Fatal("MatVecQ4_0 accepted a short x")
	}
	h4.Release()
	if backend.MatVecQ4_0(h4, got4, x4) {
		t.Fatal("MatVecQ4_0 accepted a released handle")
	}

	// --- Q6_K: rows=4, cols=512 ---
	const q6Rows, q6Cols = 4, 512
	w6 := makeQ6Weights(q6Rows, q6Cols)
	x6 := ramp(q6Cols)
	h6, err := backend.UploadQ6_K(w6, q6Rows, q6Cols)
	if err != nil {
		t.Fatalf("UploadQ6_K: %v", err)
	}
	defer h6.Release()
	got6 := make([]float32, q6Rows)
	if !backend.MatVecQ6_K(h6, got6, x6) {
		t.Fatal("MatVecQ6_K returned false on a valid Q6_K handle")
	}
	checkRows(t, "Q6_K", got6, oracleMatVec(t, quant.DequantQ6_K, w6, x6, q6Rows, q6Cols))
	if backend.MatVecQ4_0(h6, got4, x4) {
		t.Fatal("MatVecQ4_0 accepted a Q6_K handle")
	}

	// Odd shapes: Q6_K rows=3 (210-byte blocks end 2-mod-4, exercising the
	// padded upload range) and Q4_0 cols=96 (not a multiple of the 1024
	// thread stride). One Q4 block carries a subnormal scale (0x0001).
	const q6oRows, q6oCols = 3, 256
	w6o := makeQ6Weights(q6oRows, q6oCols)
	h6o, err := backend.UploadQ6_K(w6o, q6oRows, q6oCols)
	if err != nil {
		t.Fatalf("UploadQ6_K odd: %v", err)
	}
	defer h6o.Release()
	got6o := make([]float32, q6oRows)
	if !backend.MatVecQ6_K(h6o, got6o, ramp(q6oCols)) {
		t.Fatal("MatVecQ6_K returned false on odd-shape handle")
	}
	checkRows(t, "Q6_K odd", got6o, oracleMatVec(t, quant.DequantQ6_K, w6o, ramp(q6oCols), q6oRows, q6oCols))

	const q4oRows, q4oCols = 5, 96
	w4o := makeQ4Weights(q4oRows, q4oCols)
	w4o[0], w4o[1] = 0x01, 0x00 // subnormal d in the first block
	h4o, err := backend.UploadQ4_0(w4o, q4oRows, q4oCols)
	if err != nil {
		t.Fatalf("UploadQ4_0 odd: %v", err)
	}
	defer h4o.Release()
	got4o := make([]float32, q4oRows)
	if !backend.MatVecQ4_0(h4o, got4o, ramp(q4oCols)) {
		t.Fatal("MatVecQ4_0 returned false on odd-shape handle")
	}
	checkRows(t, "Q4_0 odd", got4o, oracleMatVec(t, quant.DequantQ4_0, w4o, ramp(q4oCols), q4oRows, q4oCols))
}

// TestGPUBackendMatMul checks the prefill path: all tokens in one dispatch,
// dst laid out [token][row]. Oracle is dequantize + float64 dot per token.
func TestGPUBackendMatMul(t *testing.T) {
	backend := NewGPUBackend()
	const tokens = 5

	check := func(name string, rows, cols int, w []byte, dequant func([]float32, []byte) error, upload func([]byte, int, int) (quant.GPUWeight, error), matmul func(quant.GPUWeight, []float32, []float32, int, int, int) bool) {
		t.Helper()
		h, err := upload(w, rows, cols)
		if err != nil {
			t.Skipf("GPU backend unavailable here: %v", err)
		}
		defer h.Release()
		x := make([]float32, tokens*cols)
		for tok := 0; tok < tokens; tok++ {
			copy(x[tok*cols:], ramp(cols))
			for i := range x[tok*cols : (tok+1)*cols] {
				x[tok*cols+i] *= float32(tok + 1)
			}
		}
		got := make([]float32, tokens*rows)
		if !matmul(h, got, x, tokens, rows, cols) {
			t.Fatalf("%s MatMul returned false on a valid handle", name)
		}
		dq := make([]float32, rows*cols)
		if err := dequant(dq, w); err != nil {
			t.Fatalf("oracle dequant: %v", err)
		}
		for tok := 0; tok < tokens; tok++ {
			for i := 0; i < rows; i++ {
				var s float64
				for j := 0; j < cols; j++ {
					s += float64(dq[i*cols+j]) * float64(x[tok*cols+j])
				}
				tol := 1e-3 * math.Max(1, math.Abs(s))
				if diff := math.Abs(float64(got[tok*rows+i]) - s); diff > tol {
					t.Errorf("%s tok %d row %d: got %g want %g (diff %g > tol %g)", name, tok, i, got[tok*rows+i], s, diff, tol)
				}
			}
		}
		// Declined shapes must not dispatch.
		if matmul(h, got, x, tokens, rows+1, cols) {
			t.Errorf("%s MatMul accepted wrong rows", name)
		}
		if matmul(h, got[:len(got)-1], x, tokens, rows, cols) {
			t.Errorf("%s MatMul accepted short dst", name)
		}
	}

	check("Q4_0", 8, 256, makeQ4Weights(8, 256), quant.DequantQ4_0, backend.UploadQ4_0, backend.MatMulQ4_0)
	check("Q6_K", 4, 512, makeQ6Weights(4, 512), quant.DequantQ6_K, backend.UploadQ6_K, backend.MatMulQ6_K)
}
