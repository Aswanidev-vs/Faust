package native_test

import (
	"encoding/binary"
	"math"
	"testing"

	"faust/internal/native"
	"faust/internal/quant"
)

// halfQuarter is the f16 encoding of 0.25. Every dequantized weight below is
// an exact small multiple of it, so the only difference between the native and
// Go kernels is the order the products are summed in.
const halfQuarter = 0x3400

func q4_0Bytes(rows, cols int, seed uint32) []byte {
	blocks := cols / quant.Q4_0BlockValues
	out := make([]byte, rows*blocks*quant.Q4_0BlockBytes)
	s := seed
	for i := 0; i < len(out); i += quant.Q4_0BlockBytes {
		binary.LittleEndian.PutUint16(out[i:], halfQuarter)
		for j := 0; j < 16; j++ {
			s = s*1664525 + 1013904223
			out[i+2+j] = byte(s >> 24)
		}
	}
	return out
}

func q6KBytes(rows, cols int, seed uint32) []byte {
	blocks := cols / quant.Q6_KBlockValues
	out := make([]byte, rows*blocks*quant.Q6_KBlockBytes)
	s := seed
	next := func() byte {
		s = s*1664525 + 1013904223
		return byte(s >> 24)
	}
	for i := 0; i < len(out); i += quant.Q6_KBlockBytes {
		b := out[i:]
		for j := 0; j < 128; j++ {
			b[j] = next()
		}
		for j := 0; j < 64; j++ {
			b[128+j] = next()
		}
		for j := 0; j < 16; j++ {
			b[192+j] = byte(int8(next() >> 4)) // scales stay in [-8,7]
		}
		binary.LittleEndian.PutUint16(b[208:], halfQuarter)
	}
	return out
}

func ramps(n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(i%7-3) * 0.5
	}
	return x
}

// oracleDot dequantizes w and dots in float64: an independent reference
// that does not share the dispatch under test (quant.MatVec* would just
// call the native kernel again when it is loaded). It also returns, per
// row, the deterministic activation-quantization error bound
// sum_blk (max|x_blk|/254) * sum|w_blk| for blockValues-sized blocks:
// the native kernel quantizes activations to 8 bits, so its result must
// differ from the float oracle by at most that bound, while any real
// kernel bug (wrong nibble order, wrong scale, wrong bias) exceeds it
// by orders of magnitude.
func oracleDot(t testing.TB, w []byte, x []float32, rows, cols, blockValues, blockBytes int, dequant func([]float32, []byte) error) (want []float32, bounds []float64) {
	t.Helper()
	deq := make([]float32, rows*cols)
	if err := dequant(deq, w); err != nil {
		t.Fatalf("dequant oracle: %v", err)
	}
	want = make([]float32, rows)
	bounds = make([]float64, rows)
	for i := 0; i < rows; i++ {
		var acc float64
		for j := 0; j < cols; j++ {
			acc += float64(deq[i*cols+j]) * float64(x[j])
		}
		want[i] = float32(acc)
		var bound float64
		for blk := 0; blk < cols/blockValues; blk++ {
			var maxX, sumW float64
			for j := 0; j < blockValues; j++ {
				idx := blk*blockValues + j
				if a := math.Abs(float64(x[idx])); a > maxX {
					maxX = a
				}
				sumW += math.Abs(float64(deq[i*cols+idx]))
			}
			bound += maxX / 254 * sumW
		}
		bounds[i] = bound
	}
	return want, bounds
}

func checkAgainstOracle(t testing.TB, name string, got, want []float32, bounds []float64) {
	t.Helper()
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		eps := 1e-4 * math.Max(1, math.Abs(float64(want[i])))
		if diff > bounds[i]+eps {
			t.Errorf("%s row %d: got %g want %g diff %g > bound %g", name, i, got[i], want[i], diff, bounds[i])
		}
	}
}

func TestQ4_0NativeMatchesGo(t *testing.T) {
	if !native.Available() {
		t.Skipf("native kernels unavailable: %s", native.Note())
	}
	const rows, cols = 64, 2048
	w := q4_0Bytes(rows, cols, 1)
	x := ramps(cols)

	want, bounds := oracleDot(t, w, x, rows, cols, quant.Q4_0BlockValues, quant.Q4_0BlockBytes, quant.DequantQ4_0)
	got := make([]float32, rows)
	if !native.Q4_0MatVec(got, w, x, rows, cols) {
		t.Fatal("native.Q4_0MatVec declined a valid call")
	}
	checkAgainstOracle(t, "Q4_0", got, want, bounds)
}

func TestQ6_KNativeMatchesGo(t *testing.T) {
	if !native.Available() {
		t.Skipf("native kernels unavailable: %s", native.Note())
	}
	const rows, cols = 64, 2048 // 8 blocks per row
	w := q6KBytes(rows, cols, 7)
	x := ramps(cols)

	want, bounds := oracleDot(t, w, x, rows, cols, quant.Q6_KBlockValues, quant.Q6_KBlockBytes, quant.DequantQ6_K)
	got := make([]float32, rows)
	if !native.Q6_KMatVec(got, w, x, rows, cols) {
		t.Fatal("native.Q6_KMatVec declined a valid call")
	}
	checkAgainstOracle(t, "Q6_K", got, want, bounds)
}

func q8_0Bytes(rows, cols int, seed uint32) []byte {
	blocks := cols / quant.Q8_0BlockValues
	out := make([]byte, rows*blocks*quant.Q8_0BlockBytes)
	s := seed
	for i := 0; i < len(out); i += quant.Q8_0BlockBytes {
		binary.LittleEndian.PutUint16(out[i:], halfQuarter)
		for j := 0; j < 32; j++ {
			s = s*1664525 + 1013904223
			// Keep codes in [-127,127]: the native kernel's pair
			// arithmetic assumes weights never reach -128 either.
			out[i+2+j] = byte(int8(int(s>>24)%255 - 127))
		}
	}
	return out
}

func TestQ8_0NativeMatchesGo(t *testing.T) {
	if !native.Available() {
		t.Skipf("native kernels unavailable: %s", native.Note())
	}
	const rows, cols = 64, 2048
	w := q8_0Bytes(rows, cols, 3)
	x := ramps(cols)

	want, bounds := oracleDot(t, w, x, rows, cols, quant.Q8_0BlockValues, quant.Q8_0BlockBytes, quant.DequantQ8_0)
	got := make([]float32, rows)
	if !native.Q8_0MatVec(got, w, x, rows, cols) {
		t.Fatal("native.Q8_0MatVec declined a valid call")
	}
	checkAgainstOracle(t, "Q8_0", got, want, bounds)
}

// TestNativeRejectsBadArgs covers the guards that keep the C side from reading
// past a short buffer: they must return false, never call through.
func TestNativeRejectsBadArgs(t *testing.T) {
	w := q4_0Bytes(4, 32, 1)
	x := ramps(32)
	ok := native.Q4_0MatVec(make([]float32, 4), w, x, 4, 32)
	if !ok {
		t.Skip("native kernels unavailable")
	}
	cases := []struct {
		name       string
		dst        []float32
		w          []byte
		x          []float32
		rows, cols int
	}{
		{"zero rows", make([]float32, 4), w, x, 0, 32},
		{"negative cols", make([]float32, 4), w, x, 4, -32},
		{"short dst", make([]float32, 2), w, x, 4, 32},
		{"short x", make([]float32, 4), w, ramps(8), 4, 32},
		{"empty w", make([]float32, 4), nil, x, 4, 32},
	}
	for _, c := range cases {
		if native.Q4_0MatVec(c.dst, c.w, c.x, c.rows, c.cols) {
			t.Errorf("%s: expected false, got true", c.name)
		}
	}
}
