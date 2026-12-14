package quant

import (
	"encoding/binary"
	"fmt"

	"faust/internal/native"
	"faust/internal/tensor"
)

// Q4_0 layout (llama.cpp ggml-common.h, R1 §3.1 / ARCHITECTURE.md §7.3):
// 32 values in 18 bytes, d:f16 followed by 16 bytes of nibbles. Value j < 16
// is the low nibble of qs[j], value j >= 16 the high nibble of qs[j-16];
// each is scaled by d after subtracting the 8 bias.
const (
	Q4_0BlockValues = 32
	Q4_0BlockBytes  = 18
)

// DequantQ4_0 expands Q4_0 blocks into dst (BlockValues per block).
func DequantQ4_0(dst []float32, src []byte) error {
	if len(src)%Q4_0BlockBytes != 0 {
		return fmt.Errorf("%w: %d bytes is not a whole number of Q4_0 blocks (%d)", ErrLayout, len(src), Q4_0BlockBytes)
	}
	want := len(src) / Q4_0BlockBytes * Q4_0BlockValues
	if len(dst) != want {
		return fmt.Errorf("%w: dst %d elements, want %d", ErrLayout, len(dst), want)
	}
	for blk, off := 0, 0; off < len(src); blk, off = blk+1, off+Q4_0BlockBytes {
		b := src[off : off+Q4_0BlockBytes]
		d := F16ToF32(binary.LittleEndian.Uint16(b))
		out := dst[blk*Q4_0BlockValues:]
		for j := 0; j < 16; j++ {
			q := b[2+j]
			out[j] = d * float32(int(q&0x0f)-8)
			out[j+16] = d * float32(int(q>>4)-8)
		}
	}
	return nil
}

// MatVecQ4_0 is the fused weight-side kernel: dst[i] = dot(dequant(row i), x).
// w holds rows*cols weights, cols must be a positive multiple of 32.
func MatVecQ4_0(dst []float32, w []byte, x []float32, rows, cols int) error {
	if rows <= 0 || cols <= 0 || cols%Q4_0BlockValues != 0 {
		return fmt.Errorf("%w: rows %d, cols %d (cols must be a positive multiple of %d)", ErrLayout, rows, cols, Q4_0BlockValues)
	}
	blocksPerRow := cols / Q4_0BlockValues
	wantW := rows * blocksPerRow * Q4_0BlockBytes
	if len(w) != wantW {
		return fmt.Errorf("%w: weights %d bytes, want %d", ErrLayout, len(w), wantW)
	}
	if len(x) != cols {
		return fmt.Errorf("%w: x %d elements, want %d", ErrLayout, len(x), cols)
	}
	if len(dst) != rows {
		return fmt.Errorf("%w: dst %d elements, want %d", ErrLayout, len(dst), rows)
	}
	rowBytes := blocksPerRow * Q4_0BlockBytes
	if native.Q4_0MatVec(dst, w, x, rows, cols) {
		return nil
	}
	act, hold := getQ8(blocksPerRow)
	defer putQ8(hold)
	quantizeQ8_0(x, act)
	for i := 0; i < rows; i++ {
		dst[i] = dotQ4_0RowQ8(w[i*rowBytes:(i+1)*rowBytes], act)
	}
	return nil
}

// MatVecQ4_0Parallel splits output rows across workers; per-row results
// are identical to MatVecQ4_0.
func MatVecQ4_0Parallel(dst []float32, w []byte, x []float32, rows, cols, workers int) error {
	if rows <= 0 || cols <= 0 || cols%Q4_0BlockValues != 0 {
		return fmt.Errorf("%w: rows %d, cols %d (cols must be a positive multiple of %d)", ErrLayout, rows, cols, Q4_0BlockValues)
	}
	blocksPerRow := cols / Q4_0BlockValues
	wantW := rows * blocksPerRow * Q4_0BlockBytes
	if len(w) != wantW {
		return fmt.Errorf("%w: weights %d bytes, want %d", ErrLayout, len(w), wantW)
	}
	if len(x) != cols {
		return fmt.Errorf("%w: x %d elements, want %d", ErrLayout, len(x), cols)
	}
	if len(dst) != rows {
		return fmt.Errorf("%w: dst %d elements, want %d", ErrLayout, len(dst), rows)
	}
	rowBytes := blocksPerRow * Q4_0BlockBytes
	if native.Available() {
		runRows(rows, rows*cols, workers, func(start, end int) {
			if native.Q4_0MatVec(dst[start:end], w[start*rowBytes:end*rowBytes], x, end-start, cols) {
				return
			}
			// Unreachable with validated lengths; kept so a declined
			// chunk still produces its rows.
			act, hold := getQ8(blocksPerRow)
			defer putQ8(hold)
			quantizeQ8_0(x, act)
			for i := start; i < end; i++ {
				dst[i] = dotQ4_0RowQ8(w[i*rowBytes:(i+1)*rowBytes], act)
			}
		})
		return nil
	}
	act, hold := getQ8(blocksPerRow)
	defer putQ8(hold)
	quantizeQ8_0(x, act)
	runRows(rows, rows*cols, workers, func(start, end int) {
		for i := start; i < end; i++ {
			dst[i] = dotQ4_0RowQ8(w[i*rowBytes:(i+1)*rowBytes], act)
		}
	})
	return nil
}

// MatMulQ4_0Parallel is the batched prefill kernel:
// dst[t*rows+i] = dot(dequant(row i), x[t*cols:(t+1)*cols]). It runs the
// per-token integer vec_dot (activations quantized once per token, weights
// re-read per token), so results are identical to per-token
// MatVecQ4_0Parallel. A tiled GEMM that holds each unpacked weight block
// in registers across tokens (llama.cpp's llamafile sgemm) is future work;
// the previous Go dequantize-row-to-scratch variant only won while the
// per-token kernel converted every weight to float.
func MatMulQ4_0Parallel(dst []float32, w []byte, x []float32, tokens, rows, cols, workers int) error {
	if tokens <= 0 || rows <= 0 || cols <= 0 || cols%Q4_0BlockValues != 0 {
		return fmt.Errorf("%w: tokens %d rows %d cols %d (cols must be a positive multiple of %d)", ErrLayout, tokens, rows, cols, Q4_0BlockValues)
	}
	blocksPerRow := cols / Q4_0BlockValues
	rowBytes := blocksPerRow * Q4_0BlockBytes
	if len(w) != rows*rowBytes {
		return fmt.Errorf("%w: weights %d bytes, want %d", ErrLayout, len(w), rows*rowBytes)
	}
	if len(x) != tokens*cols {
		return fmt.Errorf("%w: x %d elements, want %d", ErrLayout, len(x), tokens*cols)
	}
	if len(dst) != tokens*rows {
		return fmt.Errorf("%w: dst %d elements, want %d", ErrLayout, len(dst), tokens*rows)
	}
	for t := 0; t < tokens; t++ {
		if err := MatVecQ4_0Parallel(dst[t*rows:(t+1)*rows], w, x[t*cols:(t+1)*cols], rows, cols, workers); err != nil {
			return err
		}
	}
	return nil
}

// init registers Q4_0 with the default codec table. DefaultRegistry is a
// package variable, initialized before init runs.
func init() {
	if err := DefaultRegistry.Register(tensor.Q4_0, Codec{
		BlockValues: Q4_0BlockValues,
		BlockBytes:  Q4_0BlockBytes,
		Dequant:     DequantQ4_0,
	}); err != nil {
		panic(err)
	}
}
