package quant

import (
	"encoding/binary"
	"fmt"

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
	for i := 0; i < rows; i++ {
		dst[i] = dotQ4_0Row(w[i*rowBytes:(i+1)*rowBytes], x)
	}
	return nil
}

func dotQ4_0Row(row []byte, x []float32) float32 {
	var sum float32
	blocks := len(row) / Q4_0BlockBytes
	for blk := 0; blk < blocks; blk++ {
		b := row[blk*Q4_0BlockBytes:]
		d := F16ToF32(binary.LittleEndian.Uint16(b))
		xb := x[blk*Q4_0BlockValues:]
		for j := 0; j < 16; j++ {
			q := b[2+j]
			sum += d * float32(int(q&0x0f)-8) * xb[j]
			sum += d * float32(int(q>>4)-8) * xb[j+16]
		}
	}
	return sum
}

// MatVecQ4_0Parallel splits output rows across workers; per-element sums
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
	runRows(rows, rows*cols, workers, func(start, end int) {
		for i := start; i < end; i++ {
			dst[i] = dotQ4_0Row(w[i*rowBytes:(i+1)*rowBytes], x)
		}
	})
	return nil
}

// MatMulQ4_0Parallel is the batched prefill kernel:
// dst[t*rows+i] = dot(dequant(row i), x[t*cols:(t+1)*cols]). Each weight
// row is decoded once into scratch and applied to every token, and the dot
// accumulates in the same order as MatVecQ4_0, so results are bit-identical
// to per-token MatVecQ4_0. (Decoding interleaved with the dot scored ~2x
// slower at tokens>=11: the token-inner loop re-slices x per element.)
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
	if tokens == 1 {
		return MatVecQ4_0(dst, w, x, rows, cols)
	}
	runRows(rows, tokens*rows*cols, workers, func(start, end int) {
		scratch := make([]float32, cols)
		for i := start; i < end; i++ {
			// Lengths are prevalidated above, so this cannot fail.
			_ = DequantQ4_0(scratch, w[i*rowBytes:(i+1)*rowBytes])
			for t := 0; t < tokens; t++ {
				xt := x[t*cols : (t+1)*cols]
				var s float32
				for blk := 0; blk < blocksPerRow; blk++ {
					lo := blk * Q4_0BlockValues
					sb, xb := scratch[lo:], xt[lo:]
					for j := 0; j < 16; j++ {
						s += sb[j] * xb[j]
						s += sb[j+16] * xb[j+16]
					}
				}
				dst[t*rows+i] = s
			}
		}
	})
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
