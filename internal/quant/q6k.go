package quant

import (
	"encoding/binary"
	"fmt"

	"faust/internal/tensor"
)

// Q6_K layout (llama.cpp ggml-common.h): 256 values in 210 bytes — ql[128],
// qh[64], scales[16]int8 sub-block scales, d:f16. Each 6-bit value is
// ((ql nibble) | ((qh 2-bit lane) << 4)) - 32, scaled by d*scale.
const (
	Q6_KBlockValues = 256
	Q6_KBlockBytes  = 210
)

// DequantQ6_K expands Q6_K blocks into dst (BlockValues per block).
func DequantQ6_K(dst []float32, src []byte) error {
	if len(src)%Q6_KBlockBytes != 0 {
		return fmt.Errorf("%w: %d bytes is not a whole number of Q6_K blocks (%d)", ErrLayout, len(src), Q6_KBlockBytes)
	}
	want := len(src) / Q6_KBlockBytes * Q6_KBlockValues
	if len(dst) != want {
		return fmt.Errorf("%w: dst %d elements, want %d", ErrLayout, len(dst), want)
	}
	for blk, off := 0, 0; off < len(src); blk, off = blk+1, off+Q6_KBlockBytes {
		b := src[off : off+Q6_KBlockBytes]
		d := F16ToF32(binary.LittleEndian.Uint16(b[208:210]))
		ql, qh, sc := b[:128], b[128:192], b[192:208]
		out := dst[blk*Q6_KBlockValues:]
		for n := 0; n < Q6_KBlockValues; n += 128 {
			for l := 0; l < 32; l++ {
				is := l / 16
				q1 := (int(ql[l]&0x0F) | ((int(qh[l]>>0) & 3) << 4)) - 32
				q2 := (int(ql[l+32]&0x0F) | ((int(qh[l]>>2) & 3) << 4)) - 32
				q3 := (int(ql[l]>>4) | ((int(qh[l]>>4) & 3) << 4)) - 32
				q4 := (int(ql[l+32]>>4) | ((int(qh[l]>>6) & 3) << 4)) - 32
				y := out[n:]
				y[l] = d * float32(int8(sc[is])) * float32(q1)
				y[l+32] = d * float32(int8(sc[is+2])) * float32(q2)
				y[l+64] = d * float32(int8(sc[is+4])) * float32(q3)
				y[l+96] = d * float32(int8(sc[is+6])) * float32(q4)
			}
			ql, qh, sc = ql[64:], qh[32:], sc[8:]
		}
	}
	return nil
}

func dotQ6_KRow(row []byte, x []float32) float32 {
	blocksPerRow := len(row) / Q6_KBlockBytes
	var sum float32
	for blk := 0; blk < blocksPerRow; blk++ {
		b := row[blk*Q6_KBlockBytes:]
		d := F16ToF32(binary.LittleEndian.Uint16(b[208:210]))
		ql, qh, sc := b[:128], b[128:192], b[192:208]
		xb := x[blk*Q6_KBlockValues:]
		for n := 0; n < Q6_KBlockValues; n += 128 {
			for l := 0; l < 32; l++ {
				is := l / 16
				q1 := (int(ql[l]&0x0F) | ((int(qh[l]>>0) & 3) << 4)) - 32
				q2 := (int(ql[l+32]&0x0F) | ((int(qh[l]>>2) & 3) << 4)) - 32
				q3 := (int(ql[l]>>4) | ((int(qh[l]>>4) & 3) << 4)) - 32
				q4 := (int(ql[l+32]>>4) | ((int(qh[l]>>6) & 3) << 4)) - 32
				sum += d * float32(int8(sc[is])) * float32(q1) * xb[n+l]
				sum += d * float32(int8(sc[is+2])) * float32(q2) * xb[n+l+32]
				sum += d * float32(int8(sc[is+4])) * float32(q3) * xb[n+l+64]
				sum += d * float32(int8(sc[is+6])) * float32(q4) * xb[n+l+96]
			}
			ql, qh, sc = ql[64:], qh[32:], sc[8:]
		}
	}
	return sum
}

func checkQ6KLayout(w []byte, x, dst []float32, rows, cols int) (rowBytes int, err error) {
	if rows <= 0 || cols <= 0 || cols%Q6_KBlockValues != 0 {
		return 0, fmt.Errorf("%w: rows %d, cols %d (cols must be a positive multiple of %d)", ErrLayout, rows, cols, Q6_KBlockValues)
	}
	rowBytes = cols / Q6_KBlockValues * Q6_KBlockBytes
	if len(w) != rows*rowBytes {
		return 0, fmt.Errorf("%w: weights %d bytes, want %d", ErrLayout, len(w), rows*rowBytes)
	}
	if len(x) != cols {
		return 0, fmt.Errorf("%w: x %d elements, want %d", ErrLayout, len(x), cols)
	}
	if len(dst) != rows {
		return 0, fmt.Errorf("%w: dst %d elements, want %d", ErrLayout, len(dst), rows)
	}
	return rowBytes, nil
}

// MatVecQ6_K is the fused weight-side kernel: dst[i] = dot(dequant(row i), x).
func MatVecQ6_K(dst []float32, w []byte, x []float32, rows, cols int) error {
	rowBytes, err := checkQ6KLayout(w, x, dst, rows, cols)
	if err != nil {
		return err
	}
	for i := 0; i < rows; i++ {
		dst[i] = dotQ6_KRow(w[i*rowBytes:(i+1)*rowBytes], x)
	}
	return nil
}

// MatVecQ6_KParallel splits output rows across workers; per-element sums
// are identical to MatVecQ6_K.
func MatVecQ6_KParallel(dst []float32, w []byte, x []float32, rows, cols, workers int) error {
	rowBytes, err := checkQ6KLayout(w, x, dst, rows, cols)
	if err != nil {
		return err
	}
	runRows(rows, rows*cols, workers, func(start, end int) {
		for i := start; i < end; i++ {
			dst[i] = dotQ6_KRow(w[i*rowBytes:(i+1)*rowBytes], x)
		}
	})
	return nil
}

func init() {
	if err := DefaultRegistry.Register(tensor.Q6_K, Codec{
		BlockValues: Q6_KBlockValues,
		BlockBytes:  Q6_KBlockBytes,
		Dequant:     DequantQ6_K,
	}); err != nil {
		panic(err)
	}
}
