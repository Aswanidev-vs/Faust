package quant

import (
	"encoding/binary"
	"math"
	"sync"
)

// Quantized activations, following llama.cpp's ggml vec_dot scheme: the
// float activation vector is quantized once per matvec into int8 blocks
// with a per-block float scale (Q8_0: 32 values/block; Q8_K: 256 values
// per superblock plus per-16-value sums), and every weight row then dots
// against those codes in integer arithmetic. Only the finished integer
// dot meets a float scale, so no weight is converted to float per
// element. The AVX2 kernels in internal/native implement the identical
// algorithm; these scalar versions are the oracle and the fallback on
// platforms without the native library.
//
// Quantizing activations is lossy by design (8 bits per value): results
// differ from dequantize-then-float-dot by roughly 1% relative, the same
// trade llama.cpp makes. Tests that compare against the float oracle use
// a tolerance derived from that bound, not exact equality.

type q8Block struct {
	d  float32
	qs [32]int8
}

type q8KBlock struct {
	d     float32
	qs    [256]int8
	bsums [16]int16 // bsums[t] = sum of qs[16t..16t+15]
}

var (
	q8Pool  = sync.Pool{New: func() any { s := make([]q8Block, 0); return &s }}
	q8KPool = sync.Pool{New: func() any { s := make([]q8KBlock, 0); return &s }}
)

// getQ8 returns a pooled scratch of at least n blocks (only the first n
// are used; the quantizer rewrites them fully).
func getQ8(n int) ([]q8Block, *[]q8Block) {
	p := q8Pool.Get().(*[]q8Block)
	if cap(*p) < n {
		*p = make([]q8Block, n)
	}
	return (*p)[:n], p
}

func putQ8(p *[]q8Block) { q8Pool.Put(p) }

func getQ8K(n int) ([]q8KBlock, *[]q8KBlock) {
	p := q8KPool.Get().(*[]q8KBlock)
	if cap(*p) < n {
		*p = make([]q8KBlock, n)
	}
	return (*p)[:n], p
}

func putQ8K(p *[]q8KBlock) { q8KPool.Put(p) }

// quantizeQ8_0 fills dst (len == len(x)/32) with Q8_0 blocks. Codes clamp
// to [-127,127] (never -128); a zero block gets d=0 and zero codes.
func quantizeQ8_0(x []float32, dst []q8Block) {
	for b := range dst {
		xb := x[b*32 : (b+1)*32]
		var max float32
		for _, v := range xb {
			if a := absF32(v); a > max {
				max = a
			}
		}
		blk := &dst[b]
		if !(max > 0) {
			blk.d = 0
			blk.qs = [32]int8{}
			continue
		}
		blk.d = max / 127
		inv := 1 / blk.d
		for j, v := range xb {
			blk.qs[j] = clampQ8(v * inv)
		}
	}
}

// quantizeQ8K fills dst (len == len(x)/256) with Q8_K blocks.
func quantizeQ8K(x []float32, dst []q8KBlock) {
	for b := range dst {
		xb := x[b*256 : (b+1)*256]
		var max float32
		for _, v := range xb {
			if a := absF32(v); a > max {
				max = a
			}
		}
		blk := &dst[b]
		if !(max > 0) {
			blk.d = 0
			blk.qs = [256]int8{}
			blk.bsums = [16]int16{}
			continue
		}
		blk.d = max / 127
		inv := 1 / blk.d
		var bs [16]int32
		for j, v := range xb {
			q := int32(clampQ8(v * inv))
			blk.qs[j] = int8(q)
			bs[j/16] += q
		}
		for t := range blk.bsums {
			blk.bsums[t] = int16(bs[t])
		}
	}
}

func absF32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

func clampQ8(v float32) int8 {
	q := int32(math.Round(float64(v)))
	if q > 127 {
		return 127
	}
	if q < -127 {
		return -127
	}
	return int8(q)
}

// dotQ4_0RowQ8 is one Q4_0 row against Q8_0 activations: per block an
// exact integer dot of (code-8) x act codes, scaled by dw*da in float.
func dotQ4_0RowQ8(row []byte, act []q8Block) float32 {
	var sum float32
	for blk := range act {
		b := row[blk*Q4_0BlockBytes:]
		d := F16ToF32(binary.LittleEndian.Uint16(b)) * act[blk].d
		qs := &act[blk].qs
		var s int32
		for j := 0; j < 16; j++ {
			q := b[2+j]
			s += (int32(q&0x0F) - 8) * int32(qs[j])
			s += (int32(q>>4) - 8) * int32(qs[j+16])
		}
		sum += d * float32(s)
	}
	return sum
}

// dotQ8_0RowQ8 is one Q8_0 row against Q8_0 activations.
func dotQ8_0RowQ8(row []byte, act []q8Block) float32 {
	var sum float32
	for blk := range act {
		b := row[blk*Q8_0BlockBytes:]
		d := F16ToF32(binary.LittleEndian.Uint16(b)) * act[blk].d
		qs := &act[blk].qs
		var s int32
		for j := 0; j < 32; j++ {
			s += int32(int8(b[2+j])) * int32(qs[j])
		}
		sum += d * float32(s)
	}
	return sum
}

// dotQ6_KRowQ8K is one Q6_K row against Q8_K activations. Codes are
// accumulated per 16-value sub-block in int32, the -32 bias is removed
// with the activation block sums (bsums), sub-block scales are applied
// in int64, and the super-block scales in float64.
func dotQ6_KRowQ8K(row []byte, act []q8KBlock) float32 {
	var sum float64
	for blk := range act {
		b := row[blk*Q6_KBlockBytes:]
		dw := float64(F16ToF32(binary.LittleEndian.Uint16(b[208:210])))
		ql, qh, sc := b[:128], b[128:192], b[192:208]
		a := &act[blk]
		var sub [16]int32
		for n := 0; n < Q6_KBlockValues; n += 128 {
			base := n / 16
			for l := 0; l < 32; l++ {
				is := l / 16
				c1 := int32(ql[l]&0x0F) | int32((qh[l]>>0)&3)<<4
				c2 := int32(ql[l+32]&0x0F) | int32((qh[l]>>2)&3)<<4
				c3 := int32(ql[l]>>4) | int32((qh[l]>>4)&3)<<4
				c4 := int32(ql[l+32]>>4) | int32((qh[l]>>6)&3)<<4
				sub[base+is] += c1 * int32(a.qs[n+l])
				sub[base+is+2] += c2 * int32(a.qs[n+l+32])
				sub[base+is+4] += c3 * int32(a.qs[n+l+64])
				sub[base+is+6] += c4 * int32(a.qs[n+l+96])
			}
			ql, qh = ql[64:], qh[32:]
		}
		var total int64
		for t := 0; t < 16; t++ {
			total += int64(int8(sc[t])) * (int64(sub[t]) - 32*int64(a.bsums[t]))
		}
		sum += dw * float64(a.d) * float64(total)
	}
	return float32(sum)
}
