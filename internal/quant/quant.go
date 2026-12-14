// Package quant owns GGML block layouts and the fused quantized kernels that
// consume them (ARCHITECTURE.md §7.3, §18). Fused kernels dot compressed
// weights directly against float activations and never materialize F32
// weights on the hot path; Dequant exists for export, debugging and upload
// paths only.
package quant

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sync"

	"faust/internal/native"
	"faust/internal/tensor"
)

// ErrLayout reports malformed block storage: a length that is not a whole
// number of blocks, or a column count the block size cannot tile.
var ErrLayout = errors.New("quant: bad block layout")

// Codec is one registered block type.
type Codec struct {
	BlockValues int // elements per block (32 for Q8_0)
	BlockBytes  int // stored bytes per block (34 for Q8_0)
	Dequant     func(dst []float32, src []byte) error
}

// Registry maps Faust dtypes to their block codecs. A dtype with no codec is
// an explicit import error, never a silent F32 fallback (ARCH §7.3).
type Registry struct {
	m map[tensor.DType]Codec
}

// NewRegistry returns an empty registry.
func NewRegistry() *Registry { return &Registry{m: make(map[tensor.DType]Codec)} }

// Register installs c for dt, rejecting zero block sizes and duplicates.
func (r *Registry) Register(dt tensor.DType, c Codec) error {
	if c.BlockValues <= 0 || c.BlockBytes <= 0 {
		return fmt.Errorf("quant: register %s: block must be positive, got %d values/%d bytes", dt, c.BlockValues, c.BlockBytes)
	}
	if c.Dequant == nil {
		return fmt.Errorf("quant: register %s: nil dequant", dt)
	}
	if _, dup := r.m[dt]; dup {
		return fmt.Errorf("quant: register %s: already registered", dt)
	}
	r.m[dt] = c
	return nil
}

// Lookup returns the codec for dt.
func (r *Registry) Lookup(dt tensor.DType) (Codec, bool) {
	c, ok := r.m[dt]
	return c, ok
}

// Q8_0 layout (llama.cpp ggml-common.h, R1 §3.1): 32 values in 34 bytes,
// d:f16 followed by 32 signed bytes.
const (
	Q8_0BlockValues = 32
	Q8_0BlockBytes  = 34
)

// F16ToF32 converts an IEEE half to float32 (exact, including subnormals and
// inf/NaN). The stdlib has no conversion, and a lookup table would be 64 KiB
// of cache pressure for one header field per block.
func F16ToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x03ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		e := uint32(127 - 15 + 1)
		for mant&0x0400 == 0 {
			mant <<= 1
			e--
		}
		mant &= 0x03ff
		return math.Float32frombits(sign | e<<23 | mant<<13)
	case 0x1f:
		return math.Float32frombits(sign | 0xff<<23 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}

// DequantQ8_0 expands blocks into dst. len(src) must be a whole number of
// blocks and len(dst) exactly BlockValues per block.
func DequantQ8_0(dst []float32, src []byte) error {
	if len(src)%Q8_0BlockBytes != 0 {
		return fmt.Errorf("%w: %d bytes is not a whole number of Q8_0 blocks (%d)", ErrLayout, len(src), Q8_0BlockBytes)
	}
	want := len(src) / Q8_0BlockBytes * Q8_0BlockValues
	if len(dst) != want {
		return fmt.Errorf("%w: dst %d elements, want %d", ErrLayout, len(dst), want)
	}
	for blk, off := 0, 0; off < len(src); blk, off = blk+1, off+Q8_0BlockBytes {
		b := src[off : off+Q8_0BlockBytes]
		d := F16ToF32(binary.LittleEndian.Uint16(b))
		out := dst[blk*Q8_0BlockValues:]
		for j := 0; j < Q8_0BlockValues; j++ {
			out[j] = d * float32(int8(b[2+j]))
		}
	}
	return nil
}

// MatVecQ8_0 is the fused weight-side kernel: dst[i] = dot(dequant(row i), x).
// w holds rows*cols weights (rows*cols/32 Q8_0 blocks), x is cols float32 and
// dst rows. cols must be a multiple of 32. Activations are quantized to Q8_0
// blocks once and dotted in integer arithmetic (see q8act.go); the AVX2
// native kernel is used when available.
func MatVecQ8_0(dst []float32, w []byte, x []float32, rows, cols int) error {
	if rows <= 0 || cols <= 0 || cols%Q8_0BlockValues != 0 {
		return fmt.Errorf("%w: rows %d, cols %d (cols must be a positive multiple of %d)", ErrLayout, rows, cols, Q8_0BlockValues)
	}
	blocksPerRow := cols / Q8_0BlockValues
	wantW := rows * blocksPerRow * Q8_0BlockBytes
	if len(w) != wantW {
		return fmt.Errorf("%w: weights %d bytes, want %d", ErrLayout, len(w), wantW)
	}
	if len(x) != cols {
		return fmt.Errorf("%w: x %d elements, want %d", ErrLayout, len(x), cols)
	}
	if len(dst) != rows {
		return fmt.Errorf("%w: dst %d elements, want %d", ErrLayout, len(dst), rows)
	}
	if native.Q8_0MatVec(dst, w, x, rows, cols) {
		return nil
	}
	rowBytes := blocksPerRow * Q8_0BlockBytes
	act, hold := getQ8(blocksPerRow)
	defer putQ8(hold)
	quantizeQ8_0(x, act)
	for i := 0; i < rows; i++ {
		dst[i] = dotQ8_0RowQ8(w[i*rowBytes:(i+1)*rowBytes], act)
	}
	return nil
}

// MatVecQ8_0Parallel splits output rows across workers; per-row results
// are identical to MatVecQ8_0.
func MatVecQ8_0Parallel(dst []float32, w []byte, x []float32, rows, cols, workers int) error {
	if rows <= 0 || cols <= 0 || cols%Q8_0BlockValues != 0 {
		return fmt.Errorf("%w: rows %d, cols %d (cols must be a positive multiple of %d)", ErrLayout, rows, cols, Q8_0BlockValues)
	}
	blocksPerRow := cols / Q8_0BlockValues
	wantW := rows * blocksPerRow * Q8_0BlockBytes
	if len(w) != wantW {
		return fmt.Errorf("%w: weights %d bytes, want %d", ErrLayout, len(w), wantW)
	}
	if len(x) != cols {
		return fmt.Errorf("%w: x %d elements, want %d", ErrLayout, len(x), cols)
	}
	if len(dst) != rows {
		return fmt.Errorf("%w: dst %d elements, want %d", ErrLayout, len(dst), rows)
	}
	rowBytes := blocksPerRow * Q8_0BlockBytes
	if native.Available() {
		runRows(rows, rows*cols, workers, func(start, end int) {
			if native.Q8_0MatVec(dst[start:end], w[start*rowBytes:end*rowBytes], x, end-start, cols) {
				return
			}
			// Unreachable with validated lengths; kept so a declined
			// chunk still produces its rows.
			act, hold := getQ8(blocksPerRow)
			defer putQ8(hold)
			quantizeQ8_0(x, act)
			for i := start; i < end; i++ {
				dst[i] = dotQ8_0RowQ8(w[i*rowBytes:(i+1)*rowBytes], act)
			}
		})
		return nil
	}
	act, hold := getQ8(blocksPerRow)
	defer putQ8(hold)
	quantizeQ8_0(x, act)
	runRows(rows, rows*cols, workers, func(start, end int) {
		for i := start; i < end; i++ {
			dst[i] = dotQ8_0RowQ8(w[i*rowBytes:(i+1)*rowBytes], act)
		}
	})
	return nil
}

// minParallelWork is the element count below which goroutine fan-out costs
// more than it saves (mirrors kern.parallelMinWork).
const minParallelWork = 1 << 18

// runRows calls fn over disjoint [start,end) row ranges, in parallel when
// totalWork is large enough. Ranges are written by one goroutine each.
func runRows(rows, totalWork, workers int, fn func(start, end int)) {
	if workers <= 1 || totalWork < minParallelWork || rows < workers {
		fn(0, rows)
		return
	}
	per := (rows + workers - 1) / workers
	var wg sync.WaitGroup
	for start := 0; start < rows; start += per {
		end := min(start+per, rows)
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			fn(start, end)
		}(start, end)
	}
	wg.Wait()
}

// DefaultRegistry is the process-wide codec table used by importers.
var DefaultRegistry = func() *Registry {
	r := NewRegistry()
	// Q8_0 is the only layout with a kernel in this phase; the others join
	// as their kernels land, and unregistered dtypes stay import errors.
	if err := r.Register(tensor.Q8_0, Codec{BlockValues: Q8_0BlockValues, BlockBytes: Q8_0BlockBytes, Dequant: DequantQ8_0}); err != nil {
		panic(err)
	}
	return r
}()
