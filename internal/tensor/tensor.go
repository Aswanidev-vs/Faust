package tensor

import (
	"encoding/binary"
	"fmt"
	"math"
)

// QuantInfo describes a quantized tensor's GGML block layout.
//
// BlockSize is the number of elements encoded by one block (the GGML block
// field k: 32 for Q8_0/Q4_0/Q4_1/Q5_0/Q5_1, 256 for the K-quants). It is not
// the block's byte size: the byte layout per block belongs to the quant
// registry (internal/quant), which pairs a DType with its dequant kernel.
type QuantInfo struct {
	Type      DType
	BlockSize int
}

// Tensor is a typed multidimensional view over borrowed bytes.
//
// Stride nil means contiguous row-major (the fast path everywhere). Stride
// non-nil must still be row-major contiguous in Phase 1: strided views exist
// for ONNX imports later, and the planner materializes a contiguous copy
// explicitly (ARCH §5.1) rather than a kernel handling arbitrary strides.
type Tensor struct {
	DT     DType
	Shape  Shape
	Stride []int64
	Data   []byte
	Quant  *QuantInfo
	Name   string
}

// Contiguous reports whether the tensor's layout is row-major contiguous:
// Stride is nil/empty, or exactly the row-major strides implied by Shape.
// Symbolic dims are never contiguous.
func (t *Tensor) Contiguous() bool {
	if len(t.Stride) == 0 {
		return true
	}
	if len(t.Stride) != len(t.Shape) {
		return false
	}
	want := int64(1)
	for i := len(t.Shape) - 1; i >= 0; i-- {
		d := t.Shape[i]
		if d < 0 || t.Stride[i] != want {
			return false
		}
		if d != 0 && want > math.MaxInt64/d {
			return false
		}
		want *= d
	}
	return true
}

// Validate checks the tensor's metadata against its backing bytes.
//
// For fixed-size dtypes it requires len(Data) == Numel*Size, with the byte
// count overflow-checked. For quantized dtypes it requires Quant with a
// positive BlockSize, non-empty storage, and an element count that is a whole
// number of blocks. Stride must be nil or row-major contiguous. Symbolic
// shapes fail: a symbolic dim has no element count until planning.
func (t *Tensor) Validate() error {
	if !t.DT.valid() {
		return fmt.Errorf("tensor %q: unknown dtype %d", t.Name, uint8(t.DT))
	}
	numel, err := t.Shape.Numel()
	if err != nil {
		return fmt.Errorf("tensor %q: shape %v: %w", t.Name, []int64(t.Shape), err)
	}
	if size := t.DT.Size(); size > 0 {
		if numel > math.MaxInt64/int64(size) {
			return fmt.Errorf("tensor %q: byte size overflows int64: %w", t.Name, ErrOverflow)
		}
		want := numel * int64(size)
		if int64(len(t.Data)) != want {
			return fmt.Errorf("tensor %q: data length %d != numel(%d)*size(%d) = %d",
				t.Name, len(t.Data), numel, size, want)
		}
	} else {
		if t.Quant == nil {
			return fmt.Errorf("tensor %q: quantized dtype %s requires Quant info", t.Name, t.DT)
		}
		if t.Quant.BlockSize <= 0 {
			return fmt.Errorf("tensor %q: quant block size %d must be > 0", t.Name, t.Quant.BlockSize)
		}
		if len(t.Data) == 0 {
			return fmt.Errorf("tensor %q: quantized tensor has no data", t.Name)
		}
		if numel%int64(t.Quant.BlockSize) != 0 {
			return fmt.Errorf("tensor %q: element count %d is not a whole number of blocks of %d",
				t.Name, numel, t.Quant.BlockSize)
		}
	}
	if t.Stride != nil {
		if len(t.Stride) != len(t.Shape) {
			return fmt.Errorf("tensor %q: stride rank %d != shape rank %d", t.Name, len(t.Stride), len(t.Shape))
		}
		if !t.Contiguous() {
			return fmt.Errorf("tensor %q: stride %v is not row-major contiguous for shape %v",
				t.Name, t.Stride, []int64(t.Shape))
		}
	}
	return nil
}

// F32s returns the tensor's elements as a new []float32.
//
// Phase 1: this is a copying decode through encoding/binary (little-endian
// host assumption), not a reinterpret of the backing memory. package tensor is
// on the memory boundary but stays free of unsafe by contract (docs/contract.md
// §3 rule 4); hot kernels receive []float32 arena slices directly and never
// call F32s. It requires DT == F32 and a data length that is a multiple of 4.
func (t *Tensor) F32s() ([]float32, error) {
	if t.DT != F32 {
		return nil, fmt.Errorf("tensor %q: F32s requires dtype F32, got %s", t.Name, t.DT)
	}
	if len(t.Data)%4 != 0 {
		return nil, fmt.Errorf("tensor %q: F32 data length %d is not a multiple of 4", t.Name, len(t.Data))
	}
	out := make([]float32, len(t.Data)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(t.Data[i*4:]))
	}
	return out, nil
}
