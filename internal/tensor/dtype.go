// Package tensor defines Faust's shared tensor metadata: element dtypes
// (including GGML quantized block types), shapes with overflow-checked
// element counts, and a bounds-validated Tensor view (ARCHITECTURE.md §5.1).
//
// A Tensor is a view, not an owner: Data is a slice into an mmap region or
// arena slab whose lifetime is managed elsewhere (§8). This package sits on
// the memory boundary but deliberately does not use unsafe (docs/contract.md
// §3 rule 4): F32s copies through encoding/binary, and hot kernels receive
// []float32 arena slices directly instead.
package tensor

import "strconv"

// DType is a tensor element type. Values are stable and ordered: the
// non-quantized types first, then the GGML quantized block types.
type DType uint8

const (
	F32 DType = iota
	F16
	BF16
	I8
	I16
	I32
	I64
	U8
	U16
	U32
	U64
	Bool
	// Quantized weight dtypes carry GGML block identity (ARCH §5.1, R1 §3.1
	// layouts). Their block byte layout belongs to the quant registry
	// (internal/quant), not to this package.
	Q8_0
	Q4_0
	Q4_1
	Q5_0
	Q5_1
	Q4_K
	Q5_K
	Q6_K
)

var dtypeNames = [...]string{
	F32:  "F32",
	F16:  "F16",
	BF16: "BF16",
	I8:   "I8",
	I16:  "I16",
	I32:  "I32",
	I64:  "I64",
	U8:   "U8",
	U16:  "U16",
	U32:  "U32",
	U64:  "U64",
	Bool: "Bool",
	Q8_0: "Q8_0",
	Q4_0: "Q4_0",
	Q4_1: "Q4_1",
	Q5_0: "Q5_0",
	Q5_1: "Q5_1",
	Q4_K: "Q4_K",
	Q5_K: "Q5_K",
	Q6_K: "Q6_K",
}

// valid reports whether d is a known dtype. Out-of-range values decode to
// Size 0 like quantized types, so callers on a boundary check validity first.
func (d DType) valid() bool { return int(d) < len(dtypeNames) }

// Size returns the element size in bytes. Quantized block dtypes return 0:
// their storage is a sequence of GGML blocks whose byte layout is owned by
// the quant registry. Unknown dtypes also return 0.
func (d DType) Size() int {
	switch d {
	case F32:
		return 4
	case F16, BF16:
		return 2
	case I8, U8, Bool:
		return 1
	case I16, U16:
		return 2
	case I32, U32:
		return 4
	case I64, U64:
		return 8
	}
	return 0
}

// String returns the dtype's name, or "DType(n)" for an unknown value.
func (d DType) String() string {
	if d.valid() {
		return dtypeNames[d]
	}
	return "DType(" + strconv.Itoa(int(d)) + ")"
}
