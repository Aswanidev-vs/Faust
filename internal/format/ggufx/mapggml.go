package ggufx

import (
	"errors"
	"fmt"

	"faust/internal/tensor"
	"github.com/abrander/gguf"
)

// errUnsupportedGGML marks a GGML encoding Faust deliberately refuses. A
// model must never silently fall back to a different dtype: an unmapped type
// is an import error (ARCH §6.1, R3 §7.2).
var errUnsupportedGGML = errors.New("ggufx: unsupported GGML type")

// MapGGML maps a GGML tensor encoding to a Faust dtype and, for quantized
// encodings, its block metadata. Quant.BlockSize is the number of *values*
// per GGML block (gguf.GGML.BlockValues), not the block's byte size — the
// byte layout belongs to internal/quant (tensor.QuantInfo doc).
//
// Types whose ggml support was removed are rejected explicitly, as are
// valid-but-unmapped encodings (Faust has no F64 dtype and no IQ/TQ/MXFP4
// kernels yet). Unknown ids are rejected too.
func MapGGML(t gguf.GGML) (tensor.DType, *tensor.QuantInfo, error) {
	dt, quantized, err := mapGGMLDType(t)
	if err != nil {
		return 0, nil, err
	}
	if !quantized {
		return dt, nil, nil
	}

	block := t.BlockValues()
	if block <= 0 {
		// Defensive: every quantized type below has a size entry in the
		// pinned library, but never hand a zero block size to the kernels.
		return 0, nil, fmt.Errorf("%w: %s has no block size", errUnsupportedGGML, t)
	}
	return dt, &tensor.QuantInfo{Type: dt, BlockSize: block}, nil
}

func mapGGMLDType(t gguf.GGML) (tensor.DType, bool, error) {
	switch t {
	case gguf.GgmlF32:
		return tensor.F32, false, nil
	case gguf.GgmlF16:
		return tensor.F16, false, nil
	case gguf.GgmlBF16:
		return tensor.BF16, false, nil
	case gguf.GgmlI8:
		return tensor.I8, false, nil
	case gguf.GgmlI16:
		return tensor.I16, false, nil
	case gguf.GgmlI32:
		return tensor.I32, false, nil
	case gguf.GgmlI64:
		return tensor.I64, false, nil

	case gguf.GgmlQ8_0:
		return tensor.Q8_0, true, nil
	case gguf.GgmlQ4_0:
		return tensor.Q4_0, true, nil
	case gguf.GgmlQ4_1:
		return tensor.Q4_1, true, nil
	case gguf.GgmlQ5_0:
		return tensor.Q5_0, true, nil
	case gguf.GgmlQ5_1:
		return tensor.Q5_1, true, nil
	case gguf.GgmlQ4_K:
		return tensor.Q4_K, true, nil
	case gguf.GgmlQ5_K:
		return tensor.Q5_K, true, nil
	case gguf.GgmlQ6_K:
		return tensor.Q6_K, true, nil

	// ggml removed these encodings; accepting them would produce garbage
	// bytes that no Faust kernel can interpret. Say so explicitly.
	case gguf.GgmlQ4_2, gguf.GgmlQ4_3,
		gguf.GgmlQ4_0_4_4, gguf.GgmlQ4_0_4_8, gguf.GgmlQ4_0_8_8,
		gguf.GgmlIQ4_NL_4_4, gguf.GgmlIQ4_NL_4_8, gguf.GgmlIQ4_NL_8_8:
		return 0, false, fmt.Errorf("%w: %s (support removed from ggml)", errUnsupportedGGML, t)

	// Recognized by the library but unmapped by Faust: no dtype, no kernel,
	// or out of scope for Phase 2. Fail loudly instead of guessing.
	case gguf.GgmlF64, gguf.GgmlQ8_1, gguf.GgmlQ2_K, gguf.GgmlQ3_K,
		gguf.GgmlQ8_K, gguf.GgmlIQ2_XXS, gguf.GgmlIQ2_XS, gguf.GgmlIQ3_XXS,
		gguf.GgmlIQ1_S, gguf.GgmlIQ4_NL, gguf.GgmlIQ3_S, gguf.GgmlIQ2_S,
		gguf.GgmlIQ4_XS, gguf.GgmlIQ1_M, gguf.GgmlTQ1_0, gguf.GgmlTQ2_0,
		gguf.GgmlMXFP4, gguf.GgmlNVFP4, gguf.GgmlQ1_0, gguf.GgmlQ2_0:
		return 0, false, fmt.Errorf("%w: %s has no Faust dtype or kernel", errUnsupportedGGML, t)

	default:
		return 0, false, fmt.Errorf("%w: unknown GGML id %d", errUnsupportedGGML, int(t))
	}
}
