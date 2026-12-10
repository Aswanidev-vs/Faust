package kern

import (
	"fmt"
	"math"
)

// dimsProduct rejects a malformed attrs pair before its product can wrap to a
// plausible slice length. Dims come from propagated shapes, so a wrap would
// mean a corrupted graph rather than ordinary bad input.
func dimsProduct(rows, cols int) (int, bool) {
	if rows < 0 || cols < 0 {
		return 0, false
	}
	if cols > 0 && rows > math.MaxInt/cols {
		return 0, false
	}
	return rows * cols, true
}

// ScalarMatVec is the float32 oracle for row-major matrix-vector products.
// Dimensions are carried in attrs so no layout is inferred on each call.
func ScalarMatVec(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("ScalarMatVec", "inputs", len(inputs), 2); err != nil {
		return err
	}
	wLen, ok := dimsProduct(attrs.Rows, attrs.Cols)
	if !ok {
		return fmt.Errorf("ScalarMatVec: dims %dx%d: %w", attrs.Rows, attrs.Cols, ErrShape)
	}
	if err := checkLen("ScalarMatVec", "weight", len(inputs[0]), wLen); err != nil {
		return err
	}
	if err := checkLen("ScalarMatVec", "x", len(inputs[1]), attrs.Cols); err != nil {
		return err
	}
	if err := checkLen("ScalarMatVec", "dst", len(dst), attrs.Rows); err != nil {
		return err
	}
	w, x := inputs[0], inputs[1]
	for i := 0; i < attrs.Rows; i++ {
		base := i * attrs.Cols
		var sum float32
		for j := 0; j < attrs.Cols; j++ {
			sum += w[base+j] * x[j]
		}
		dst[i] = sum
	}
	return nil
}

// ScalarMatMul is the float32 oracle for row-major matrix products.
func ScalarMatMul(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("ScalarMatMul", "inputs", len(inputs), 2); err != nil {
		return err
	}
	aLen, okA := dimsProduct(attrs.Rows, attrs.Cols)
	bLen, okB := dimsProduct(attrs.Cols, attrs.N)
	dLen, okD := dimsProduct(attrs.Rows, attrs.N)
	if !okA || !okB || !okD {
		return fmt.Errorf("ScalarMatMul: dims %dx%d by %dx%d: %w",
			attrs.Rows, attrs.Cols, attrs.Cols, attrs.N, ErrShape)
	}
	if err := checkLen("ScalarMatMul", "a", len(inputs[0]), aLen); err != nil {
		return err
	}
	if err := checkLen("ScalarMatMul", "b", len(inputs[1]), bLen); err != nil {
		return err
	}
	if err := checkLen("ScalarMatMul", "dst", len(dst), dLen); err != nil {
		return err
	}
	a, b := inputs[0], inputs[1]
	for i := 0; i < attrs.Rows; i++ {
		for j := 0; j < attrs.N; j++ {
			// A local accumulator avoids a zeroing pass: arena dst may hold
			// stale data from a previous graph run.
			var sum float32
			for k := 0; k < attrs.Cols; k++ {
				sum += a[i*attrs.Cols+k] * b[k*attrs.N+j]
			}
			dst[i*attrs.N+j] = sum
		}
	}
	return nil
}

// ScalarAdd is the float32 oracle for elementwise addition.
func ScalarAdd(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("ScalarAdd", "inputs", len(inputs), 2); err != nil {
		return err
	}
	if err := checkLen("ScalarAdd", "input 0", len(inputs[0]), len(dst)); err != nil {
		return err
	}
	if err := checkLen("ScalarAdd", "input 1", len(inputs[1]), len(dst)); err != nil {
		return err
	}
	for i := range dst {
		dst[i] = inputs[0][i] + inputs[1][i]
	}
	return nil
}

// ScalarMul is the float32 oracle for elementwise multiplication.
func ScalarMul(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("ScalarMul", "inputs", len(inputs), 2); err != nil {
		return err
	}
	if err := checkLen("ScalarMul", "input 0", len(inputs[0]), len(dst)); err != nil {
		return err
	}
	if err := checkLen("ScalarMul", "input 1", len(inputs[1]), len(dst)); err != nil {
		return err
	}
	for i := range dst {
		dst[i] = inputs[0][i] * inputs[1][i]
	}
	return nil
}

// ScalarRMSNorm is the float32 oracle for group-wise RMS normalization.
func ScalarRMSNorm(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("ScalarRMSNorm", "inputs", len(inputs), 2); err != nil {
		return err
	}
	if err := checkLen("ScalarRMSNorm", "x", len(inputs[0]), len(dst)); err != nil {
		return err
	}
	c := attrs.Cols
	if c == 0 {
		c = len(dst)
	}
	if err := checkLen("ScalarRMSNorm", "scale", len(inputs[1]), c); err != nil {
		return err
	}
	if len(dst) == 0 {
		return nil
	}
	if c <= 0 || len(dst)%c != 0 {
		return fmt.Errorf("ScalarRMSNorm: group width %d does not partition %d elements: %w",
			c, len(dst), ErrShape)
	}
	eps := attrs.Eps
	if eps == 0 {
		eps = DefaultEps
	}
	x, scale := inputs[0], inputs[1]
	for base := 0; base < len(dst); base += c {
		var ss float32
		for j := base; j < base+c; j++ {
			ss += x[j] * x[j]
		}
		rms := float32(math.Sqrt(float64(ss/float32(c) + eps)))
		for j := base; j < base+c; j++ {
			// scale holds one group's width, so index it relative to base.
			dst[j] = x[j] / rms * scale[j-base]
		}
	}
	return nil
}

// ScalarLayerNorm is the float32 oracle for group-wise layer normalization.
func ScalarLayerNorm(dst []float32, inputs [][]float32, attrs Attrs) error {
	if n := len(inputs); n != 2 && n != 3 {
		return fmt.Errorf("ScalarLayerNorm: inputs: %w: got %d, want 2 or 3", ErrShape, n)
	}
	if err := checkLen("ScalarLayerNorm", "x", len(inputs[0]), len(dst)); err != nil {
		return err
	}
	c := attrs.Cols
	if c == 0 {
		c = len(dst)
	}
	if err := checkLen("ScalarLayerNorm", "scale", len(inputs[1]), c); err != nil {
		return err
	}
	if len(inputs) == 3 {
		if err := checkLen("ScalarLayerNorm", "bias", len(inputs[2]), c); err != nil {
			return err
		}
	}
	if len(dst) == 0 {
		return nil
	}
	if c <= 0 || len(dst)%c != 0 {
		return fmt.Errorf("ScalarLayerNorm: group width %d does not partition %d elements: %w",
			c, len(dst), ErrShape)
	}
	eps := attrs.Eps
	if eps == 0 {
		eps = DefaultEps
	}
	x, scale := inputs[0], inputs[1]
	var bias []float32
	if len(inputs) == 3 {
		bias = inputs[2]
	}
	for base := 0; base < len(dst); base += c {
		var sum float32
		for j := base; j < base+c; j++ {
			sum += x[j]
		}
		mean := sum / float32(c)
		var ss float32
		for j := base; j < base+c; j++ {
			d := x[j] - mean
			ss += d * d
		}
		denom := float32(math.Sqrt(float64(ss/float32(c) + eps)))
		for j := base; j < base+c; j++ {
			v := (x[j] - mean) / denom * scale[j-base]
			if bias != nil {
				v += bias[j-base]
			}
			dst[j] = v
		}
	}
	return nil
}

// ScalarSoftmax is the float32 oracle for group-wise softmax.
func ScalarSoftmax(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("ScalarSoftmax", "inputs", len(inputs), 1); err != nil {
		return err
	}
	if err := checkLen("ScalarSoftmax", "x", len(inputs[0]), len(dst)); err != nil {
		return err
	}
	if attrs.Axis != -1 && attrs.Axis != 0 {
		return fmt.Errorf("ScalarSoftmax: axis %d: %w", attrs.Axis, ErrShape)
	}
	c := attrs.Cols
	if c == 0 {
		c = len(dst)
	}
	if len(dst) == 0 {
		return nil
	}
	if c <= 0 || len(dst)%c != 0 {
		return fmt.Errorf("ScalarSoftmax: group width %d does not partition %d elements: %w",
			c, len(dst), ErrShape)
	}
	x := inputs[0]
	for base := 0; base < len(dst); base += c {
		m := x[base]
		for j := base + 1; j < base+c; j++ {
			if x[j] > m {
				m = x[j]
			}
		}
		var sum float32
		for j := base; j < base+c; j++ {
			// Subtracting the max keeps exp in range; exp lands in dst so no
			// temporary group buffer is needed.
			e := float32(math.Exp(float64(x[j] - m)))
			dst[j] = e
			sum += e
		}
		for j := base; j < base+c; j++ {
			dst[j] /= sum
		}
	}
	return nil
}

// ScalarRoPE is the float32 oracle for interleaved GPT-NeoX rotary embedding.
func ScalarRoPE(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("ScalarRoPE", "inputs", len(inputs), 3); err != nil {
		return err
	}
	if err := checkLen("ScalarRoPE", "x", len(inputs[0]), len(dst)); err != nil {
		return err
	}
	if err := checkLen("ScalarRoPE", "cos", len(inputs[1]), len(dst)); err != nil {
		return err
	}
	if err := checkLen("ScalarRoPE", "sin", len(inputs[2]), len(dst)); err != nil {
		return err
	}
	if len(dst) < 2 || len(dst)%2 != 0 {
		return fmt.Errorf("ScalarRoPE: length %d must be even and >= 2: %w", len(dst), ErrShape)
	}
	x, cos, sin := inputs[0], inputs[1], inputs[2]
	for i := 0; i < len(dst); i += 2 {
		// A pair shares one angle, so only even cos/sin entries are read.
		dst[i] = x[i]*cos[i] - x[i+1]*sin[i]
		dst[i+1] = x[i+1]*cos[i] + x[i]*sin[i]
	}
	return nil
}

// ScalarSiLU is the float32 oracle for the sigmoid linear unit.
func ScalarSiLU(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("ScalarSiLU", "inputs", len(inputs), 1); err != nil {
		return err
	}
	if err := checkLen("ScalarSiLU", "x", len(inputs[0]), len(dst)); err != nil {
		return err
	}
	x := inputs[0]
	for i := range dst {
		dst[i] = x[i] / (1 + float32(math.Exp(float64(-x[i]))))
	}
	return nil
}

// ScalarRelu is the float32 oracle for rectified linear units.
func ScalarRelu(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("ScalarRelu", "inputs", len(inputs), 1); err != nil {
		return err
	}
	if err := checkLen("ScalarRelu", "x", len(inputs[0]), len(dst)); err != nil {
		return err
	}
	x := inputs[0]
	for i := range dst {
		if x[i] > 0 {
			dst[i] = x[i]
		} else {
			dst[i] = 0
		}
	}
	return nil
}

// ScalarGELU is the float32 oracle for the exact Gaussian-error GELU.
func ScalarGELU(dst []float32, inputs [][]float32, attrs Attrs) error {
	if err := checkLen("ScalarGELU", "inputs", len(inputs), 1); err != nil {
		return err
	}
	if err := checkLen("ScalarGELU", "x", len(inputs[0]), len(dst)); err != nil {
		return err
	}
	x := inputs[0]
	for i := range dst {
		// Erf gives the exact CDF; the tanh form would drift from the oracle.
		dst[i] = 0.5 * x[i] * (1 + float32(math.Erf(float64(x[i])/math.Sqrt2)))
	}
	return nil
}
