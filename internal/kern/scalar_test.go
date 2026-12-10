package kern

import (
	"errors"
	"math"
	"testing"
)

const tol = 2e-4

type goodCase struct {
	name   string
	dstLen int
	inputs [][]float32
	attrs  Attrs
	want   []float64
}

type badCase struct {
	name   string
	dstLen int
	inputs [][]float32
	attrs  Attrs
}

// checkGood seeds dst with stale data so a kernel that skips an output cannot
// pass by leaving a zero behind.
func checkGood(t *testing.T, fn KernelFunc, tc goodCase, oracle func([][]float32, Attrs) []float64) {
	t.Helper()
	dst := make([]float32, tc.dstLen)
	for i := range dst {
		dst[i] = -9
	}
	if err := fn(dst, tc.inputs, tc.attrs); err != nil {
		t.Fatalf("%s: err = %v, want nil", tc.name, err)
	}
	want := oracle(tc.inputs, tc.attrs)
	if len(dst) != len(want) {
		t.Fatalf("%s: len(dst) = %d, want %d", tc.name, len(dst), len(want))
	}
	for i := range want {
		if math.Abs(float64(dst[i])-want[i]) > tol {
			t.Errorf("%s: dst[%d] = %v, want %v (tol %v)", tc.name, i, dst[i], want[i], tol)
		}
	}
}

func checkBad(t *testing.T, fn KernelFunc, tc badCase) {
	t.Helper()
	dst := make([]float32, tc.dstLen)
	const sentinel = float32(7.5)
	for i := range dst {
		dst[i] = sentinel
	}
	err := fn(dst, tc.inputs, tc.attrs)
	if !errors.Is(err, ErrShape) {
		t.Fatalf("%s: err = %v, want ErrShape", tc.name, err)
	}
	for i := range dst {
		if dst[i] != sentinel {
			t.Fatalf("%s: dst[%d] = %v, want untouched %v", tc.name, i, dst[i], sentinel)
		}
	}
}

func assertNoAllocs(t *testing.T, name string, fn func()) {
	t.Helper()
	fn()
	if n := testing.AllocsPerRun(100, fn); n != 0 {
		t.Fatalf("%s: AllocsPerRun = %v, want 0", name, n)
	}
}

// The oracles below use float64 accumulation and are deliberately independent
// of the float32 kernels they check.

func oracleMatVec(in [][]float32, a Attrs) []float64 {
	out := make([]float64, a.Rows)
	for i := 0; i < a.Rows; i++ {
		sum := 0.0
		for j := 0; j < a.Cols; j++ {
			sum += float64(in[0][i*a.Cols+j]) * float64(in[1][j])
		}
		out[i] = sum
	}
	return out
}

func oracleMatMul(in [][]float32, a Attrs) []float64 {
	out := make([]float64, a.Rows*a.N)
	for i := 0; i < a.Rows; i++ {
		for j := 0; j < a.N; j++ {
			sum := 0.0
			for k := 0; k < a.Cols; k++ {
				sum += float64(in[0][i*a.Cols+k]) * float64(in[1][k*a.N+j])
			}
			out[i*a.N+j] = sum
		}
	}
	return out
}

func oracleAdd(in [][]float32, a Attrs) []float64 {
	out := make([]float64, len(in[0]))
	for i := range out {
		out[i] = float64(in[0][i]) + float64(in[1][i])
	}
	return out
}

func oracleMul(in [][]float32, a Attrs) []float64 {
	out := make([]float64, len(in[0]))
	for i := range out {
		out[i] = float64(in[0][i]) * float64(in[1][i])
	}
	return out
}

func oracleRMSNorm(in [][]float32, a Attrs) []float64 {
	c := a.Cols
	if c == 0 {
		c = len(in[0])
	}
	out := make([]float64, len(in[0]))
	if c <= 0 {
		return out
	}
	eps := float64(a.Eps)
	if eps == 0 {
		eps = 1e-5
	}
	for base := 0; base < len(out); base += c {
		ss := 0.0
		for j := base; j < base+c; j++ {
			ss += float64(in[0][j]) * float64(in[0][j])
		}
		rms := math.Sqrt(ss/float64(c) + eps)
		for j := base; j < base+c; j++ {
			out[j] = float64(in[0][j]) / rms * float64(in[1][j-base])
		}
	}
	return out
}

func oracleLayerNorm(in [][]float32, a Attrs) []float64 {
	c := a.Cols
	if c == 0 {
		c = len(in[0])
	}
	out := make([]float64, len(in[0]))
	if c <= 0 {
		return out
	}
	eps := float64(a.Eps)
	if eps == 0 {
		eps = 1e-5
	}
	for base := 0; base < len(out); base += c {
		sum := 0.0
		for j := base; j < base+c; j++ {
			sum += float64(in[0][j])
		}
		mean := sum / float64(c)
		ss := 0.0
		for j := base; j < base+c; j++ {
			d := float64(in[0][j]) - mean
			ss += d * d
		}
		denom := math.Sqrt(ss/float64(c) + eps)
		for j := base; j < base+c; j++ {
			v := (float64(in[0][j]) - mean) / denom * float64(in[1][j-base])
			if len(in) == 3 {
				v += float64(in[2][j-base])
			}
			out[j] = v
		}
	}
	return out
}

func oracleSoftmax(in [][]float32, a Attrs) []float64 {
	c := a.Cols
	if c == 0 {
		c = len(in[0])
	}
	out := make([]float64, len(in[0]))
	if c <= 0 {
		return out
	}
	for base := 0; base < len(out); base += c {
		m := in[0][base]
		for j := base + 1; j < base+c; j++ {
			if in[0][j] > m {
				m = in[0][j]
			}
		}
		sum := 0.0
		for j := base; j < base+c; j++ {
			sum += math.Exp(float64(in[0][j]) - float64(m))
		}
		for j := base; j < base+c; j++ {
			out[j] = math.Exp(float64(in[0][j])-float64(m)) / sum
		}
	}
	return out
}

func oracleRoPE(in [][]float32, a Attrs) []float64 {
	out := make([]float64, len(in[0]))
	for i := 0; i+1 < len(out); i += 2 {
		out[i] = float64(in[0][i])*float64(in[1][i]) - float64(in[0][i+1])*float64(in[2][i])
		out[i+1] = float64(in[0][i+1])*float64(in[1][i]) + float64(in[0][i])*float64(in[2][i])
	}
	return out
}

func oracleSiLU(in [][]float32, a Attrs) []float64 {
	out := make([]float64, len(in[0]))
	for i, v := range in[0] {
		out[i] = float64(v) / (1 + math.Exp(-float64(v)))
	}
	return out
}

func oracleGELU(in [][]float32, a Attrs) []float64 {
	out := make([]float64, len(in[0]))
	for i, v := range in[0] {
		out[i] = 0.5 * float64(v) * (1 + math.Erf(float64(v)/math.Sqrt2))
	}
	return out
}

func TestScalarMatVec(t *testing.T) {
	cases := []goodCase{
		{"normal", 2, [][]float32{{1, 2, 3, 4, 5, 6}, {1, 2, 3}}, Attrs{Rows: 2, Cols: 3}, nil},
		{"single element", 1, [][]float32{{3}, {4}}, Attrs{Rows: 1, Cols: 1}, nil},
		{"zero rows", 0, [][]float32{{}, {1, 2, 3}}, Attrs{Rows: 0, Cols: 3}, nil},
		{"zero cols", 2, [][]float32{{}, {}}, Attrs{Rows: 2, Cols: 0}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { checkGood(t, ScalarMatVec, tc, oracleMatVec) })
	}
	bads := []badCase{
		{"nil inputs", 2, nil, Attrs{Rows: 2, Cols: 3}},
		{"one input", 2, [][]float32{{1, 2, 3, 4, 5, 6}}, Attrs{Rows: 2, Cols: 3}},
		{"weight short", 2, [][]float32{{1, 2, 3, 4, 5}, {1, 2, 3}}, Attrs{Rows: 2, Cols: 3}},
		{"x short", 2, [][]float32{{1, 2, 3, 4, 5, 6}, {1, 2}}, Attrs{Rows: 2, Cols: 3}},
		{"dst short", 1, [][]float32{{1, 2, 3, 4, 5, 6}, {1, 2, 3}}, Attrs{Rows: 2, Cols: 3}},
		{"negative cols", 2, [][]float32{{1, 2}, {1, 2}}, Attrs{Rows: 2, Cols: -1}},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) { checkBad(t, ScalarMatVec, tc) })
	}
	inputs := [][]float32{{1, 2, 3, 4, 5, 6}, {1, 2, 3}}
	attrs := Attrs{Rows: 2, Cols: 3}
	dst := make([]float32, 2)
	assertNoAllocs(t, "ScalarMatVec", func() { _ = ScalarMatVec(dst, inputs, attrs) })
}

func TestScalarMatMul(t *testing.T) {
	cases := []goodCase{
		{"normal", 4, [][]float32{{1, 2, 3, 4, 5, 6}, {7, 8, 9, 10, 11, 12}}, Attrs{Rows: 2, Cols: 3, N: 2}, nil},
		{"single element", 1, [][]float32{{2}, {3}}, Attrs{Rows: 1, Cols: 1, N: 1}, nil},
		{"zero inner", 4, [][]float32{{}, {}}, Attrs{Rows: 2, Cols: 0, N: 2}, nil},
		{"zero rows", 0, [][]float32{{}, {1, 2, 3, 4}}, Attrs{Rows: 0, Cols: 2, N: 2}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { checkGood(t, ScalarMatMul, tc, oracleMatMul) })
	}
	bads := []badCase{
		{"nil inputs", 4, nil, Attrs{Rows: 2, Cols: 3, N: 2}},
		{"one input", 4, [][]float32{{1, 2, 3, 4, 5, 6}}, Attrs{Rows: 2, Cols: 3, N: 2}},
		{"a short", 4, [][]float32{{1, 2, 3, 4, 5}, {7, 8, 9, 10, 11, 12}}, Attrs{Rows: 2, Cols: 3, N: 2}},
		{"b short", 4, [][]float32{{1, 2, 3, 4, 5, 6}, {7, 8, 9, 10, 11}}, Attrs{Rows: 2, Cols: 3, N: 2}},
		{"dst short", 3, [][]float32{{1, 2, 3, 4, 5, 6}, {7, 8, 9, 10, 11, 12}}, Attrs{Rows: 2, Cols: 3, N: 2}},
		{"overflow dims", 4, [][]float32{{}, {}}, Attrs{Rows: math.MaxInt, Cols: 2, N: 2}},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) { checkBad(t, ScalarMatMul, tc) })
	}
	inputs := [][]float32{{1, 2, 3, 4, 5, 6}, {7, 8, 9, 10, 11, 12}}
	attrs := Attrs{Rows: 2, Cols: 3, N: 2}
	dst := make([]float32, 4)
	assertNoAllocs(t, "ScalarMatMul", func() { _ = ScalarMatMul(dst, inputs, attrs) })
}

func TestScalarAdd(t *testing.T) {
	cases := []goodCase{
		{"normal", 3, [][]float32{{1, -2, 3}, {4, 5, -6}}, Attrs{}, nil},
		{"single element", 1, [][]float32{{2}, {3}}, Attrs{}, nil},
		{"empty", 0, [][]float32{{}, {}}, Attrs{}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { checkGood(t, ScalarAdd, tc, oracleAdd) })
	}
	bads := []badCase{
		{"nil inputs", 3, nil, Attrs{}},
		{"one input", 3, [][]float32{{1, 2, 3}}, Attrs{}},
		{"input 0 short", 3, [][]float32{{1, 2}, {1, 2, 3}}, Attrs{}},
		{"input 1 short", 3, [][]float32{{1, 2, 3}, {1, 2}}, Attrs{}},
		{"dst short", 2, [][]float32{{1, 2, 3}, {1, 2, 3}}, Attrs{}},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) { checkBad(t, ScalarAdd, tc) })
	}
	inputs := [][]float32{{1, -2, 3}, {4, 5, -6}}
	dst := make([]float32, 3)
	assertNoAllocs(t, "ScalarAdd", func() { _ = ScalarAdd(dst, inputs, Attrs{}) })
}

func TestScalarMul(t *testing.T) {
	cases := []goodCase{
		{"normal", 3, [][]float32{{1, -2, 3}, {4, 5, -6}}, Attrs{}, nil},
		{"single element", 1, [][]float32{{2}, {3}}, Attrs{}, nil},
		{"empty", 0, [][]float32{{}, {}}, Attrs{}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { checkGood(t, ScalarMul, tc, oracleMul) })
	}
	bads := []badCase{
		{"nil inputs", 3, nil, Attrs{}},
		{"one input", 3, [][]float32{{1, 2, 3}}, Attrs{}},
		{"input 0 short", 3, [][]float32{{1, 2}, {1, 2, 3}}, Attrs{}},
		{"input 1 short", 3, [][]float32{{1, 2, 3}, {1, 2}}, Attrs{}},
		{"dst short", 2, [][]float32{{1, 2, 3}, {1, 2, 3}}, Attrs{}},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) { checkBad(t, ScalarMul, tc) })
	}
	inputs := [][]float32{{1, -2, 3}, {4, 5, -6}}
	dst := make([]float32, 3)
	assertNoAllocs(t, "ScalarMul", func() { _ = ScalarMul(dst, inputs, Attrs{}) })
}

func TestScalarRMSNorm(t *testing.T) {
	cases := []goodCase{
		{"whole vector", 2, [][]float32{{3, 4}, {0.5, 0.25}}, Attrs{}, nil},
		{"grouped", 4, [][]float32{{1, 2, 3, 4}, {1, 2}}, Attrs{Cols: 2, Eps: 0.25}, nil},
		{"single element", 1, [][]float32{{5}, {2}}, Attrs{Eps: 1}, nil},
		{"empty", 0, [][]float32{{}, {}}, Attrs{}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { checkGood(t, ScalarRMSNorm, tc, oracleRMSNorm) })
	}
	bads := []badCase{
		{"nil inputs", 2, nil, Attrs{}},
		{"one input", 2, [][]float32{{1, 2}}, Attrs{}},
		{"x short", 4, [][]float32{{1, 2, 3}, {1, 2}}, Attrs{Cols: 2}},
		{"scale short", 4, [][]float32{{1, 2, 3, 4}, {1}}, Attrs{Cols: 2}},
		{"non divisible", 5, [][]float32{{1, 2, 3, 4, 5}, {1, 2}}, Attrs{Cols: 2}},
		{"negative cols", 4, [][]float32{{1, 2, 3, 4}, {1, 2, 3, 4}}, Attrs{Cols: -1}},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) { checkBad(t, ScalarRMSNorm, tc) })
	}
	inputs := [][]float32{{1, 2, 3, 4}, {1, 2}}
	attrs := Attrs{Cols: 2, Eps: 0.25}
	dst := make([]float32, 4)
	assertNoAllocs(t, "ScalarRMSNorm", func() { _ = ScalarRMSNorm(dst, inputs, attrs) })
}

func TestScalarLayerNorm(t *testing.T) {
	cases := []goodCase{
		{"whole vector", 2, [][]float32{{1, 3}, {2, 0.5}}, Attrs{}, nil},
		{"grouped with bias", 4, [][]float32{{1, 2, 3, 4}, {1, 2}, {0.1, -0.1}}, Attrs{Cols: 2, Eps: 0.25}, nil},
		{"single element", 1, [][]float32{{7}, {3}}, Attrs{Eps: 1}, nil},
		{"empty", 0, [][]float32{{}, {}}, Attrs{}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { checkGood(t, ScalarLayerNorm, tc, oracleLayerNorm) })
	}
	bads := []badCase{
		{"nil inputs", 2, nil, Attrs{}},
		{"one input", 2, [][]float32{{1, 2}}, Attrs{}},
		{"four inputs", 2, [][]float32{{1, 2}, {1, 1}, {0, 0}, {0, 0}}, Attrs{}},
		{"x short", 4, [][]float32{{1, 2, 3}, {1, 2}}, Attrs{Cols: 2}},
		{"scale short", 4, [][]float32{{1, 2, 3, 4}, {1}}, Attrs{Cols: 2}},
		{"bias short", 4, [][]float32{{1, 2, 3, 4}, {1, 2}, {0}}, Attrs{Cols: 2}},
		{"non divisible", 5, [][]float32{{1, 2, 3, 4, 5}, {1, 2}}, Attrs{Cols: 2}},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) { checkBad(t, ScalarLayerNorm, tc) })
	}
	inputs := [][]float32{{1, 2, 3, 4}, {1, 2}, {0.1, -0.1}}
	attrs := Attrs{Cols: 2, Eps: 0.25}
	dst := make([]float32, 4)
	assertNoAllocs(t, "ScalarLayerNorm", func() { _ = ScalarLayerNorm(dst, inputs, attrs) })
}

func TestScalarSoftmax(t *testing.T) {
	cases := []goodCase{
		{"whole vector", 3, [][]float32{{1, 2, 3}}, Attrs{Axis: -1}, nil},
		{"grouped", 4, [][]float32{{1, 2, 3, 4}}, Attrs{Cols: 2, Axis: 0}, nil},
		{"single element", 1, [][]float32{{5}}, Attrs{Axis: -1}, nil},
		{"empty", 0, [][]float32{{}}, Attrs{Axis: -1}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { checkGood(t, ScalarSoftmax, tc, oracleSoftmax) })
	}
	bads := []badCase{
		{"nil inputs", 3, nil, Attrs{Axis: -1}},
		{"two inputs", 3, [][]float32{{1, 2, 3}, {1, 2, 3}}, Attrs{Axis: -1}},
		{"x short", 3, [][]float32{{1, 2}}, Attrs{Axis: -1}},
		{"non divisible", 5, [][]float32{{1, 2, 3, 4, 5}}, Attrs{Cols: 2, Axis: -1}},
		{"bad axis", 3, [][]float32{{1, 2, 3}}, Attrs{Axis: 1}},
		{"negative cols", 4, [][]float32{{1, 2, 3, 4}}, Attrs{Cols: -1, Axis: -1}},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) { checkBad(t, ScalarSoftmax, tc) })
	}
	inputs := [][]float32{{1, 2, 3, 4}}
	attrs := Attrs{Cols: 2, Axis: -1}
	dst := make([]float32, 4)
	assertNoAllocs(t, "ScalarSoftmax", func() { _ = ScalarSoftmax(dst, inputs, attrs) })
}

func TestScalarRoPE(t *testing.T) {
	cases := []goodCase{
		{"normal", 4, [][]float32{{1, 2, 3, 4}, {0.6, 0, 0.6, 0}, {0.8, 0, 0.8, 0}}, Attrs{}, nil},
		{"single pair", 2, [][]float32{{1, 2}, {0.6, 0}, {0.8, 0}}, Attrs{}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { checkGood(t, ScalarRoPE, tc, oracleRoPE) })
	}
	bads := []badCase{
		{"nil inputs", 2, nil, Attrs{}},
		{"two inputs", 2, [][]float32{{1, 2}, {0.6, 0}}, Attrs{}},
		{"x short", 3, [][]float32{{1, 2}, {0.6, 0, 0.6}, {0.8, 0, 0.8}}, Attrs{}},
		{"cos short", 2, [][]float32{{1, 2}, {0.6}, {0.8, 0}}, Attrs{}},
		{"sin short", 2, [][]float32{{1, 2}, {0.6, 0}, {0.8}}, Attrs{}},
		{"odd length", 3, [][]float32{{1, 2, 3}, {0.6, 0, 0.6}, {0.8, 0, 0.8}}, Attrs{}},
		{"empty", 0, [][]float32{{}, {}, {}}, Attrs{}},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) { checkBad(t, ScalarRoPE, tc) })
	}
	inputs := [][]float32{{1, 2, 3, 4}, {0.6, 0, 0.6, 0}, {0.8, 0, 0.8, 0}}
	dst := make([]float32, 4)
	assertNoAllocs(t, "ScalarRoPE", func() { _ = ScalarRoPE(dst, inputs, Attrs{}) })
}

func TestScalarSiLU(t *testing.T) {
	cases := []goodCase{
		{"normal", 4, [][]float32{{0, 1, -1, 2}}, Attrs{}, nil},
		{"single element", 1, [][]float32{{3}}, Attrs{}, nil},
		{"empty", 0, [][]float32{{}}, Attrs{}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { checkGood(t, ScalarSiLU, tc, oracleSiLU) })
	}
	bads := []badCase{
		{"nil inputs", 4, nil, Attrs{}},
		{"two inputs", 4, [][]float32{{0, 1, -1, 2}, {0, 1, -1, 2}}, Attrs{}},
		{"x short", 4, [][]float32{{0, 1, -1}}, Attrs{}},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) { checkBad(t, ScalarSiLU, tc) })
	}
	inputs := [][]float32{{0, 1, -1, 2}}
	dst := make([]float32, 4)
	assertNoAllocs(t, "ScalarSiLU", func() { _ = ScalarSiLU(dst, inputs, Attrs{}) })
}

func TestScalarGELU(t *testing.T) {
	cases := []goodCase{
		{"normal", 4, [][]float32{{0, 1, -1, 2}}, Attrs{}, nil},
		{"single element", 1, [][]float32{{3}}, Attrs{}, nil},
		{"empty", 0, [][]float32{{}}, Attrs{}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { checkGood(t, ScalarGELU, tc, oracleGELU) })
	}
	bads := []badCase{
		{"nil inputs", 4, nil, Attrs{}},
		{"two inputs", 4, [][]float32{{0, 1, -1, 2}, {0, 1, -1, 2}}, Attrs{}},
		{"x short", 4, [][]float32{{0, 1, -1}}, Attrs{}},
	}
	for _, tc := range bads {
		t.Run(tc.name, func(t *testing.T) { checkBad(t, ScalarGELU, tc) })
	}
	inputs := [][]float32{{0, 1, -1, 2}}
	dst := make([]float32, 4)
	assertNoAllocs(t, "ScalarGELU", func() { _ = ScalarGELU(dst, inputs, Attrs{}) })
}

func TestScalarRelu(t *testing.T) {
	dst := []float32{9, 9, 9, 9, 9}
	in := []float32{-2, 0, 3.5, -0, 7}
	if err := ScalarRelu(dst, [][]float32{in}, Attrs{}); err != nil {
		t.Fatal(err)
	}
	want := []float32{0, 0, 3.5, 0, 7}
	for i := range want {
		if dst[i] != want[i] {
			t.Fatalf("dst[%d] = %g, want %g", i, dst[i], want[i])
		}
	}
	if err := ScalarRelu(dst, nil, Attrs{}); !errors.Is(err, ErrShape) {
		t.Fatalf("nil inputs err = %v, want ErrShape", err)
	}
}
