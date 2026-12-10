package kern_test

import (
	"math"
	"testing"

	"faust/internal/ir"
	"faust/internal/kern"
	"faust/internal/tensor"
	"gonum.org/v1/gonum/mat"
)

// dense32 lifts a row-major F32 buffer into a float64 Gonum matrix for oracle
// comparisons. Test-only: the engine never converts into float64 (ARCH §7).
func dense32(rows, cols int, x []float32) *mat.Dense {
	d := make([]float64, len(x))
	for i, v := range x {
		d[i] = float64(v)
	}
	return mat.NewDense(rows, cols, d)
}

func closeEnough(t *testing.T, what string, got, want float32, tol float32) {
	t.Helper()
	if diff := math.Abs(float64(got - want)); diff > float64(tol) {
		t.Errorf("%s = %g, want %g (diff %g > %g)", what, got, want, diff, tol)
	}
}

// TestGonumOracleMatMulSoftmax is the Phase 1 CPU-only graph demo: a hand-built
// IR graph is executed by kern.Executor and its MatMul result is checked
// against Gonum's dense multiply (ARCH §19 Phase 1 exit criteria).
func TestGonumOracleMatMulSoftmax(t *testing.T) {
	a := []float32{1, 2, 3, 4, 5, 6}
	b := []float32{7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "a", DT: tensor.F32, Shape: tensor.Shape{2, 3}},
			{Name: "b", DT: tensor.F32, Shape: tensor.Shape{3, 4}},
			{Name: "mm", DT: tensor.F32},
			{Name: "out", DT: tensor.F32},
		},
		Nodes: []ir.Node{
			{Op: ir.OpMatMul, Inputs: []int{0, 1}, Output: 2},
			{Op: ir.OpSoftmax, Inputs: []int{2}, Output: 3, Attrs: map[string]any{"axis": -1}},
		},
		Inputs:  []int{0, 1},
		Outputs: []int{2, 3}, // expose the intermediate so it can be compared.
	}
	ex, err := kern.New(g)
	if err != nil {
		t.Fatalf("New() = %v", err)
	}
	out, err := ex.Run([][]float32{a, b})
	if err != nil {
		t.Fatalf("Run() = %v", err)
	}

	// Oracle: Gonum float64 dense multiply, independent of the scalar kernel.
	var want mat.Dense
	want.Mul(dense32(2, 3, a), dense32(3, 4, b))
	if len(out) != 2 || len(out[0]) != 8 || len(out[1]) != 8 {
		t.Fatalf("output shapes = %d x %d, %d x %d; want 2 x 8", len(out), len(out[0]), len(out[1]), len(out[1]))
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 4; j++ {
			closeEnough(t, "MatMul", out[0][i*4+j], float32(want.At(i, j)), 5e-4)
		}
		// Oracle: numerically stable softmax over the row, in float64.
		row := make([]float64, 4)
		max := want.At(i, 0)
		for j := 1; j < 4; j++ {
			if v := want.At(i, j); v > max {
				max = v
			}
		}
		var sum float64
		for j := range row {
			row[j] = math.Exp(want.At(i, j) - max)
			sum += row[j]
		}
		for j := range row {
			closeEnough(t, "Softmax", out[1][i*4+j], float32(row[j]/sum), 5e-4)
		}
	}

	// Hot path: steady-state Run allocates nothing.
	inputs := [][]float32{a, b}
	if allocs := testing.AllocsPerRun(100, func() { _, _ = ex.Run(inputs) }); allocs != 0 {
		t.Errorf("Run allocs/op = %g, want 0", allocs)
	}
}

// TestGonumOracleMatVecActivations exercises the remaining scalar ops through
// the executor in one chain: MatVec → SiLU → GELU.
func TestGonumOracleMatVecActivations(t *testing.T) {
	w := []float32{0.5, -1, 2, 0.25, -0.5, 1.5}
	x := []float32{2, -3}
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "w", DT: tensor.F32, Shape: tensor.Shape{3, 2}},
			{Name: "x", DT: tensor.F32, Shape: tensor.Shape{2}},
			{Name: "mv", DT: tensor.F32},
			{Name: "silu", DT: tensor.F32},
			{Name: "out", DT: tensor.F32},
		},
		Nodes: []ir.Node{
			{Op: ir.OpMatVec, Inputs: []int{0, 1}, Output: 2},
			{Op: ir.OpSiLU, Inputs: []int{2}, Output: 3},
			{Op: ir.OpGELU, Inputs: []int{3}, Output: 4},
		},
		Inputs:  []int{0, 1},
		Outputs: []int{2, 4},
	}
	ex, err := kern.New(g)
	if err != nil {
		t.Fatalf("New() = %v", err)
	}
	out, err := ex.Run([][]float32{w, x})
	if err != nil {
		t.Fatalf("Run() = %v", err)
	}

	var mv mat.Dense
	mv.Mul(dense32(3, 2, w), dense32(2, 1, x))
	for i := 0; i < 3; i++ {
		wantMV := float32(mv.At(i, 0))
		closeEnough(t, "MatVec", out[0][i], wantMV, 5e-4)
		si := wantMV / (1 + float32(math.Exp(-float64(wantMV))))
		wantGELU := 0.5 * si * (1 + float32(math.Erf(float64(si)/math.Sqrt2)))
		closeEnough(t, "SiLU→GELU", out[1][i], wantGELU, 5e-4)
	}
}

// TestRegistryDefaults pins the registry contract: every Phase 1 op must have
// a CPU kernel, otherwise import must fail instead of panicking at runtime.
func TestRegistryDefaults(t *testing.T) {
	for _, op := range []ir.OpID{
		ir.OpMatVec, ir.OpMatMul, ir.OpAdd, ir.OpMul, ir.OpRMSNorm,
		ir.OpLayerNorm, ir.OpSoftmax, ir.OpRoPE, ir.OpSiLU, ir.OpGELU,
	} {
		if _, ok := kern.Lookup(op); !ok {
			t.Errorf("kernel for %s is not registered", op)
		}
	}
	if _, ok := kern.Lookup(ir.OpID("NoSuchOp")); ok {
		t.Error("unknown op unexpectedly registered")
	}
}
