package kern

import (
	"errors"
	"math"
	"strings"
	"testing"

	"faust/internal/ir"
	"faust/internal/tensor"
)

func f32v(name string, shape tensor.Shape) ir.Value {
	return ir.Value{Name: name, DT: tensor.F32, Shape: shape}
}

func checkF32(t *testing.T, what string, got, want float32) {
	t.Helper()
	if d := math.Abs(float64(got) - float64(want)); d > 2e-5 {
		t.Errorf("%s = %v, want %v (diff %g)", what, got, want, d)
	}
}

func TestExecutorMatVecSiLUSoftmax(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			f32v("w", tensor.Shape{2, 3}),
			f32v("x", tensor.Shape{3}),
			f32v("mv", nil),
			f32v("act", nil),
			f32v("out", nil),
		},
		Nodes: []ir.Node{
			{Op: ir.OpMatVec, Inputs: []int{0, 1}, Output: 2},
			{Op: ir.OpSiLU, Inputs: []int{2}, Output: 3},
			{Op: ir.OpSoftmax, Inputs: []int{3}, Output: 4, Attrs: map[string]any{"axis": int64(-1)}},
		},
		Inputs:  []int{0, 1},
		Outputs: []int{4},
	}
	e, err := New(g)
	if err != nil {
		t.Fatalf("New() = %v", err)
	}
	w := []float32{1, 2, 3, 4, 5, 6}
	x := []float32{0.5, -1, 2}
	out, err := e.Run([][]float32{w, x})
	if err != nil {
		t.Fatalf("Run() = %v", err)
	}
	if len(out) != 1 || len(out[0]) != 2 {
		t.Fatalf("output = %v, want one [2]", out)
	}

	mv0 := 1*0.5 + 2*-1 + 3*2
	mv1 := 4*0.5 + 5*-1 + 6*2
	silu0 := mv0 / (1 + math.Exp(-mv0))
	silu1 := mv1 / (1 + math.Exp(-mv1))
	es0, es1 := math.Exp(silu0), math.Exp(silu1)
	checkF32(t, "out[0][0]", out[0][0], float32(es0/(es0+es1)))
	checkF32(t, "out[0][1]", out[0][1], float32(es1/(es0+es1)))

	// Propagated shapes must have been written back into the graph.
	if got := g.Values[4].Shape; len(got) != 1 || got[0] != 2 {
		t.Fatalf("output shape = %v, want [2]", got)
	}
}

func TestExecutorMatMul(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			f32v("a", tensor.Shape{2, 3}),
			f32v("b", tensor.Shape{3, 2}),
			f32v("c", nil),
		},
		Nodes:   []ir.Node{{Op: ir.OpMatMul, Inputs: []int{0, 1}, Output: 2}},
		Inputs:  []int{0, 1},
		Outputs: []int{2},
	}
	e, err := New(g)
	if err != nil {
		t.Fatalf("New() = %v", err)
	}
	out, err := e.Run([][]float32{
		{1, 2, 3, 4, 5, 6},
		{7, 8, 9, 10, 11, 12},
	})
	if err != nil {
		t.Fatalf("Run() = %v", err)
	}
	a := []float64{1, 2, 3, 4, 5, 6}
	b := []float64{7, 8, 9, 10, 11, 12}
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			want := float32(a[i*3]*b[j] + a[i*3+1]*b[2+j] + a[i*3+2]*b[4+j])
			checkF32(t, "output", out[0][i*2+j], want)
		}
	}
}

func TestExecutorAddMulAndOutputOrder(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			f32v("x", tensor.Shape{4}),
			f32v("y", tensor.Shape{4}),
			f32v("add", nil),
			f32v("mul", nil),
		},
		Nodes: []ir.Node{
			{Op: ir.OpAdd, Inputs: []int{0, 1}, Output: 2},
			{Op: ir.OpMul, Inputs: []int{2, 2}, Output: 3},
		},
		Inputs:  []int{0, 1},
		Outputs: []int{3, 2}, // deliberately reversed
	}
	e, err := New(g)
	if err != nil {
		t.Fatalf("New() = %v", err)
	}
	out, err := e.Run([][]float32{{1, 2, 3, 4}, {5, 6, 7, 8}})
	if err != nil {
		t.Fatalf("Run() = %v", err)
	}
	if len(out) != 2 {
		t.Fatalf("outputs = %v, want two", out)
	}
	for j := 0; j < 4; j++ {
		add := float32(1+j) + float32(5+j)
		checkF32(t, "mul output", out[0][j], add*add)
		checkF32(t, "add output", out[1][j], add)
	}
}

func TestExecutorNormAttrsAndSoftmax(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			f32v("x", tensor.Shape{2, 3}),
			f32v("scale", tensor.Shape{3}),
			f32v("bias", tensor.Shape{3}),
			f32v("rmsF64", nil),
			f32v("lnI64", nil),
			f32v("rmsI", nil),
			f32v("rmsF32", nil),
			f32v("smI", nil),
		},
		Nodes: []ir.Node{
			{Op: ir.OpRMSNorm, Inputs: []int{0, 1}, Output: 3, Attrs: map[string]any{"eps": float64(1e-6)}},
			{Op: ir.OpLayerNorm, Inputs: []int{0, 1, 2}, Output: 4, Attrs: map[string]any{"eps": int64(1)}},
			{Op: ir.OpRMSNorm, Inputs: []int{0, 1}, Output: 5, Attrs: map[string]any{"eps": int(2)}},
			{Op: ir.OpRMSNorm, Inputs: []int{0, 1}, Output: 6, Attrs: map[string]any{"eps": float32(0.5)}},
			{Op: ir.OpSoftmax, Inputs: []int{0}, Output: 7, Attrs: map[string]any{"axis": int(-1)}},
		},
		Inputs:  []int{0, 1, 2},
		Outputs: []int{3, 4, 5, 6, 7},
	}
	e, err := New(g)
	if err != nil {
		t.Fatalf("New() = %v", err)
	}
	inputs := [][]float32{
		{0.5, -1, 2, 3, -2, 1},
		{1, 2, 0.5},
		{0.1, -0.2, 0.3},
	}
	out, err := e.Run(inputs)
	if err != nil {
		t.Fatalf("Run() = %v", err)
	}
	if len(out) != 5 {
		t.Fatalf("outputs = %v, want five", out)
	}
	x, scale, bias := inputs[0], inputs[1], inputs[2]
	rmses := []struct {
		eps float64
		idx int
	}{{1e-6, 0}, {2, 2}, {0.5, 3}}
	for row := 0; row < 2; row++ {
		off := row * 3
		for _, r := range rmses {
			ss := float64(x[off])*float64(x[off]) + float64(x[off+1])*float64(x[off+1]) + float64(x[off+2])*float64(x[off+2])
			rms := math.Sqrt(ss/3 + r.eps)
			for j := 0; j < 3; j++ {
				checkF32(t, "RMSNorm", out[r.idx][off+j], float32(float64(x[off+j])/rms*float64(scale[j])))
			}
		}

		mean := (float64(x[off]) + float64(x[off+1]) + float64(x[off+2])) / 3
		va := 0.0
		for j := 0; j < 3; j++ {
			d := float64(x[off+j]) - mean
			va += d * d
		}
		sd := math.Sqrt(va/3 + 1) // eps supplied as int64(1)
		for j := 0; j < 3; j++ {
			want := (float64(x[off+j])-mean)/sd*float64(scale[j]) + float64(bias[j])
			checkF32(t, "LayerNorm", out[1][off+j], float32(want))
		}

		m := math.Max(math.Max(float64(x[off]), float64(x[off+1])), float64(x[off+2]))
		sum := math.Exp(float64(x[off])-m) + math.Exp(float64(x[off+1])-m) + math.Exp(float64(x[off+2])-m)
		for j := 0; j < 3; j++ {
			checkF32(t, "Softmax", out[4][off+j], float32(math.Exp(float64(x[off+j])-m)/sum))
		}
	}
}

func TestExecutorRoPE(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			f32v("x", tensor.Shape{2, 4}),
			f32v("cos", tensor.Shape{2, 4}),
			f32v("sin", tensor.Shape{2, 4}),
			f32v("out", nil),
		},
		Nodes:   []ir.Node{{Op: ir.OpRoPE, Inputs: []int{0, 1, 2}, Output: 3}},
		Inputs:  []int{0, 1, 2},
		Outputs: []int{3},
	}
	e, err := New(g)
	if err != nil {
		t.Fatalf("New() = %v", err)
	}
	x := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	cos := []float32{1, 0.5, 1, 0.5, 1, 0.5, 1, 0.5}
	sin := []float32{0, 0.25, 0, 0.25, 0, 0.25, 0, 0.25}
	out, err := e.Run([][]float32{x, cos, sin})
	if err != nil {
		t.Fatalf("Run() = %v", err)
	}
	for i := 0; i < 4; i++ {
		checkF32(t, "rope even", out[0][2*i], x[2*i]*cos[2*i]-x[2*i+1]*sin[2*i])
		checkF32(t, "rope odd", out[0][2*i+1], x[2*i+1]*cos[2*i]+x[2*i]*sin[2*i])
	}
}

func TestNewErrors(t *testing.T) {
	tests := []struct {
		name string
		g    *ir.Graph
		want string
	}{
		{"nil graph", nil, "nil graph"},
		{"invalid graph", &ir.Graph{
			Values:  []ir.Value{f32v("x", tensor.Shape{2})},
			Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 9}},
			Inputs:  []int{0},
			Outputs: []int{0},
		}, "invalid graph"},
		{"unknown op", &ir.Graph{
			Values:  []ir.Value{f32v("x", tensor.Shape{2}), f32v("y", tensor.Shape{2})},
			Nodes:   []ir.Node{{Op: ir.OpID("NoSuchOp"), Inputs: []int{0}, Output: 1}},
			Inputs:  []int{0},
			Outputs: []int{1},
		}, "NoSuchOp"},
		{"unknown shape via propagation", &ir.Graph{
			Values:  []ir.Value{f32v("x", nil), f32v("y", nil)},
			Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1}},
			Inputs:  []int{0},
			Outputs: []int{1},
		}, "unknown shape"},
		{"unknown shape without nodes", &ir.Graph{
			Values:  []ir.Value{f32v("x", nil)},
			Inputs:  []int{0},
			Outputs: []int{0},
		}, "unknown shape"},
		{"symbolic shape", &ir.Graph{
			Values:  []ir.Value{f32v("x", tensor.Shape{-1})},
			Inputs:  []int{0},
			Outputs: []int{0},
		}, "symbolic"},
		{"negative shape", &ir.Graph{
			Values:  []ir.Value{f32v("x", tensor.Shape{-2})},
			Inputs:  []int{0},
			Outputs: []int{0},
		}, "invalid shape"},
		{"wrong dtype", &ir.Graph{
			Values:  []ir.Value{{Name: "x", DT: tensor.I8, Shape: tensor.Shape{2}}},
			Inputs:  []int{0},
			Outputs: []int{0},
		}, "want F32"},
		{"too many inputs", &ir.Graph{
			Values:  []ir.Value{f32v("x", tensor.Shape{2}), f32v("y", tensor.Shape{2})},
			Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0, 0, 0, 0}, Output: 1}},
			Inputs:  []int{0},
			Outputs: []int{1},
		}, "want 1..3"},
		{"too few inputs", &ir.Graph{
			Values:  []ir.Value{f32v("x", tensor.Shape{2}), f32v("y", tensor.Shape{2})},
			Nodes:   []ir.Node{{Op: ir.OpMatVec, Inputs: []int{0}, Output: 1}},
			Inputs:  []int{0},
			Outputs: []int{1},
		}, "want 2..3"},
		{"bad attr type", &ir.Graph{
			Values:  []ir.Value{f32v("x", tensor.Shape{2}), f32v("y", tensor.Shape{2})},
			Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1, Attrs: map[string]any{"eps": "bad"}}},
			Inputs:  []int{0},
			Outputs: []int{1},
		}, "invalid type"},
		{"matvec weight rank", &ir.Graph{
			Values:  []ir.Value{f32v("w", tensor.Shape{2}), f32v("x", tensor.Shape{2}), f32v("y", tensor.Shape{2})},
			Nodes:   []ir.Node{{Op: ir.OpMatVec, Inputs: []int{0, 1}, Output: 2}},
			Inputs:  []int{0, 1},
			Outputs: []int{2},
		}, "want rank 2"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := New(tt.g)
			if err == nil {
				t.Fatal("New() = nil, want error")
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("New() = %q, want %q", err, tt.want)
			}
		})
	}
}

func TestRunErrors(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			f32v("w", tensor.Shape{2, 3}),
			f32v("x", tensor.Shape{3}),
			f32v("y", nil),
		},
		Nodes:   []ir.Node{{Op: ir.OpMatVec, Inputs: []int{0, 1}, Output: 2}},
		Inputs:  []int{0, 1},
		Outputs: []int{2},
	}
	e, err := New(g)
	if err != nil {
		t.Fatalf("New() = %v", err)
	}
	w, x := []float32{1, 2, 3, 4, 5, 6}, []float32{1, 1, 1}
	if _, err := e.Run([][]float32{w}); err == nil || !strings.Contains(err.Error(), "got 1 inputs") {
		t.Errorf("Run(one input) = %v, want count error", err)
	}
	if _, err := e.Run([][]float32{w, x, x}); err == nil || !strings.Contains(err.Error(), "got 3 inputs") {
		t.Errorf("Run(three inputs) = %v, want count error", err)
	}
	if _, err := e.Run([][]float32{w, {1, 2}}); err == nil || !strings.Contains(err.Error(), "input 1") {
		t.Errorf("Run(short input) = %v, want length error", err)
	}
}

func TestRunKernelShapeErrorHasNodeContext(t *testing.T) {
	// All shapes are known, so New skips propagation and the kernel reports
	// the mismatched inner dimension at Run time.
	g := &ir.Graph{
		Values: []ir.Value{
			f32v("w", tensor.Shape{2, 3}),
			f32v("x", tensor.Shape{4}),
			f32v("y", tensor.Shape{2}),
		},
		Nodes:   []ir.Node{{Op: ir.OpMatVec, Inputs: []int{0, 1}, Output: 2}},
		Inputs:  []int{0, 1},
		Outputs: []int{2},
	}
	e, err := New(g)
	if err != nil {
		t.Fatalf("New() = %v", err)
	}
	_, err = e.Run([][]float32{make([]float32, 6), make([]float32, 4)})
	if !errors.Is(err, ErrShape) {
		t.Fatalf("Run() = %v, want ErrShape", err)
	}
	if !strings.Contains(err.Error(), "node 0") || !strings.Contains(err.Error(), "MatVec") {
		t.Errorf("Run() = %q, want node index and op", err)
	}
}

func TestExecutorAllocsPerRun(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			f32v("w", tensor.Shape{2, 3}),
			f32v("x", tensor.Shape{3}),
			f32v("mv", tensor.Shape{2}),
			f32v("act", tensor.Shape{2}),
			f32v("out", tensor.Shape{2}),
		},
		Nodes: []ir.Node{
			{Op: ir.OpMatVec, Inputs: []int{0, 1}, Output: 2},
			{Op: ir.OpSiLU, Inputs: []int{2}, Output: 3},
			{Op: ir.OpSoftmax, Inputs: []int{3}, Output: 4},
		},
		Inputs:  []int{0, 1},
		Outputs: []int{4},
	}
	e, err := New(g)
	if err != nil {
		t.Fatalf("New() = %v", err)
	}
	in := [][]float32{{1, 2, 3, 4, 5, 6}, {0.5, -1, 2}}
	for i := 0; i < 5; i++ {
		if _, err := e.Run(in); err != nil {
			t.Fatalf("warm-up Run() = %v", err)
		}
	}
	if n := testing.AllocsPerRun(100, func() { _, _ = e.Run(in) }); n != 0 {
		t.Fatalf("Run allocations = %g, want 0", n)
	}
}
