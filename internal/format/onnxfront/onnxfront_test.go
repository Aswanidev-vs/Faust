package onnxfront_test

import (
	"encoding/binary"
	"math"
	"testing"

	"faust/internal/format/onnxfront"
	"faust/internal/format/onnxproto"
	"faust/internal/kern"

	"google.golang.org/protobuf/proto"
)

func i64(v int64) *int64     { return &v }
func f32(v float32) *float32 { return &v }
func strp(s string) *string  { return &s }

func tensorProto(name string, dims []int64, vals []float32) *onnxproto.TensorProto {
	return &onnxproto.TensorProto{
		Name: strp(name), Dims: dims,
		DataType:  i64p(onnxproto.TensorProto_FLOAT),
		FloatData: vals,
	}
}

func i64p(v onnxproto.TensorProto_DataType) *int32 { x := int32(v); return &x }

func valueInfo(name string, dims ...int64) *onnxproto.ValueInfoProto {
	ds := make([]*onnxproto.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		ds[i] = &onnxproto.TensorShapeProto_Dimension{
			Value: &onnxproto.TensorShapeProto_Dimension_DimValue{DimValue: d},
		}
	}
	f := int32(onnxproto.TensorProto_FLOAT)
	return &onnxproto.ValueInfoProto{
		Name: strp(name),
		Type: &onnxproto.TypeProto{Value: &onnxproto.TypeProto_TensorType{
			TensorType: &onnxproto.TypeProto_Tensor{
				ElemType: &f,
				Shape:    &onnxproto.TensorShapeProto{Dim: ds},
			},
		}},
	}
}

func node(op string, inputs, outputs []string, attrs ...*onnxproto.AttributeProto) *onnxproto.NodeProto {
	return &onnxproto.NodeProto{OpType: strp(op), Input: inputs, Output: outputs, Attribute: attrs}
}

func attrI(name string, v int64) *onnxproto.AttributeProto {
	return &onnxproto.AttributeProto{Name: strp(name), I: i64(v)}
}
func attrF(name string, v float32) *onnxproto.AttributeProto {
	return &onnxproto.AttributeProto{Name: strp(name), F: f32(v)}
}

func model(g *onnxproto.GraphProto) []byte {
	m := &onnxproto.ModelProto{
		IrVersion:   i64(8),
		OpsetImport: []*onnxproto.OperatorSetIdProto{{Version: i64(13)}},
		Graph:       g,
	}
	b, err := proto.Marshal(m)
	if err != nil {
		panic(err)
	}
	return b
}

func f32sOf(t *testing.T, data []byte) []float32 {
	t.Helper()
	out := make([]float32, len(data)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return out
}

func TestParseMatMulReluSoftmaxRuns(t *testing.T) {
	x := []float32{1, -2, 3, 0.5, 0.25, -1}
	w := []float32{1, 0.5, -1, 2, 0, 1, 1.5, -0.5, 2, 2, 1, 0}
	g := &onnxproto.GraphProto{
		Node: []*onnxproto.NodeProto{
			node("MatMul", []string{"X", "W"}, []string{"MM"}),
			node("Relu", []string{"MM"}, []string{"R"}),
			node("Softmax", []string{"R"}, []string{"Y"}, attrI("axis", -1)),
		},
		Initializer: []*onnxproto.TensorProto{tensorProto("W", []int64{3, 4}, w)},
		Input:       []*onnxproto.ValueInfoProto{valueInfo("X", 2, 3)},
		Output:      []*onnxproto.ValueInfoProto{valueInfo("Y", 2, 4)},
	}
	graph, inits, err := onnxfront.Parse(model(g), onnxfront.Limits{})
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if len(inits) != 1 || inits[0].Name != "W" {
		t.Fatalf("initializers = %+v", inits)
	}
	wantW := f32sOf(t, inits[0].Data)
	for i := range w {
		if wantW[i] != w[i] {
			t.Fatalf("initializer W[%d] = %g, want %g", i, wantW[i], w[i])
		}
	}
	ex, err := kern.New(graph)
	if err != nil {
		t.Fatal(err)
	}
	out, err := ex.Run([][]float32{x, wantW})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || len(out[0]) != 8 {
		t.Fatalf("output shapes = %v", out)
	}
	// Oracle: matmul, relu, row softmax in float64.
	for r := 0; r < 2; r++ {
		var row [4]float64
		max := math.Inf(-1)
		for c := 0; c < 4; c++ {
			var s float64
			for k := 0; k < 3; k++ {
				s += float64(x[r*3+k]) * float64(w[k*4+c])
			}
			if s < 0 {
				s = 0
			}
			row[c] = s
			if s > max {
				max = s
			}
		}
		var sum float64
		for c := range row {
			row[c] = math.Exp(row[c] - max)
			sum += row[c]
		}
		for c := 0; c < 4; c++ {
			want := row[c] / sum
			if diff := math.Abs(float64(out[0][r*4+c]) - want); diff > 1e-5 {
				t.Fatalf("out[%d][%d] = %g, want %g", r, c, out[0][r*4+c], want)
			}
		}
	}
}

func TestParseGemmTransBBias(t *testing.T) {
	// A [1,2], B stored [2,2] transposed, C bias [2] broadcast.
	a := []float32{3, -1}
	bT := []float32{1, 2, 3, 4} // stored; B = [[1,3],[2,4]] after transpose
	bias := []float32{10, 20}
	g := &onnxproto.GraphProto{
		Node: []*onnxproto.NodeProto{
			node("Gemm", []string{"A", "B", "C"}, []string{"Y"},
				attrI("transB", 1), attrF("alpha", 1), attrF("beta", 1)),
		},
		Initializer: []*onnxproto.TensorProto{
			tensorProto("B", []int64{2, 2}, bT),
			tensorProto("C", []int64{2}, bias),
		},
		Input:  []*onnxproto.ValueInfoProto{valueInfo("A", 1, 2)},
		Output: []*onnxproto.ValueInfoProto{valueInfo("Y", 1, 2)},
	}
	graph, inits, err := onnxfront.Parse(model(g), onnxfront.Limits{})
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ex, err := kern.New(graph)
	if err != nil {
		t.Fatal(err)
	}
	var inputs [][]float32
	inputs = append(inputs, a)
	for _, w := range inits {
		inputs = append(inputs, f32sOf(t, w.Data))
	}
	out, err := ex.Run(inputs)
	if err != nil {
		t.Fatal(err)
	}
	// Y = A·B + C = [3*1 + -1*2 + 10, 3*3 + -1*4 + 20] = [11, 25].
	if out[0][0] != 11 || out[0][1] != 25 {
		t.Fatalf("Gemm out = %v, want [11 25]", out[0])
	}
}

func TestParseErrors(t *testing.T) {
	base := func() *onnxproto.GraphProto {
		return &onnxproto.GraphProto{
			Node:   []*onnxproto.NodeProto{node("Relu", []string{"X"}, []string{"Y"})},
			Input:  []*onnxproto.ValueInfoProto{valueInfo("X", 2)},
			Output: []*onnxproto.ValueInfoProto{valueInfo("Y", 2)},
		}
	}
	tests := []struct {
		name string
		m    func() *onnxproto.ModelProto
		lim  onnxfront.Limits
	}{
		{"unsupported op", func() *onnxproto.ModelProto {
			g := base()
			g.Node[0] = node("Conv", []string{"X"}, []string{"Y"})
			return &onnxproto.ModelProto{IrVersion: i64(8), OpsetImport: []*onnxproto.OperatorSetIdProto{{Version: i64(13)}}, Graph: g}
		}, onnxfront.Limits{}},
		{"new ir", func() *onnxproto.ModelProto {
			return &onnxproto.ModelProto{IrVersion: i64(99), OpsetImport: []*onnxproto.OperatorSetIdProto{{Version: i64(13)}}, Graph: base()}
		}, onnxfront.Limits{}},
		{"new opset", func() *onnxproto.ModelProto {
			return &onnxproto.ModelProto{IrVersion: i64(8), OpsetImport: []*onnxproto.OperatorSetIdProto{{Version: i64(99)}}, Graph: base()}
		}, onnxfront.Limits{}},
		{"no opset", func() *onnxproto.ModelProto {
			return &onnxproto.ModelProto{IrVersion: i64(8), Graph: base()}
		}, onnxfront.Limits{}},
		{"foreign domain", func() *onnxproto.ModelProto {
			return &onnxproto.ModelProto{IrVersion: i64(8), OpsetImport: []*onnxproto.OperatorSetIdProto{{Domain: strp("com.example"), Version: i64(1)}}, Graph: base()}
		}, onnxfront.Limits{}},
		{"symbolic dim", func() *onnxproto.ModelProto {
			g := base()
			vi := valueInfo("X", 2)
			vi.Type.GetTensorType().Shape.Dim[0] = &onnxproto.TensorShapeProto_Dimension{
				Value: &onnxproto.TensorShapeProto_Dimension_DimParam{DimParam: "batch"},
			}
			g.Input[0] = vi
			return &onnxproto.ModelProto{IrVersion: i64(8), OpsetImport: []*onnxproto.OperatorSetIdProto{{Version: i64(13)}}, Graph: g}
		}, onnxfront.Limits{}},
		{"float16 weight", func() *onnxproto.ModelProto {
			g := base()
			tp := tensorProto("W", []int64{2}, []float32{1, 2})
			dt := int32(onnxproto.TensorProto_FLOAT16)
			tp.DataType = &dt
			g.Initializer = []*onnxproto.TensorProto{tp}
			return &onnxproto.ModelProto{IrVersion: i64(8), OpsetImport: []*onnxproto.OperatorSetIdProto{{Version: i64(13)}}, Graph: g}
		}, onnxfront.Limits{}},
		{"softmax axis", func() *onnxproto.ModelProto {
			g := base()
			g.Node[0] = node("Softmax", []string{"X"}, []string{"Y"}, attrI("axis", 0))
			return &onnxproto.ModelProto{IrVersion: i64(8), OpsetImport: []*onnxproto.OperatorSetIdProto{{Version: i64(13)}}, Graph: g}
		}, onnxfront.Limits{}},
		{"oversized", func() *onnxproto.ModelProto {
			return &onnxproto.ModelProto{IrVersion: i64(8), OpsetImport: []*onnxproto.OperatorSetIdProto{{Version: i64(13)}}, Graph: base()}
		}, onnxfront.Limits{MaxBytes: 10}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, err := proto.Marshal(tt.m())
			if err != nil {
				t.Fatal(err)
			}
			if _, _, err := onnxfront.Parse(b, tt.lim); err == nil {
				t.Fatal("Parse accepted invalid model")
			}
		})
	}
	if _, _, err := onnxfront.Parse([]byte("not a protobuf"), onnxfront.Limits{}); err == nil {
		t.Fatal("Parse accepted garbage")
	}
}

func TestSupportedMatrixMatchesRegistry(t *testing.T) {
	for _, e := range onnxfront.SupportedMatrix() {
		if e.IROp == "" {
			continue
		}
		if _, ok := kern.Lookup(e.IROp); !ok {
			t.Fatalf("matrix claims %s supported via %s, but no kernel is registered", e.ONNXOp, e.IROp)
		}
	}
	// The published matrix must contain at least one unsupported row so the
	// honesty contract is exercised.
	found := false
	for _, e := range onnxfront.SupportedMatrix() {
		if e.IROp == "" {
			found = true
		}
	}
	if !found {
		t.Fatal("matrix has no unsupported rows")
	}
}
