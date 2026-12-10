// Package onnxfront lowers ONNX ModelProtos onto Faust IR (ARCHITECTURE.md
// §6.2). It is a validation boundary first and a parser second: size caps
// before unmarshal, explicit ir_version/opset checks, and every unsupported
// op/dtype/shape is an import error — never a silent drop. The supported
// matrix is generated from the kernel registry so docs cannot drift from code.
package onnxfront

import (
	"encoding/binary"
	"fmt"
	"math"

	"faust/internal/format"
	"faust/internal/format/onnxproto"
	"faust/internal/ir"
	"faust/internal/ir/opt"
	"faust/internal/kern"
	"faust/internal/tensor"

	"google.golang.org/protobuf/proto"
)

// Limits bound untrusted input before any allocation driven by its counts.
type Limits struct {
	MaxBytes        int64 // proto size cap (0 = default)
	MaxIRVersion    int64 // highest accepted ir_version (0 = default)
	MaxOpset        int64 // highest accepted default-domain opset (0 = default)
	MaxNodes        int
	MaxInitializers int
}

// DefaultLimits are the caps Parse uses for zero-valued fields.
var DefaultLimits = Limits{
	MaxBytes:        256 << 20,
	MaxIRVersion:    10,
	MaxOpset:        18,
	MaxNodes:        100_000,
	MaxInitializers: 100_000,
}

func normalize(l Limits) Limits {
	if l.MaxBytes <= 0 {
		l.MaxBytes = DefaultLimits.MaxBytes
	}
	if l.MaxIRVersion <= 0 {
		l.MaxIRVersion = DefaultLimits.MaxIRVersion
	}
	if l.MaxOpset <= 0 {
		l.MaxOpset = DefaultLimits.MaxOpset
	}
	if l.MaxNodes <= 0 {
		l.MaxNodes = DefaultLimits.MaxNodes
	}
	if l.MaxInitializers <= 0 {
		l.MaxInitializers = DefaultLimits.MaxInitializers
	}
	return l
}

// Entry is one row of the supported-op matrix.
type Entry struct {
	ONNXOp string
	IROp   ir.OpID // empty when unsupported
	Note   string
}

// matrix is the single source for lowering decisions and the published
// matrix. Rows with an empty IROp are recognized and refused at import.
var matrix = []Entry{
	// Supported (each maps onto a registered Phase 1/6 kernel).
	{ONNXOp: "MatMul", IROp: ir.OpMatMul, Note: "rank-2 by rank-2, or rank-2 by rank-1 as MatVec"},
	{ONNXOp: "Gemm", IROp: ir.OpMatMul, Note: "alpha=beta=1; C bias requires equal or materializable shape; transB on initializers"},
	{ONNXOp: "Add", IROp: ir.OpAdd, Note: "equal shapes only (no broadcasting)"},
	{ONNXOp: "Mul", IROp: ir.OpMul, Note: "equal shapes only (no broadcasting)"},
	{ONNXOp: "Softmax", IROp: ir.OpSoftmax, Note: "last axis only (axis=-1)"},
	{ONNXOp: "LayerNormalization", IROp: ir.OpLayerNorm, Note: "last axis; scale required, bias optional"},
	{ONNXOp: "RMSNormalization", IROp: ir.OpRMSNorm, Note: "last axis; scale required"},
	{ONNXOp: "Relu", IROp: ir.OpRelu},
	{ONNXOp: "Gelu", IROp: ir.OpGELU, Note: "exact form only (approximate=none)"},
	{ONNXOp: "Identity", IROp: "", Note: "value aliasing, no node emitted"},
	{ONNXOp: "Constant", IROp: "", Note: "becomes an initializer when the tensor is FLOAT"},
	// Recognized but unsupported in v1: import error, never silent.
	{ONNXOp: "Conv", Note: "no convolution kernel yet (Phase 7 vision)"},
	{ONNXOp: "Reshape", Note: "movement ops pending planner materialization"},
	{ONNXOp: "Transpose", Note: "movement ops pending planner materialization"},
	{ONNXOp: "Gather", Note: "movement ops pending planner materialization"},
	{ONNXOp: "ReduceMean", Note: "no reduction kernel yet"},
	{ONNXOp: "Div", Note: "not in the kernel registry"},
	{ONNXOp: "Sub", Note: "not in the kernel registry"},
	{ONNXOp: "Erf", Note: "not in the kernel registry (decomposed Gelu needs Div/Sub too)"},
	{ONNXOp: "Sigmoid", Note: "not in the kernel registry"},
	{ONNXOp: "Attention", Note: "contrib op; lower via MatMul/Softmax decomposition instead"},
}

// SupportedMatrix returns the published support matrix. Supported is derived
// from the live kernel registry (plus the two structural ops), so a row can
// never claim support the runtime does not have.
func SupportedMatrix() []Entry {
	out := make([]Entry, len(matrix))
	for i, e := range matrix {
		out[i] = e
		if e.IROp != "" && e.ONNXOp != "Identity" && e.ONNXOp != "Constant" {
			if _, ok := kern.Lookup(e.IROp); !ok {
				out[i].Note = "BROKEN: no kernel registered for " + string(e.IROp)
				out[i].IROp = ""
			}
		}
	}
	return out
}

func supported(op string) (Entry, bool) {
	for _, e := range matrix {
		if e.ONNXOp == op {
			return e, e.IROp != "" || op == "Identity" || op == "Constant"
		}
	}
	return Entry{}, false
}

// Parse validates data as an ONNX ModelProto and lowers it to IR plus its
// FLOAT initializers as format.Weights. Graph inputs are the external inputs
// followed by the initializer values in returned order, so an executor Run
// call supplies external data first, then each initializer's F32 data.
func Parse(data []byte, lim Limits) (*ir.Graph, []format.Weight, error) {
	lim = normalize(lim)
	if int64(len(data)) > lim.MaxBytes {
		return nil, nil, fmt.Errorf("onnxfront: model %d bytes exceeds cap %d", len(data), lim.MaxBytes)
	}
	if format.Sniff(data) == format.Pickle {
		return nil, nil, fmt.Errorf("onnxfront: %w", format.ErrPickle)
	}
	var model onnxproto.ModelProto
	opts := proto.UnmarshalOptions{DiscardUnknown: true}
	if err := opts.Unmarshal(data, &model); err != nil {
		return nil, nil, fmt.Errorf("onnxfront: unmarshal: %w", err)
	}
	if model.IrVersion == nil {
		return nil, nil, fmt.Errorf("onnxfront: missing ir_version")
	}
	if *model.IrVersion < 1 || *model.IrVersion > lim.MaxIRVersion {
		return nil, nil, fmt.Errorf("onnxfront: ir_version %d outside [1,%d]", *model.IrVersion, lim.MaxIRVersion)
	}
	var opset int64 = -1
	for _, oi := range model.OpsetImport {
		domain := ""
		if oi.Domain != nil {
			domain = *oi.Domain
		}
		if domain == "" || domain == "ai.onnx" {
			if oi.Version != nil {
				opset = *oi.Version
			}
		} else {
			return nil, nil, fmt.Errorf("onnxfront: unsupported opset domain %q", domain)
		}
	}
	if opset < 0 {
		return nil, nil, fmt.Errorf("onnxfront: missing default opset import")
	}
	if opset > lim.MaxOpset {
		return nil, nil, fmt.Errorf("onnxfront: opset %d exceeds supported %d", opset, lim.MaxOpset)
	}
	g := model.Graph
	if g == nil {
		return nil, nil, fmt.Errorf("onnxfront: model has no graph")
	}
	if len(g.Node) > lim.MaxNodes || len(g.Initializer) > lim.MaxInitializers {
		return nil, nil, fmt.Errorf("onnxfront: nodes %d initializers %d exceed caps %d/%d",
			len(g.Node), len(g.Initializer), lim.MaxNodes, lim.MaxInitializers)
	}
	return lower(g, lim)
}

type builder struct {
	values       []ir.Value
	index        map[string]int
	inputs       []int
	initializers []format.Weight
	initOrder    []int // initializer value indices, in returned order
	initByValue  map[int]bool
	shapeOf      map[string]tensor.Shape
}

// name returns the value index for name, creating it with the given
// (possibly nil) shape when first seen.
func (b *builder) value(name string, shape tensor.Shape) int {
	if i, ok := b.index[name]; ok {
		if shape != nil && b.values[i].Shape == nil {
			b.values[i].Shape = shape
		}
		return i
	}
	i := len(b.values)
	b.values = append(b.values, ir.Value{Name: name, DT: tensor.F32, Shape: shape})
	b.index[name] = i
	return i
}

func lower(g *onnxproto.GraphProto, lim Limits) (*ir.Graph, []format.Weight, error) {
	b := &builder{
		index:       make(map[string]int),
		initByValue: make(map[int]bool),
		shapeOf:     make(map[string]tensor.Shape),
	}
	// Shape/type facts from every ValueInfo in the graph.
	facts := make(map[string]tensor.Shape)
	collectFacts := func(vis []*onnxproto.ValueInfoProto) error {
		for _, vi := range vis {
			if vi.Name == nil {
				continue
			}
			sh, err := valueInfoShape(vi)
			if err != nil {
				return fmt.Errorf("onnxfront: %q: %w", *vi.Name, err)
			}
			if sh != nil {
				facts[*vi.Name] = sh
			}
		}
		return nil
	}
	if err := collectFacts(g.Input); err != nil {
		return nil, nil, err
	}
	if err := collectFacts(g.Output); err != nil {
		return nil, nil, err
	}
	if err := collectFacts(g.ValueInfo); err != nil {
		return nil, nil, err
	}

	// Initializers first: they are graph inputs in ONNX semantics but carry
	// their data with them.
	for _, tp := range g.Initializer {
		if tp.Name == nil || *tp.Name == "" {
			return nil, nil, fmt.Errorf("onnxfront: initializer without a name")
		}
		name := *tp.Name
		w, err := initializerWeight(tp)
		if err != nil {
			return nil, nil, fmt.Errorf("onnxfront: initializer %q: %w", name, err)
		}
		if _, dup := b.index[name]; dup {
			return nil, nil, fmt.Errorf("onnxfront: duplicate value %q", name)
		}
		idx := b.value(name, w.Shape)
		b.initByValue[idx] = true
		b.initializers = append(b.initializers, w)
		b.initOrder = append(b.initOrder, idx)
		b.shapeOf[name] = w.Shape
	}

	// Remaining graph inputs are external.
	for _, vi := range g.Input {
		if vi.Name == nil {
			continue
		}
		name := *vi.Name
		if _, isInit := b.index[name]; isInit {
			continue // initializer input: already a value, not an external input
		}
		sh := facts[name]
		idx := b.value(name, sh)
		b.inputs = append(b.inputs, idx)
		if sh != nil {
			b.shapeOf[name] = sh
		}
	}

	graph := &ir.Graph{Values: b.values}
	for ni, node := range g.Node {
		if err := b.lowerNode(graph, node, ni, facts); err != nil {
			return nil, nil, err
		}
		graph.Values = b.values
	}
	// Executor inputs: externals first, then initializers in returned order.
	// Computed after lowering so Constant-produced initializers are included.
	graph.Inputs = append(append([]int(nil), b.inputs...), b.initOrder...)
	for _, vi := range g.Output {
		if vi.Name == nil {
			continue
		}
		name := *vi.Name
		idx, ok := b.index[name]
		if !ok {
			return nil, nil, fmt.Errorf("onnxfront: graph output %q is not defined", name)
		}
		graph.Outputs = append(graph.Outputs, idx)
	}
	if len(graph.Outputs) == 0 {
		return nil, nil, fmt.Errorf("onnxfront: graph has no outputs")
	}
	if err := graph.Validate(); err != nil {
		return nil, nil, fmt.Errorf("onnxfront: %w", err)
	}
	if err := opt.ShapePropagate(graph); err != nil {
		return nil, nil, fmt.Errorf("onnxfront: shape propagation: %w", err)
	}
	return graph, b.initializers, nil
}

// emitNamed creates (or reuses) the named output value and appends a node.
func (b *builder) emitNamed(graph *ir.Graph, facts map[string]tensor.Shape, out string, irOp ir.OpID, inputs []int, nodeAttrs map[string]any) error {
	var sh tensor.Shape
	if f, has := facts[out]; has {
		sh = f
	}
	oi := b.value(out, sh)
	if sh != nil {
		b.shapeOf[out] = sh
	}
	graph.Nodes = append(graph.Nodes, ir.Node{Op: irOp, Inputs: inputs, Output: oi, Attrs: nodeAttrs})
	graph.Values = b.values
	return nil
}

func (b *builder) lookup(name string, node int, op string) (int, error) {
	i, ok := b.index[name]
	if !ok {
		return 0, fmt.Errorf("onnxfront: node %d (%s): input %q is not defined", node, op, name)
	}
	return i, nil
}

func (b *builder) shape(idx int) tensor.Shape {
	if idx >= 0 && idx < len(b.values) {
		return b.values[idx].Shape
	}
	return nil
}

func (b *builder) lowerNode(graph *ir.Graph, node *onnxproto.NodeProto, ni int, facts map[string]tensor.Shape) error {
	op := ""
	if node.OpType != nil {
		op = *node.OpType
	}
	entry, ok := supported(op)
	if !ok {
		return fmt.Errorf("onnxfront: node %d: unsupported op %q (see SupportedMatrix)", ni, op)
	}
	attrs := attrMap(node)
	_ = entry
	ins := make([]int, len(node.Input))
	for i, name := range node.Input {
		if name == "" {
			ins[i] = -1 // optional absent input
			continue
		}
		idx, err := b.lookup(name, ni, op)
		if err != nil {
			return err
		}
		ins[i] = idx
	}
	outs := make([]string, 0, len(node.Output))
	for _, name := range node.Output {
		if name != "" {
			outs = append(outs, name)
		}
	}
	if len(outs) == 0 {
		return fmt.Errorf("onnxfront: node %d (%s): no outputs", ni, op)
	}
	emit := func(irOp ir.OpID, inputs []int, nodeAttrs map[string]any) error {
		return b.emitNamed(graph, facts, outs[0], irOp, inputs, nodeAttrs)
	}
	switch op {
	case "Identity":
		if len(ins) != 1 || ins[0] < 0 {
			return fmt.Errorf("onnxfront: node %d (Identity): want 1 input", ni)
		}
		// Alias: the output name resolves to the input value, so downstream
		// nodes and graph outputs see the same index.
		b.index[outs[0]] = ins[0]
		if sh := b.shape(ins[0]); sh != nil {
			b.shapeOf[outs[0]] = sh
		}
		return nil
	case "Constant":
		tp := attrs.tensor
		if tp == nil {
			return fmt.Errorf("onnxfront: node %d (Constant): missing tensor attribute", ni)
		}
		w, err := initializerWeight(tp)
		if err != nil {
			return fmt.Errorf("onnxfront: node %d (Constant): %w", ni, err)
		}
		w.Name = outs[0]
		idx := b.value(outs[0], w.Shape)
		b.initByValue[idx] = true
		b.initializers = append(b.initializers, w)
		b.initOrder = append(b.initOrder, idx)
		return nil
	case "MatMul":
		if len(ins) != 2 || ins[0] < 0 || ins[1] < 0 {
			return fmt.Errorf("onnxfront: node %d (MatMul): want 2 inputs", ni)
		}
		a, bb := b.shape(ins[0]), b.shape(ins[1])
		if len(a) == 2 && len(bb) == 1 {
			return emit(ir.OpMatVec, ins, nil)
		}
		return emit(ir.OpMatMul, ins, nil)
	case "Gemm":
		return b.lowerGemm(graph, ni, node, ins, outs, attrs, emit)
	case "Add":
		if len(ins) != 2 || ins[0] < 0 || ins[1] < 0 {
			return fmt.Errorf("onnxfront: node %d (Add): want 2 equal-shaped inputs", ni)
		}
		return emit(ir.OpAdd, ins, nil)
	case "Mul":
		if len(ins) != 2 || ins[0] < 0 || ins[1] < 0 {
			return fmt.Errorf("onnxfront: node %d (Mul): want 2 equal-shaped inputs", ni)
		}
		return emit(ir.OpMul, ins, nil)
	case "Softmax":
		axis := int64(-1)
		if v, has := attrs.ints["axis"]; has {
			axis = v
		}
		if axis != -1 {
			return fmt.Errorf("onnxfront: node %d (Softmax): axis %d unsupported (last axis only)", ni, axis)
		}
		if len(ins) != 1 || ins[0] < 0 {
			return fmt.Errorf("onnxfront: node %d (Softmax): want 1 input", ni)
		}
		return emit(ir.OpSoftmax, ins, map[string]any{"axis": int(-1)})
	case "LayerNormalization":
		if len(ins) < 2 || ins[0] < 0 || ins[1] < 0 {
			return fmt.Errorf("onnxfront: node %d (LayerNormalization): want X and scale", ni)
		}
		axis := int64(-1)
		if v, has := attrs.ints["axis"]; has {
			axis = v
		}
		if axis != -1 {
			return fmt.Errorf("onnxfront: node %d (LayerNormalization): axis %d unsupported (last axis only)", ni, axis)
		}
		nodeAttrs := map[string]any{}
		if eps, has := attrs.floats["epsilon"]; has {
			nodeAttrs["eps"] = float32(eps)
		}
		return emit(ir.OpLayerNorm, present(ins), nodeAttrs)
	case "RMSNormalization":
		if len(ins) < 2 || ins[0] < 0 || ins[1] < 0 {
			return fmt.Errorf("onnxfront: node %d (RMSNormalization): want X and scale", ni)
		}
		axis := int64(-1)
		if v, has := attrs.ints["axis"]; has {
			axis = v
		}
		if axis != -1 {
			return fmt.Errorf("onnxfront: node %d (RMSNormalization): axis %d unsupported (last axis only)", ni, axis)
		}
		nodeAttrs := map[string]any{}
		if eps, has := attrs.floats["epsilon"]; has {
			nodeAttrs["eps"] = float32(eps)
		}
		return emit(ir.OpRMSNorm, present(ins[:2]), nodeAttrs)
	case "Relu":
		if len(ins) != 1 || ins[0] < 0 {
			return fmt.Errorf("onnxfront: node %d (Relu): want 1 input", ni)
		}
		return emit(ir.OpRelu, ins, nil)
	case "Gelu":
		if s, has := attrs.strings["approximate"]; has && s != "" && s != "none" {
			return fmt.Errorf("onnxfront: node %d (Gelu): approximate=%q unsupported (exact only)", ni, s)
		}
		if len(ins) != 1 || ins[0] < 0 {
			return fmt.Errorf("onnxfront: node %d (Gelu): want 1 input", ni)
		}
		return emit(ir.OpGELU, ins, nil)
	default:
		return fmt.Errorf("onnxfront: node %d (%s): recognized but unsupported: %s", ni, op, entry.Note)
	}
}

func present(ins []int) []int {
	out := ins[:0]
	for _, i := range ins {
		if i >= 0 {
			out = append(out, i)
		}
	}
	return out
}

func (b *builder) lowerGemm(graph *ir.Graph, ni int, node *onnxproto.NodeProto, ins []int, outs []string, attrs attrSet, emit func(ir.OpID, []int, map[string]any) error) error {
	if len(ins) < 2 || ins[0] < 0 || ins[1] < 0 {
		return fmt.Errorf("onnxfront: node %d (Gemm): want A and B", ni)
	}
	if alpha, has := attrs.floats["alpha"]; has && alpha != 1 {
		return fmt.Errorf("onnxfront: node %d (Gemm): alpha %v unsupported (only 1)", ni, alpha)
	}
	if beta, has := attrs.floats["beta"]; has && beta != 1 {
		return fmt.Errorf("onnxfront: node %d (Gemm): beta %v unsupported (only 1)", ni, beta)
	}
	if transA := attrs.ints["transA"]; transA != 0 {
		return fmt.Errorf("onnxfront: node %d (Gemm): transA=1 unsupported (A is not an initializer)", ni)
	}
	bIdx := ins[1]
	if attrs.ints["transB"] == 1 {
		if !b.initByValue[bIdx] {
			return fmt.Errorf("onnxfront: node %d (Gemm): transB requires B to be an initializer", ni)
		}
		w := b.initializers[b.weightPos(b.values[bIdx].Name)]
		tw, err := transposeWeight(w)
		if err != nil {
			return fmt.Errorf("onnxfront: node %d (Gemm): %w", ni, err)
		}
		b.initializers[b.weightPos(w.Name)] = tw
		b.values[bIdx].Shape = tw.Shape
		b.shapeOf[w.Name] = tw.Shape
	}
	if len(ins) >= 3 && ins[2] >= 0 {
		cIdx := ins[2]
		if !b.initByValue[cIdx] {
			return fmt.Errorf("onnxfront: node %d (Gemm): C must be an initializer to materialize broadcast", ni)
		}
		cw := b.initializers[b.weightPos(b.values[cIdx].Name)]
		aShape := b.shape(ins[0])
		bShape := b.shape(bIdx)
		if len(aShape) == 2 && len(bShape) == 2 {
			m, n := aShape[0], bShape[1]
			bc, err := broadcastBias(cw, int(m), int(n))
			if err != nil {
				return fmt.Errorf("onnxfront: node %d (Gemm): %w", ni, err)
			}
			b.initializers[b.weightPos(cw.Name)] = bc
			b.values[cIdx].Shape = bc.Shape
			b.shapeOf[cw.Name] = bc.Shape
		}
	}
	hasC := len(ins) >= 3 && ins[2] >= 0
	if !hasC {
		return emit(ir.OpMatMul, ins[:2], nil)
	}
	// MatMul into a scratch value, then Add the (materialized) bias.
	tmpName := outs[0] + "#gemm"
	if _, dup := b.index[tmpName]; dup {
		return fmt.Errorf("onnxfront: node %d (Gemm): duplicate intermediate %q", ni, tmpName)
	}
	if err := b.emitNamed(graph, nil, tmpName, ir.OpMatMul, ins[:2], nil); err != nil {
		return err
	}
	tmpIdx := b.index[tmpName]
	return b.emitNamed(graph, nil, outs[0], ir.OpAdd, []int{tmpIdx, ins[2]}, nil)
}

// weightPos finds an initializer's position by name.
func (b *builder) weightPos(name string) int {
	for i, w := range b.initializers {
		if w.Name == name {
			return i
		}
	}
	return -1
}

func transposeWeight(w format.Weight) (format.Weight, error) {
	if len(w.Shape) != 2 {
		return format.Weight{}, fmt.Errorf("transpose needs rank 2, got %v", []int64(w.Shape))
	}
	rows, cols := int(w.Shape[0]), int(w.Shape[1])
	if len(w.Data) != rows*cols*4 {
		return format.Weight{}, fmt.Errorf("data %d bytes for shape %v", len(w.Data), []int64(w.Shape))
	}
	out := make([]byte, len(w.Data))
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			copy(out[(j*rows+i)*4:], w.Data[(i*cols+j)*4:(i*cols+j)*4+4])
		}
	}
	nw := w
	nw.Shape = tensor.Shape{int64(cols), int64(rows)}
	nw.Data = out
	return nw, nil
}

// broadcastBias materializes a Gemm C bias ([n], [1] or scalar) into [m,n].
func broadcastBias(w format.Weight, m, n int) (format.Weight, error) {
	numel := 1
	for _, d := range w.Shape {
		numel *= int(d)
	}
	if len(w.Data) != numel*4 {
		return format.Weight{}, fmt.Errorf("bias data %d bytes for shape %v", len(w.Data), []int64(w.Shape))
	}
	out := make([]byte, m*n*4)
	switch {
	case numel == n:
		for i := 0; i < m; i++ {
			copy(out[i*n*4:], w.Data)
		}
	case numel == 1:
		for i := 0; i < m*n; i++ {
			copy(out[i*4:], w.Data)
		}
	default:
		return format.Weight{}, fmt.Errorf("bias shape %v cannot broadcast to [%d %d]", []int64(w.Shape), m, n)
	}
	nw := w
	nw.Shape = tensor.Shape{int64(m), int64(n)}
	nw.Data = out
	return nw, nil
}

type attrSet struct {
	ints    map[string]int64
	floats  map[string]float32
	strings map[string]string
	tensor  *onnxproto.TensorProto
}

func attrMap(node *onnxproto.NodeProto) attrSet {
	a := attrSet{ints: map[string]int64{}, floats: map[string]float32{}, strings: map[string]string{}}
	for _, at := range node.Attribute {
		if at.Name == nil {
			continue
		}
		switch {
		case at.I != nil:
			a.ints[*at.Name] = *at.I
		case at.F != nil:
			a.floats[*at.Name] = *at.F
		case at.S != nil:
			a.strings[*at.Name] = string(at.S)
		case at.T != nil:
			a.tensor = at.T
		}
	}
	return a
}

// valueInfoShape extracts a fixed tensor shape, or nil when the type is not
// a plain tensor. Symbolic dims are an error: the planner has no binding
// for them in this phase (ARCH §5.1).
func valueInfoShape(vi *onnxproto.ValueInfoProto) (tensor.Shape, error) {
	if vi.Type == nil || vi.Type.GetTensorType() == nil {
		return nil, nil
	}
	tt := vi.Type.GetTensorType()
	if tt.ElemType != nil && *tt.ElemType != int32(onnxproto.TensorProto_FLOAT) && *tt.ElemType != 0 {
		return nil, fmt.Errorf("dtype %d unsupported (F32 only)", *tt.ElemType)
	}
	if tt.Shape == nil {
		return nil, nil
	}
	sh := make(tensor.Shape, len(tt.Shape.Dim))
	for i, d := range tt.Shape.Dim {
		if p := d.GetDimParam(); p != "" {
			return nil, fmt.Errorf("symbolic dim %q unsupported", p)
		}
		// DimValue is a oneof: GetDimValue returns 0 both for an absent
		// value and a literal 0, which is a valid (empty) tensor extent.
		if d.GetValue() == nil {
			return nil, fmt.Errorf("symbolic dim at %d unsupported", i)
		}
		sh[i] = d.GetDimValue()
	}
	return sh, nil
}

// initializerWeight converts a FLOAT TensorProto into a format.Weight with
// owned float32 bytes. RawData is preferred; FloatData is encoded.
func initializerWeight(tp *onnxproto.TensorProto) (format.Weight, error) {
	name := ""
	if tp.Name != nil {
		name = *tp.Name
	}
	if tp.DataType == nil || *tp.DataType != int32(onnxproto.TensorProto_FLOAT) {
		dt := int32(-1)
		if tp.DataType != nil {
			dt = *tp.DataType
		}
		return format.Weight{}, fmt.Errorf("dtype %d unsupported (FLOAT only)", dt)
	}
	shape := make(tensor.Shape, len(tp.Dims))
	numel := int64(1)
	for i, d := range tp.Dims {
		shape[i] = d
		if d < 0 {
			return format.Weight{}, fmt.Errorf("negative dim %d", d)
		}
		if numel > math.MaxInt64/d && d != 0 {
			return format.Weight{}, fmt.Errorf("shape overflows int64")
		}
		numel *= d
	}
	var data []byte
	if len(tp.RawData) > 0 {
		data = append([]byte(nil), tp.RawData...)
	} else {
		data = make([]byte, len(tp.FloatData)*4)
		for i, v := range tp.FloatData {
			binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
		}
	}
	if int64(len(data)) != numel*4 {
		return format.Weight{}, fmt.Errorf("data %d bytes, want %d for shape %v", len(data), numel*4, []int64(shape))
	}
	return format.Weight{Name: name, DType: tensor.F32, Shape: shape, Data: data}, nil
}
