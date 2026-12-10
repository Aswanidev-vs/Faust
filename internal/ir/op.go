package ir

// OpID names a graph operation. It is the registry key shared with
// internal/kern: an op with no kernel is an import error, not a runtime
// surprise (ARCHITECTURE.md §5.2).
type OpID string

// Phase 1 operator set, plus Relu (added for the Phase 6 ONNX frontend,
// where Relu is ubiquitous in transformer graphs).
const (
	OpMatMul    OpID = "MatMul"
	OpMatVec    OpID = "MatVec"
	OpAdd       OpID = "Add"
	OpMul       OpID = "Mul"
	OpRMSNorm   OpID = "RMSNorm"
	OpLayerNorm OpID = "LayerNorm"
	OpSoftmax   OpID = "Softmax"
	OpRoPE      OpID = "RoPE"
	OpSiLU      OpID = "SiLU"
	OpGELU      OpID = "GELU"
	OpRelu      OpID = "Relu"
)
