// Package onnxproto holds the Go bindings generated from onnx.proto
// (SPDX-License-Identifier: Apache-2.0, upstream onnx/onnx). The .proto
// source is vendored next to the generated code so regeneration is a local
// step, not a network fetch:
//
//	protoc -I . --go_out=. --go_opt=paths=source_relative \
//	  --go_opt=Monnx.proto=faust/internal/format/onnxproto onnx.proto
//
// Faust code must treat these types as wire types only; the supported
// surface is internal/format/onnxfront.
package onnxproto
