//go:build goexperiment.simd

package main

import (
	"math/rand"
	"testing"
)

var (
	sinkF32 float32
	sinkVec []float32
)

func benchInputs() ([]float32, []float32) {
	r := rand.New(rand.NewSource(1))
	return randFloats(r, dotN), randFloats(r, dotN)
}

func BenchmarkDotScalar(b *testing.B) {
	x, y := benchInputs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sinkF32 = dotScalar(x, y)
	}
}

func BenchmarkDotSIMD(b *testing.B) {
	x, y := benchInputs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sinkF32 = dotSIMD(x, y)
	}
}

func BenchmarkDotArch(b *testing.B) {
	x, y := benchInputs()
	if _, ok := dotArch(x, y); !ok {
		b.Skip("archsimd not available")
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sinkF32, _ = dotArch(x, y)
	}
}

func BenchmarkQ8_0Scalar(b *testing.B) {
	r := rand.New(rand.NewSource(2))
	blocks := make([]q8BlockT, q8Blocks)
	x := randFloats(r, q8Blocks*q8Block)
	for i := range blocks {
		blocks[i].d = r.Float32()*2 - 1
		for j := range blocks[i].qs {
			blocks[i].qs[j] = int8(r.Intn(255) - 127)
		}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sinkF32 = dotQ8Scalar(blocks, x)
	}
}

func BenchmarkQ8_0SIMD(b *testing.B) {
	r := rand.New(rand.NewSource(2))
	blocks := make([]q8BlockT, q8Blocks)
	x := randFloats(r, q8Blocks*q8Block)
	for i := range blocks {
		blocks[i].d = r.Float32()*2 - 1
		for j := range blocks[i].qs {
			blocks[i].qs[j] = int8(r.Intn(255) - 127)
		}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sinkF32 = dotQ8SIMD(blocks, x)
	}
}

func BenchmarkMatVecScalar(b *testing.B) {
	r := rand.New(rand.NewSource(3))
	mat := randFloats(r, matDim*matDim)
	vec := randFloats(r, matDim)
	out := make([]float32, matDim)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		matVecScalar(out, mat, vec, matDim)
	}
	sinkVec = out
}

func BenchmarkMatVecSIMD(b *testing.B) {
	r := rand.New(rand.NewSource(3))
	mat := randFloats(r, matDim*matDim)
	vec := randFloats(r, matDim)
	out := make([]float32, matDim)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		matVecSIMD(out, mat, vec, matDim)
	}
	sinkVec = out
}
