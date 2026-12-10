//go:build windows

// b3_data.go - Q8_0 test fixtures for B3, shared by main.go and the
// benchmarks. Deterministic (fixed seed), generated once at init.
package ffi

import "math/rand"

// B3ElementCounts are the element counts B3 exercises: one block and 128
// blocks of 32.
var B3ElementCounts = []int{32, 4096}

// B3Tensor is one pair of Q8_0 tensors plus the scalar reference result.
type B3Tensor struct {
	X, Y   []byte
	Blocks int
	Ref    float32 // dotQ8_0Scalar(X, Y, Blocks)
}

// B3Tensors maps element count -> fixture.
var B3Tensors = func() map[int]*B3Tensor {
	rng := rand.New(rand.NewSource(1))
	m := make(map[int]*B3Tensor, len(B3ElementCounts))
	for _, n := range B3ElementCounts {
		blocks := n / 32
		x := make([]byte, blocks*q8BlockBytes)
		y := make([]byte, blocks*q8BlockBytes)
		for blk := 0; blk < blocks; blk++ {
			// half scale 0x3c00 == 1.0: exercises the half->float conversion
			// without letting the scale dominate the int8 sum.
			x[blk*q8BlockBytes], x[blk*q8BlockBytes+1] = 0x00, 0x3c
			y[blk*q8BlockBytes], y[blk*q8BlockBytes+1] = 0x00, 0x3c
			for i := 0; i < 32; i++ {
				x[blk*q8BlockBytes+2+i] = byte(int8(rng.Intn(255) - 127))
				y[blk*q8BlockBytes+2+i] = byte(int8(rng.Intn(255) - 127))
			}
		}
		m[n] = &B3Tensor{X: x, Y: y, Blocks: blocks, Ref: dotQ8_0Scalar(x, y, blocks)}
	}
	return m
}()

// B3Name is the benchmark sub-name for an element count.
func B3Name(n int) string {
	switch n {
	case 32:
		return "n32"
	case 4096:
		return "n4096"
	}
	return "n"
}
