//go:build windows

// b3_bench_test.go - B3: Q8_0 dot product, n=32 and n=4096 elements (1 and 128
// blocks of 32), through three paths:
//
//	scalar : pure-Go reference (dotQ8_0Scalar)
//	purego : dot_q8_0 in kernel.dll
//	CGO    : dot_q8_0 compiled into the binary (cgo build only)
//
// Correctness is asserted, not assumed: every benchmark validates its result
// against the scalar reference, and TestB3DotI8CrossCheck ties the scalar
// reference back to the independent int8 dot product.
package ffi

import (
	"testing"
	"unsafe"
)

func BenchmarkB3Q8_0Scalar(b *testing.B) {
	for _, n := range B3ElementCounts {
		t := B3Tensors[n]
		b.Run(B3Name(n), func(b *testing.B) {
			b.ReportAllocs()
			var got float32
			for i := 0; i < b.N; i++ {
				got = dotQ8_0Scalar(t.X, t.Y, t.Blocks)
			}
			if got != t.Ref {
				b.Fatalf("scalar dot = %v, want %v", got, t.Ref)
			}
		})
	}
}

func BenchmarkB3Q8_0Purego(b *testing.B) {
	MustLoadKernel()
	for _, n := range B3ElementCounts {
		t := B3Tensors[n]
		b.Run(B3Name(n), func(b *testing.B) {
			// Correctness before timing: the C path must match the Go reference.
			if got := pureDotQ8_0(unsafe.Pointer(&t.X[0]), unsafe.Pointer(&t.Y[0]), int64(t.Blocks)); got != t.Ref {
				b.Fatalf("purego dot_q8_0 = %v, want scalar %v", got, t.Ref)
			}
			b.ReportAllocs()
			var got float32
			for i := 0; i < b.N; i++ {
				got = pureDotQ8_0(unsafe.Pointer(&t.X[0]), unsafe.Pointer(&t.Y[0]), int64(t.Blocks))
			}
			if got != t.Ref {
				b.Fatalf("purego dot = %v, want %v", got, t.Ref)
			}
		})
	}
}

func BenchmarkB3Q8_0CGO(b *testing.B) {
	if !HasCGO {
		b.Skip("CGO_ENABLED=0: cgo path not compiled in")
	}
	for _, n := range B3ElementCounts {
		t := B3Tensors[n]
		b.Run(B3Name(n), func(b *testing.B) {
			if got := CGODotQ8_0(t.X, t.Y, t.Blocks); got != t.Ref {
				b.Fatalf("cgo dot_q8_0 = %v, want scalar %v", got, t.Ref)
			}
			b.ReportAllocs()
			var got float32
			for i := 0; i < b.N; i++ {
				got = CGODotQ8_0(t.X, t.Y, t.Blocks)
			}
			if got != t.Ref {
				b.Fatalf("cgo dot = %v, want %v", got, t.Ref)
			}
		})
	}
}

// TestB3DotI8CrossCheck validates the scalar Q8_0 reference against dot_i8:
// with unit scales the float result must equal the integer dot product.
func TestB3DotI8CrossCheck(t *testing.T) {
	MustLoadKernel()
	t2 := B3Tensors[32]
	var want int32
	for i := 0; i < 32; i++ {
		want += int32(int8(t2.X[2+i])) * int32(int8(t2.Y[2+i]))
	}
	if got := pureDotI8((*int8)(unsafe.Pointer(&t2.X[2])), (*int8)(unsafe.Pointer(&t2.Y[2])), 32); got != want {
		t.Fatalf("dot_i8 = %d, want %d", got, want)
	}
	if got := dotQ8_0Scalar(t2.X, t2.Y, 1); got != float32(want) {
		t.Fatalf("scalar q8_0 with unit scale = %v, want dot_i8 %d", got, want)
	}
	if HasCGO {
		if got := CGODotI8(bytesToInt8(t2.X[2:34]), bytesToInt8(t2.Y[2:34])); got != want {
			t.Fatalf("cgo dot_i8 = %d, want %d", got, want)
		}
	}
}

func bytesToInt8(b []byte) []int8 {
	out := make([]int8, len(b))
	for i, v := range b {
		out[i] = int8(v)
	}
	return out
}
