//go:build goexperiment.simd && amd64

package main

import "simd/archsimd"

func archFeatures() []feature {
	return []feature{
		{"AVX", archsimd.X86.AVX()},
		{"AVX2", archsimd.X86.AVX2()},
		{"AVX512", archsimd.X86.AVX512()},
		{"AVX512BITALG", archsimd.X86.AVX512BITALG()},
		{"AVX512GFNI", archsimd.X86.AVX512GFNI()},
		{"AVX512VAES", archsimd.X86.AVX512VAES()},
		{"AVX512VBMI", archsimd.X86.AVX512VBMI()},
		{"AVX512VBMI2", archsimd.X86.AVX512VBMI2()},
		{"AVX512VNNI", archsimd.X86.AVX512VNNI()},
		{"AVX512VPCLMULQDQ", archsimd.X86.AVX512VPCLMULQDQ()},
		{"AVX512VPOPCNTDQ", archsimd.X86.AVX512VPOPCNTDQ()},
		{"AVXAES", archsimd.X86.AVXAES()},
		{"AVXVNNI", archsimd.X86.AVXVNNI()},
		{"FMA", archsimd.X86.FMA()},
		{"SHA", archsimd.X86.SHA()},
		{"VAES", archsimd.X86.VAES()},
	}
}

// dotArch uses 256-bit AVX2 vectors when available, otherwise 128-bit vectors
// on any AVX-capable CPU. Returns false when archsimd cannot be used.
func dotArch(x, y []float32) (float32, bool) {
	if !archsimd.X86.AVX() {
		return 0, false
	}
	if archsimd.X86.AVX2() {
		return dotArch256(x, y), true
	}
	return dotArch128(x, y), true
}

func dotArch256(x, y []float32) float32 {
	acc := archsimd.BroadcastFloat32x8(0)
	n := len(x)
	i := 0
	for ; i+8 <= n; i += 8 {
		acc = archsimd.LoadFloat32x8(x[i:]).MulAdd(archsimd.LoadFloat32x8(y[i:]), acc)
	}
	var buf [8]float32
	acc.StoreArray(&buf)
	var s float32
	for j := 0; j < 8; j++ {
		s += buf[j]
	}
	for ; i < n; i++ {
		s += x[i] * y[i]
	}
	return s
}

func dotArch128(x, y []float32) float32 {
	acc := archsimd.BroadcastFloat32x4(0)
	n := len(x)
	i := 0
	for ; i+4 <= n; i += 4 {
		acc = archsimd.LoadFloat32x4(x[i:]).MulAdd(archsimd.LoadFloat32x4(y[i:]), acc)
	}
	var buf [4]float32
	acc.StoreArray(&buf)
	var s float32
	for j := 0; j < 4; j++ {
		s += buf[j]
	}
	for ; i < n; i++ {
		s += x[i] * y[i]
	}
	return s
}
