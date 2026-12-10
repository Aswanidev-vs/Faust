//go:build goexperiment.simd

// Faust Phase-0 SIMD PoC.
//
// Requires GOEXPERIMENT=simd (Go 1.27+). Uses only the portable simd package
// plus, on amd64, simd/archsimd behind a build-tagged helper.
package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime"
	"time"

	"simd"
)

const (
	dotN     = 4096
	q8Blocks = 256
	q8Block  = 32
	matDim   = 1024
	dotTol   = 1e-3 // relative tolerance for float32 accumulation-order differences
)

func main() {
	fmt.Println("== Faust Phase-0 SIMD PoC ==")
	fmt.Printf("host: %s/%s\n", runtime.GOOS, runtime.GOARCH)
	fmt.Printf("simd.VectorBitSize() = %d\n", simd.VectorBitSize())
	fmt.Printf("simd.Emulated() = %v\n", simd.Emulated())
	fmt.Printf("simd.HasHardwareCarrylessMultiply() = %v\n", simd.HasHardwareCarrylessMultiply())

	feats := archFeatures()
	if len(feats) == 0 {
		fmt.Println("X86 feature matrix: n/a (archsimd X86 features exist only on amd64)")
	} else {
		fmt.Println("X86 feature matrix:")
		for _, f := range feats {
			fmt.Printf("  %-20s %v\n", f.name, f.ok)
		}
	}

	ok := true
	ok = runDot() && ok
	ok = runQ8_0() && ok
	ok = runMatVec() && ok

	if !ok {
		fmt.Println("RESULT: FAIL")
		os.Exit(1)
	}
	fmt.Println("RESULT: PASS")
}

func runDot() bool {
	r := rand.New(rand.NewSource(1))
	x := randFloats(r, dotN)
	y := randFloats(r, dotN)

	gotScalar := dotScalar(x, y)
	gotSIMD := dotSIMD(x, y)
	fmt.Printf("dot n=%d scalar=%.8f portable-simd=%.8f\n", dotN, gotScalar, gotSIMD)

	ok := closeEnough(gotScalar, gotSIMD, dotTol)
	if !ok {
		fmt.Fprintf(os.Stderr, "MISMATCH dot portable-simd: scalar=%.8f simd=%.8f\n", gotScalar, gotSIMD)
	}
	if gotArch, have := dotArch(x, y); have {
		fmt.Printf("dot archsimd=%.8f\n", gotArch)
		if !closeEnough(gotScalar, gotArch, dotTol) {
			fmt.Fprintf(os.Stderr, "MISMATCH dot archsimd: scalar=%.8f arch=%.8f\n", gotScalar, gotArch)
			ok = false
		}
	} else {
		fmt.Println("dot archsimd: n/a (AVX not available or not amd64)")
	}
	return ok
}

type q8BlockT struct {
	d  float32
	qs [q8Block]int8
}

func runQ8_0() bool {
	r := rand.New(rand.NewSource(2))
	blocks := make([]q8BlockT, q8Blocks)
	x := randFloats(r, q8Blocks*q8Block)
	for b := range blocks {
		blocks[b].d = r.Float32()*2 - 1
		for i := range blocks[b].qs {
			blocks[b].qs[i] = int8(r.Intn(255) - 127)
		}
	}

	gotScalar := dotQ8Scalar(blocks, x)
	gotSIMD := dotQ8SIMD(blocks, x)
	fmt.Printf("q8_0 blocks=%d scalar=%.8f simd=%.8f\n", q8Blocks, gotScalar, gotSIMD)
	if !closeEnough(gotScalar, gotSIMD, dotTol) {
		fmt.Fprintf(os.Stderr, "MISMATCH q8_0 dot: scalar=%.8f simd=%.8f\n", gotScalar, gotSIMD)
		return false
	}
	return true
}

func runMatVec() bool {
	r := rand.New(rand.NewSource(3))
	mat := randFloats(r, matDim*matDim)
	vec := randFloats(r, matDim)
	outScalar := make([]float32, matDim)
	outSIMD := make([]float32, matDim)

	// The Windows clock is too coarse for one matvec call, so each of the 3
	// timed runs repeats the call matReps times and reports per-call time.
	const matReps = 100
	scalarTimes := make([]time.Duration, 3)
	simdTimes := make([]time.Duration, 3)
	for k := 0; k < 3; k++ {
		t0 := time.Now()
		for r := 0; r < matReps; r++ {
			matVecScalar(outScalar, mat, vec, matDim)
		}
		scalarTimes[k] = time.Since(t0) / matReps

		t0 = time.Now()
		for r := 0; r < matReps; r++ {
			matVecSIMD(outSIMD, mat, vec, matDim)
		}
		simdTimes[k] = time.Since(t0) / matReps
	}

	maxRel := 0.0
	bad := -1
	for i := range outScalar {
		d := float64(math.Abs(float64(outScalar[i] - outSIMD[i])))
		rel := d / (1 + math.Abs(float64(outScalar[i])))
		if rel > maxRel {
			maxRel = rel
		}
		if !closeEnough(outScalar[i], outSIMD[i], dotTol) && bad < 0 {
			bad = i
		}
	}

	ms := median3(scalarTimes)
	md := median3(simdTimes)
	fmt.Printf("matvec %dx%d scalar median=%.3f ms simd median=%.3f ms speedup=%.2fx max-rel-err=%.3g\n",
		matDim, matDim, float64(ms)/1e6, float64(md)/1e6, float64(ms)/float64(md), maxRel)
	if bad >= 0 {
		fmt.Fprintf(os.Stderr, "MISMATCH matvec at row %d: scalar=%v simd=%v\n", bad, outScalar[bad], outSIMD[bad])
		return false
	}
	return true
}

func dotScalar(x, y []float32) float32 {
	var s float32
	for i := range x {
		s += x[i] * y[i]
	}
	return s
}

func dotSIMD(x, y []float32) float32 {
	lanes := simd.BroadcastFloat32s(0).Len()
	acc := simd.BroadcastFloat32s(0)
	n := len(x)
	i := 0
	for ; i+lanes <= n; i += lanes {
		acc = simd.LoadFloat32s(x[i:]).MulAdd(simd.LoadFloat32s(y[i:]), acc)
	}
	var buf [64]float32
	if lanes > len(buf) {
		panic("dotSIMD: lane count exceeds reduction buffer")
	}
	acc.Store(buf[:lanes])
	var s float32
	for j := 0; j < lanes; j++ {
		s += buf[j]
	}
	for ; i < n; i++ {
		s += x[i] * y[i]
	}
	return s
}

func dotQ8Scalar(blocks []q8BlockT, x []float32) float32 {
	var total float32
	for b, blk := range blocks {
		var s float32
		off := b * q8Block
		for i := 0; i < q8Block; i++ {
			s += float32(blk.qs[i]) * x[off+i]
		}
		total += blk.d * s
	}
	return total
}

// dotQ8SIMD dequantizes q*d into float32, then runs one vector dot product.
// The portable simd package has no int8 widening multiply-add, so the int8
// dequantization itself stays scalar.
func dotQ8SIMD(blocks []q8BlockT, x []float32) float32 {
	lanes := simd.BroadcastFloat32s(0).Len()
	var deq [q8Blocks * q8Block]float32
	n := 0
	for _, blk := range blocks {
		if n+q8Block > len(deq) {
			panic("dotQ8SIMD: dequant buffer too small")
		}
		for i := 0; i < q8Block; i++ {
			deq[n] = float32(blk.qs[i]) * blk.d
			n++
		}
	}

	acc := simd.BroadcastFloat32s(0)
	i := 0
	for ; i+lanes <= n; i += lanes {
		acc = simd.LoadFloat32s(deq[i:]).MulAdd(simd.LoadFloat32s(x[i:]), acc)
	}
	var buf [64]float32
	if lanes > len(buf) {
		panic("dotQ8SIMD: lane count exceeds reduction buffer")
	}
	acc.Store(buf[:lanes])
	var s float32
	for j := 0; j < lanes; j++ {
		s += buf[j]
	}
	for ; i < n; i++ {
		s += deq[i] * x[i]
	}
	return s
}

func matVecScalar(out, mat, vec []float32, n int) {
	for i := 0; i < n; i++ {
		row := mat[i*n : (i+1)*n]
		var s float32
		for j := 0; j < n; j++ {
			s += row[j] * vec[j]
		}
		out[i] = s
	}
}

func matVecSIMD(out, mat, vec []float32, n int) {
	lanes := simd.BroadcastFloat32s(0).Len()
	var buf [64]float32
	if lanes > len(buf) {
		panic("matVecSIMD: lane count exceeds reduction buffer")
	}
	for i := 0; i < n; i++ {
		row := mat[i*n : (i+1)*n]
		acc := simd.BroadcastFloat32s(0)
		j := 0
		for ; j+lanes <= n; j += lanes {
			acc = simd.LoadFloat32s(row[j:]).MulAdd(simd.LoadFloat32s(vec[j:]), acc)
		}
		acc.Store(buf[:lanes])
		var s float32
		for k := 0; k < lanes; k++ {
			s += buf[k]
		}
		for ; j < n; j++ {
			s += row[j] * vec[j]
		}
		out[i] = s
	}
}

func randFloats(r *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = r.Float32()*2 - 1
	}
	return s
}

func closeEnough(a, b float32, tol float64) bool {
	diff := math.Abs(float64(a - b))
	return diff <= tol*(1+math.Abs(float64(a)))
}

type feature struct {
	name string
	ok   bool
}

func median3(d []time.Duration) time.Duration {
	a, b, c := d[0], d[1], d[2]
	if a > b {
		a, b = b, a
	}
	if b > c {
		b, c = c, b
	}
	if a > b {
		b = a
	}
	return b
}
