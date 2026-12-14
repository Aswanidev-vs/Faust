// Package native binds the optional AVX2 quantized matvec kernels built from
// csrc/faustkern.c.
//
// The kernels follow llama.cpp's ggml vec_dot design: the Go side hands
// over float activations, the C side quantizes them once into int8 blocks
// (Q8_0 per 32 values, Q8_K per 256) and dots the compressed weights
// against those codes with integer maddubs/madd instructions, applying
// block scales to the finished integer sums. That keeps the decode hot
// path free of per-element float weight conversion.
//
// The shared library is loaded at run time through purego, so nothing links
// against it and no cgo is involved. Every entry point reports false instead
// of failing when the library is absent, its ABI does not match this build, or
// the CPU lacks the extensions the kernels were compiled for; callers then
// keep the pure-Go kernels in internal/quant (which implement the same
// quantized-activation algorithm scalarly). That keeps the default build
// working on machines without a C toolchain and on every other GOOS/GOARCH.
package native

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"
)

// abiVersion must match FAUST_KERN_ABI in csrc/faustkern.c. A mismatch means
// the library next to the binary was built from older sources, so the native
// path is disabled rather than trusted to have compatible layouts.
const abiVersion = 3

// Activation scratch layouts, shared with csrc/faustkern.c:
// Q8_0 block = f32 d + qs[32] (36 B); Q8_K block = f32 d + qs[256] +
// bsums[16]int16 (292 B).
const (
	q8BlockBytes  = 36
	q8KBlockBytes = 292
)

var (
	// Bound by openLib. All take flat pointers and 32-bit dims to match
	// the C prototypes exactly. Each matvec quantizes the float
	// activations into the act scratch inside the same call, so one
	// purego crossing serves a whole matvec.
	q4_0MatVecFn func(dst, w, x, act uintptr, rows, cols int32)
	q8_0MatVecFn func(dst, w, x, act uintptr, rows, cols int32)
	q6KMatVecFn  func(dst, w, x, act uintptr, rows, cols int32)
	loaded       bool
	loadNote     string
	scratchPool  = sync.Pool{New: func() any { b := make([]byte, 0); return &b }}
)

// scratch returns a buffer of at least need bytes from the pool and the
// pool slot to return it to. Quantized activations are per-call scratch:
// the C quantizer rewrites every block for the given cols, so a reused
// buffer's stale tail is never read.
func scratch(need int) ([]byte, *[]byte) {
	p := scratchPool.Get().(*[]byte)
	if cap(*p) < need {
		*p = make([]byte, need)
	}
	return (*p)[:need], p
}

func releaseScratch(p *[]byte) { scratchPool.Put(p) }

func init() {
	if !platformSupported {
		loadNote = "no native kernels for " + runtime.GOOS + "/" + runtime.GOARCH
		return
	}
	if !cpuSupported() {
		loadNote = "cpu lacks avx2/fma/f16c"
		return
	}
	path, err := findLib()
	if err != nil {
		loadNote = err.Error()
		return
	}
	if err := openLib(path); err != nil {
		loadNote = fmt.Sprintf("%s: %v", path, err)
		return
	}
	loaded = true
}

// Available reports whether the native kernels are loaded and usable.
func Available() bool { return loaded }

// Note explains why the native kernels are unavailable; it is empty when they
// are available. It is meant for diagnostics, not for control flow.
func Note() string { return loadNote }

// Q4_0MatVec computes dst[i] = dot(dequant(W[i]), x) for rows quantized Q4_0
// rows of cols values, and reports whether the native kernel handled it.
//
// Dimensions and capacities are re-checked here because the C side cannot
// report an error: a caller that passes a short slice must fall through to the
// Go kernel, never read past its buffer.
func Q4_0MatVec(dst []float32, w []byte, x []float32, rows, cols int) bool {
	return loaded && runMat(q4_0MatVecFn, dst, w, x, rows, cols, 32, q8BlockBytes)
}

// Q8_0MatVec is Q4_0MatVec for Q8_0 rows.
func Q8_0MatVec(dst []float32, w []byte, x []float32, rows, cols int) bool {
	return loaded && runMat(q8_0MatVecFn, dst, w, x, rows, cols, 32, q8BlockBytes)
}

// Q6_KMatVec is Q4_0MatVec for Q6_K rows, where cols is a multiple of 256
// and activations are quantized to Q8_K blocks.
func Q6_KMatVec(dst []float32, w []byte, x []float32, rows, cols int) bool {
	return loaded && runMat(q6KMatVecFn, dst, w, x, rows, cols, 256, q8KBlockBytes)
}

func runMat(fn func(dst, w, x, act uintptr, rows, cols int32),
	dst []float32, w []byte, x []float32, rows, cols, blockValues, actBytes int) bool {
	if fn == nil || rows <= 0 || cols <= 0 || cols%blockValues != 0 {
		return false
	}
	if rows > math.MaxInt32 || cols > math.MaxInt32 {
		return false
	}
	if len(dst) < rows || len(w) == 0 || len(x) < cols {
		return false
	}
	act, hold := scratch(cols / blockValues * actBytes)
	fn(uintptr(unsafe.Pointer(&dst[0])), uintptr(unsafe.Pointer(&w[0])), uintptr(unsafe.Pointer(&x[0])), uintptr(unsafe.Pointer(&act[0])), int32(rows), int32(cols))
	runtime.KeepAlive(dst)
	runtime.KeepAlive(w)
	runtime.KeepAlive(x)
	runtime.KeepAlive(act)
	releaseScratch(hold)
	return true
}

// findLib locates the shared library. FAUST_NATIVE_LIB wins, then the
// directory of the running executable (how a shipped build finds it), then
// csrc/ beside this source file (how `go test` and `go run` find it, since the
// test binary and `go run` keep source-relative paths on a dev machine).
func findLib() (string, error) {
	if p := os.Getenv("FAUST_NATIVE_LIB"); p != "" {
		if _, err := os.Stat(p); err != nil {
			return "", fmt.Errorf("FAUST_NATIVE_LIB: %w", err)
		}
		return p, nil
	}
	var tried []string
	try := func(candidate string) (string, bool) {
		if candidate == "" {
			return "", false
		}
		tried = append(tried, candidate)
		if _, err := os.Stat(candidate); err == nil {
			return candidate, true
		}
		return "", false
	}
	if exe, err := os.Executable(); err == nil {
		if p, ok := try(filepath.Join(filepath.Dir(exe), libFileName)); ok {
			return p, nil
		}
	}
	if _, file, _, ok := runtime.Caller(0); ok {
		if p, ok := try(filepath.Join(filepath.Dir(file), "csrc", libFileName)); ok {
			return p, nil
		}
	}
	return "", fmt.Errorf("%s not found (tried %v); build it with `make native`", libFileName, tried)
}
