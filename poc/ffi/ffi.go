//go:build windows

// ffi.go - shared bindings for the purego and CGO paths used by B1-B3.
//
// purego path: kernel.dll from this directory, loaded at run time.
// CGO path:    kernel.c is compiled directly into the test binary, so the
//              same C body is exercised without a DLL on the search path.
package ffi

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"syscall"
	"unsafe"

	"github.com/ebitengine/purego"
)

// Pure kernel functions, bound from kernel.dll via RegisterLibFunc.
var (
	pureEmptyCall func()
	pureDotI8     func(a, b *int8, n int64) int32
	pureCallCB    func(fn uintptr, arg, times int64) int64
	pureDotQ8_0   func(x, y unsafe.Pointer, nblocks int64) float32
)

var (
	loadOnce sync.Once
	loadErr  error
	dllPath  string
)

// dllDir is this source file's directory, so kernel.dll is found regardless
// of the working directory the test binary runs from.
func dllDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		return "."
	}
	return filepath.Dir(file)
}

// LoadKernel loads kernel.dll and binds its exports. Safe to call repeatedly;
// the first error is remembered and returned every time.
//
// purego has no Dlopen on Windows (dlfcn.go is Unix-only), so the handle comes
// from syscall.NewLazyDLL, which is LoadLibrary underneath; RegisterLibFunc
// then resolves each export with GetProcAddress.
func LoadKernel() error {
	loadOnce.Do(func() {
		dllPath = filepath.Join(dllDir(), "kernel.dll")
		if _, err := os.Stat(dllPath); err != nil {
			loadErr = fmt.Errorf("kernel.dll not found at %s (build it with: gcc -shared -O3 -o kernel.dll kernel.c): %w", dllPath, err)
			return
		}
		dll := syscall.NewLazyDLL(dllPath)
		if err := dll.Load(); err != nil {
			loadErr = fmt.Errorf("LoadLibrary(%s): %w", dllPath, err)
			return
		}
		handle := dll.Handle()
		for _, name := range []string{"empty_call", "dot_i8", "call_cb", "dot_q8_0"} {
			if err := dll.NewProc(name).Find(); err != nil {
				loadErr = fmt.Errorf("GetProcAddress(%s): %w", name, err)
				return
			}
		}
		purego.RegisterLibFunc(&pureEmptyCall, handle, "empty_call")
		purego.RegisterLibFunc(&pureDotI8, handle, "dot_i8")
		purego.RegisterLibFunc(&pureCallCB, handle, "call_cb")
		purego.RegisterLibFunc(&pureDotQ8_0, handle, "dot_q8_0")
	})
	return loadErr
}

// MustLoadKernel is LoadKernel for use at package init in main/tests.
func MustLoadKernel() {
	if err := LoadKernel(); err != nil {
		panic(err)
	}
}

// q8BlockBytes is the on-disk size of one Q8_0 block: half scale + 32 int8.
const q8BlockBytes = 34

// halfToFloat mirrors the C half_to_float in kernel.c exactly.
func halfToFloat(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := int((h >> 10) & 0x1f)
	mant := uint32(h & 0x3ff)
	if exp == 0 || exp == 31 {
		return 0
	}
	bits := sign | (uint32(exp+112) << 23) | (mant << 13)
	return math.Float32frombits(bits)
}

// dotQ8_0Scalar is the pure-Go reference implementation of dot_q8_0.
func dotQ8_0Scalar(x, y []byte, nblocks int) float32 {
	var acc float32
	for blk := 0; blk < nblocks; blk++ {
		xp := x[blk*q8BlockBytes:]
		yp := y[blk*q8BlockBytes:]
		xd := halfToFloat(uint16(xp[0]) | uint16(xp[1])<<8)
		yd := halfToFloat(uint16(yp[0]) | uint16(yp[1])<<8)
		var s int32
		for i := 0; i < 32; i++ {
			s += int32(int8(xp[2+i])) * int32(int8(yp[2+i]))
		}
		acc += float32(s) * xd * yd
	}
	return acc
}
