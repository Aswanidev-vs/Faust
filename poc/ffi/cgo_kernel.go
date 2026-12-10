//go:build windows && cgo

// cgo_kernel.go - CGO path for B1-B3. Links kernel.o (built from kernel.c with
// `gcc -O3 -c kernel.c -o kernel.o`), so the exact same C body runs here and
// through kernel.dll in the purego path.
package ffi

/*
#cgo CFLAGS: -O3 -I${SRCDIR}
#cgo LDFLAGS: -L${SRCDIR} -lkernel
#include <stdint.h>
#include <stddef.h>

void    empty_call(void);
int64_t call_cb(int64_t (*fn)(int64_t), int64_t arg, int64_t times);
int32_t dot_i8(const int8_t *a, const int8_t *b, int64_t n);
float   dot_q8_0(const void *x, const void *y, int64_t nblocks);

// call_cb_ptr bridges the uintptr callback address: cgo maps call_cb's function
// pointer parameter to *[0]byte, so the cast happens here in C.
static int64_t call_cb_ptr(uintptr_t fn, int64_t arg, int64_t times) {
    return call_cb((int64_t (*)(int64_t))fn, arg, times);
}
*/
import "C"

import (
	"unsafe"

	"github.com/ebitengine/purego"
)

// CGOAvailable reports whether the CGO path was compiled in.
const CGOAvailable = true

// HasCGO is CGOAvailable as a value usable in if/for conditions.
var HasCGO = CGOAvailable

// CGOEmptyCall calls the C empty_call through cgo. No C helper wrapper is
// needed: the declared prototype is called directly from the preamble.
func CGOEmptyCall() {
	C.empty_call()
}

// CGODotI8 calls dot_i8 through cgo.
func CGODotI8(a, b []int8) int32 {
	if len(a) == 0 {
		return 0
	}
	return int32(C.dot_i8((*C.int8_t)(unsafe.Pointer(&a[0])), (*C.int8_t)(unsafe.Pointer(&b[0])), C.int64_t(len(a))))
}

// CGOCallCB calls call_cb through cgo, passing a purego callback pointer.
func CGOCallCB(fn uintptr, arg, times int64) int64 {
	return int64(C.call_cb_ptr(C.uintptr_t(fn), C.int64_t(arg), C.int64_t(times)))
}

// CGODotQ8_0 calls dot_q8_0 through cgo.
func CGODotQ8_0(x, y []byte, nblocks int) float32 {
	return float32(C.dot_q8_0(unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), C.int64_t(nblocks)))
}

// NewCallback returns a C-callable pointer to fn. Kept here so both build
// modes share one definition site of the callback API.
func NewCallback(fn func(int64) int64) uintptr {
	return purego.NewCallback(fn)
}
