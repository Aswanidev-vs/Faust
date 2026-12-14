//go:build windows && amd64

package native

import (
	"fmt"
	"syscall"

	"github.com/ebitengine/purego"
	"golang.org/x/sys/cpu"
)

const (
	platformSupported = true
	libFileName       = "faustkern.dll"
)

// cpuSupported requires every extension the kernels are compiled with.
// Executing an AVX2 instruction without it is a fault, so the check is
// mandatory rather than advisory.
func cpuSupported() bool {
	return cpu.X86.HasAVX2 && cpu.X86.HasFMA && cpu.X86.HasF16C
}

// matvecFn calls a C matvec through purego.SyscallN with a resolved
// address. RegisterLibFunc (reflect.MakeFunc marshaling) silently
// dropped the first call to each function in this binary layout — the
// call returned without writing the outputs — so the binding uses
// SyscallN directly, which calls correctly from the first invocation.
func matvecFn(addr uintptr) func(dst, w, x, act uintptr, rows, cols int32) {
	return func(dst, w, x, act uintptr, rows, cols int32) {
		purego.SyscallN(addr, dst, w, x, act, uintptr(rows), uintptr(cols))
	}
}

// openLib maps the library into the process and binds its exports.
//
// purego's Dlopen is Unix-only (dlfcn.go), so the handle comes from
// LoadLibrary via syscall.NewLazyDLL and addresses come from
// GetProcAddress via LazyProc. Every name is Resolved with Find first so
// a missing symbol is a load error, not a fault at call time.
func openLib(path string) error {
	dll := syscall.NewLazyDLL(path)
	if err := dll.Load(); err != nil {
		return err
	}
	addr := func(name string) (uintptr, error) {
		proc := dll.NewProc(name)
		if err := proc.Find(); err != nil {
			return 0, fmt.Errorf("symbol %s: %w", name, err)
		}
		return proc.Addr(), nil
	}
	abiAddr, err := addr("faust_abi")
	if err != nil {
		return err
	}
	r1, _, _ := purego.SyscallN(abiAddr)
	if got := int32(r1); got != abiVersion {
		return fmt.Errorf("abi %d, want %d (rebuild with `make native`)", got, abiVersion)
	}
	for _, bind := range []struct {
		name string
		fn   *func(dst, w, x, act uintptr, rows, cols int32)
	}{
		{"faust_q4_0_matvec", &q4_0MatVecFn},
		{"faust_q8_0_matvec", &q8_0MatVecFn},
		{"faust_q6_k_matvec", &q6KMatVecFn},
	} {
		a, err := addr(bind.name)
		if err != nil {
			return err
		}
		*bind.fn = matvecFn(a)
	}
	return nil
}
