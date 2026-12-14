//go:build (linux || darwin) && amd64

package native

import (
	"fmt"

	"github.com/ebitengine/purego"
	"golang.org/x/sys/cpu"
)

const (
	platformSupported = true
	libFileName       = "libfaustkern.so"
)

// cpuSupported requires every extension the kernels are compiled with.
// Executing an AVX2 instruction without it is a fault, so the check is
// mandatory rather than advisory.
func cpuSupported() bool {
	return cpu.X86.HasAVX2 && cpu.X86.HasFMA && cpu.X86.HasF16C
}

// matvecFn calls a C matvec through purego.SyscallN with a resolved
// address (see bind_windows_amd64.go for why RegisterLibFunc is avoided).
func matvecFn(addr uintptr) func(dst, w, x, act uintptr, rows, cols int32) {
	return func(dst, w, x, act uintptr, rows, cols int32) {
		purego.SyscallN(addr, dst, w, x, act, uintptr(rows), uintptr(cols))
	}
}

// openLib maps the library into the process and binds its exports.
// Symbols are resolved with Dlsym up front so a stale library missing
// new exports disables the native path instead of faulting at call time.
func openLib(path string) error {
	handle, err := purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		return err
	}
	addr := func(name string) (uintptr, error) {
		a, err := purego.Dlsym(handle, name)
		if err != nil {
			return 0, fmt.Errorf("symbol %s: %w", name, err)
		}
		return a, nil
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
