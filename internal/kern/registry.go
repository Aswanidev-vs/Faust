package kern

import (
	"errors"

	"faust/internal/ir"
)

// registry is the single source of truth for op → kernel dispatch. The
// scalar tier is always registered, so an op without a SIMD/native
// implementation still executes correctly (and stays the differential oracle
// for those tiers). Register is called from init and from Phase 4 tier
// installers; Lookup is the only read path used by the executor.
var registry = make(map[ir.OpID]KernelFunc, 10)

// Register installs fn for op. It errors on a nil function or a duplicate op:
// silently replacing a kernel would invalidate every differential test that
// assumes the scalar tier is the oracle.
func Register(op ir.OpID, fn KernelFunc) error {
	if fn == nil {
		return errors.New("kern: register: nil kernel for op " + string(op))
	}
	if _, exists := registry[op]; exists {
		return errors.New("kern: register: op already registered: " + string(op))
	}
	registry[op] = fn
	return nil
}

// Lookup returns the kernel for op, or false when the op has no CPU kernel.
// An unknown op is an import/plan error, never a runtime surprise (ARCH §5.2).
func Lookup(op ir.OpID) (KernelFunc, bool) {
	fn, ok := registry[op]
	return fn, ok
}

func init() {
	defaults := []struct {
		op ir.OpID
		fn KernelFunc
	}{
		{ir.OpMatVec, ScalarMatVec},
		{ir.OpMatMul, ScalarMatMul},
		{ir.OpAdd, ScalarAdd},
		{ir.OpMul, ScalarMul},
		{ir.OpRMSNorm, ScalarRMSNorm},
		{ir.OpLayerNorm, ScalarLayerNorm},
		{ir.OpSoftmax, ScalarSoftmax},
		{ir.OpRoPE, ScalarRoPE},
		{ir.OpSiLU, ScalarSiLU},
		{ir.OpGELU, ScalarGELU},
		{ir.OpRelu, ScalarRelu},
	}
	for _, d := range defaults {
		// init-time defaults cannot collide; a panic here means someone
		// registered the same op before kern's own init ran, which is a
		// programming error no caller should have to recover from.
		if err := Register(d.op, d.fn); err != nil {
			panic(err)
		}
	}
	// Phase 4: MatVec runs on the dot tier (scalar by default, SIMD under
	// GOEXPERIMENT=simd). ScalarMatVec stays exported as the oracle every
	// tier is differential-tested against, so this swap does not weaken the
	// oracle-first rule (docs/contract.md §3 rule 2).
	installTier(ir.OpMatVec, MatVecDot)
}

// installTier replaces an op's kernel with a faster tier. It is unexported
// and used only by this package's own tier installers: external code cannot
// silently displace the scalar oracle through Register.
func installTier(op ir.OpID, fn KernelFunc) {
	if fn == nil {
		panic("kern: installTier: nil kernel for op " + string(op))
	}
	registry[op] = fn
}
