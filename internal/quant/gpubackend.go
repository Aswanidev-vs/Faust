package quant

import (
	"errors"
	"sync"
)

// GPUWeight is an opaque device-resident weight handle returned by a
// GPUBackend upload. Release frees the device allocation; it must be called
// exactly once per successful upload.
type GPUWeight interface{ Release() }

// GPUBackend is the seam the optional Vulkan backend registers into. Keeping
// it here lets the session dispatch to GPU matvecs without importing Vulkan
// (mirroring how hw keeps Vulkan out of the default build). MatVec methods
// return false when the backend declines the operation, so the caller falls
// back to the CPU kernel.
type GPUBackend interface {
	UploadQ4_0(w []byte, rows, cols int) (GPUWeight, error)
	UploadQ6_K(w []byte, rows, cols int) (GPUWeight, error)
	MatVecQ4_0(h GPUWeight, dst, x []float32) bool
	MatVecQ6_K(h GPUWeight, dst, x []float32) bool
	// MatMul computes dst[t*rows+i] = dot(W[i], x[t*cols:(t+1)*cols]) for
	// all tokens in (ideally) one dispatch. It reports false when the
	// backend declines, so the caller falls back to per-token MatVec.
	MatMulQ4_0(h GPUWeight, dst, x []float32, tokens, rows, cols int) bool
	MatMulQ6_K(h GPUWeight, dst, x []float32, tokens, rows, cols int) bool
	BudgetBytes() int64
	DeviceName() string
}

// errGPUBackendRegistered is unexported because callers only need to know that
// installation failed; identifying the condition is for in-package tests.
var errGPUBackendRegistered = errors.New("quant: GPU backend already registered")

var (
	gpuMu      sync.RWMutex
	gpuBackend GPUBackend
)

// RegisterGPUBackend installs b. A nil b clears the backend so shutdown paths
// and tests can restore the unregistered state; a second live backend is
// rejected instead of silently replacing one, which would make execution
// order-dependent.
func RegisterGPUBackend(b GPUBackend) error {
	gpuMu.Lock()
	defer gpuMu.Unlock()

	if b == nil {
		gpuBackend = nil
		return nil
	}
	if gpuBackend != nil {
		return errGPUBackendRegistered
	}
	gpuBackend = b
	return nil
}

// GPU returns the registered backend, or nil when none is registered. The
// backend reference is captured under RLock so registration cannot race a
// dispatch in progress.
func GPU() GPUBackend {
	gpuMu.RLock()
	defer gpuMu.RUnlock()
	return gpuBackend
}
