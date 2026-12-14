//go:build faust_vulkan

package session

import (
	"context"
	"testing"

	"faust/internal/hw"
	"faust/internal/quant"
	"faust/internal/vkbackend"
)

// TestGPUOffloadMatchesCPU loads the tiny Q4_0 LFM3 model, offloads it to the
// Vulkan backend, and requires greedy generation to match a CPU-only load of
// the same store token-for-token. It skips when no Vulkan device/backend is
// available on this host.
func TestGPUOffloadMatchesCPU(t *testing.T) {
	// Start from a clean registry so a stale registration cannot mask a
	// missing backend, and always clear on the way out.
	_ = quant.RegisterGPUBackend(nil)
	_ = hw.RegisterVulkanProbe(nil)
	defer func() {
		_ = quant.RegisterGPUBackend(nil)
		_ = hw.RegisterVulkanProbe(nil)
	}()
	if err := vkbackend.Register(); err != nil {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if quant.GPU() == nil {
		t.Skip("no GPU backend registered by vkbackend (device unavailable)")
	}

	_, q4Store := qptStores(t)
	cfg := qptCfg()

	ids := make([]int, 10)
	for i := range ids {
		ids[i] = (i*7 + 3) % qptVocab
	}

	mGPU, err := LoadModel(cfg, q4Store)
	if err != nil {
		t.Fatal(err)
	}
	defer mGPU.Close()
	layers, bytes, err := mGPU.OffloadGPULayers(-1)
	if err != nil {
		t.Fatalf("OffloadGPULayers(-1): %v", err)
	}
	if layers <= 0 {
		t.Fatalf("OffloadGPULayers(-1) offloaded %d layers (%d bytes), want > 0", layers, bytes)
	}

	// A sequential step after offload exercises the GPU MatVec dispatch.
	stepSess, err := NewSession(mGPU, nil, Sampling{Temperature: 0, Seed: 1}, 256)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := stepSess.step(ids[0]); err != nil {
		t.Fatalf("step after offload: %v", err)
	}
	stepSess.Close()

	generate := func(m *Model) []int {
		t.Helper()
		s, err := NewSession(m, nil, Sampling{Temperature: 0, Seed: 1}, 256)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		out, err := s.GenerateIDs(context.Background(), ids[:10], 8, nil)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}

	gpuIDs := generate(mGPU)

	mCPU, err := LoadModel(cfg, q4Store)
	if err != nil {
		t.Fatal(err)
	}
	defer mCPU.Close()
	cpuIDs := generate(mCPU)

	if len(gpuIDs) != 8 || len(cpuIDs) != 8 {
		t.Fatalf("greedy len gpu=%d cpu=%d, want 8 (gpu=%v cpu=%v)", len(gpuIDs), len(cpuIDs), gpuIDs, cpuIDs)
	}
	for i := range gpuIDs {
		if gpuIDs[i] != cpuIDs[i] {
			t.Fatalf("greedy[%d] gpu=%d cpu=%d (gpu=%v cpu=%v)", i, gpuIDs[i], cpuIDs[i], gpuIDs, cpuIDs)
		}
	}

	// Close releases the GPU handles; a second Close is a no-op, not a
	// double-release panic.
	if err := mGPU.Close(); err != nil {
		t.Fatal(err)
	}
	if err := mGPU.Close(); err != nil {
		t.Fatal(err)
	}
}
