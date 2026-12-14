//go:build faust_vulkan

package vkbackend

import (
	"fmt"

	"faust/internal/hw"
	"faust/internal/quant"
	vk "github.com/bbredesen/go-vk"
)

// Probe is the device manager's read-only enumeration surface. It creates a
// short-lived instance per call and destroys it before returning, so the
// default runtime keeps no Vulkan state until a backend instance is requested.
type Probe struct{}

// Register installs Probe into the internal/hw facade. It errors when a probe
// is already registered (hw rejects silent replacement), and in that case it
// returns before touching GPU-backend registration.
//
// On probe success it also installs a lazy Vulkan GPU backend into quant.
// GPU registration failure is deliberately NOT propagated: the probe stays
// registered (so `faust devices` keeps working) and the CPU kernels remain
// the fallback, so a second live GPU backend (e.g. one installed by a test)
// must not make Register — and thus device enumeration — fail. Only a probe
// registration failure is returned, preserving the previous semantics.
func Register() error {
	if err := hw.RegisterVulkanProbe(Probe{}); err != nil {
		return err
	}
	_ = quant.RegisterGPUBackend(NewGPUBackend())
	return nil
}

// Devices lists the physical devices visible to the loader.
func (Probe) Devices() ([]hw.GPUInfo, error) {
	ver, err := vk.EnumerateInstanceVersion()
	if err != nil && err != vk.SUCCESS {
		return nil, fmt.Errorf("vkbackend: loader version: %w", err)
	}
	appInfo := vk.ApplicationInfo{
		PApplicationName:   "faust",
		ApplicationVersion: vk.MAKE_VERSION(0, 1, 0),
		PEngineName:        "faust",
		EngineVersion:      vk.MAKE_VERSION(0, 1, 0),
		// Never request more than enumeration needs; the loader rejects
		// instances newer than itself.
		ApiVersion: min(ver, vk.MAKE_VERSION(1, 0, 0)),
	}
	inst, r := vk.CreateInstance(&vk.InstanceCreateInfo{PApplicationInfo: &appInfo}, nil)
	if r != vk.SUCCESS {
		return nil, fmt.Errorf("vkbackend: CreateInstance: %w", r)
	}
	defer vk.DestroyInstance(inst, nil)

	pds, r := vk.EnumeratePhysicalDevices(inst)
	if r != vk.SUCCESS {
		return nil, fmt.Errorf("vkbackend: EnumeratePhysicalDevices: %w", r)
	}
	out := make([]hw.GPUInfo, 0, len(pds))
	for _, pd := range pds {
		p := vk.GetPhysicalDeviceProperties(pd)
		out = append(out, hw.GPUInfo{
			Name: p.DeviceName,
			APIVersion: fmt.Sprintf("%d.%d.%d",
				vk.API_VERSION_MAJOR(p.ApiVersion), vk.API_VERSION_MINOR(p.ApiVersion), vk.API_VERSION_PATCH(p.ApiVersion)),
			// Driver version encoding is vendor-specific; report the raw
			// value rather than inventing a scheme.
			DriverVersion: fmt.Sprintf("0x%08x", p.DriverVersion),
		})
	}
	return out, nil
}
