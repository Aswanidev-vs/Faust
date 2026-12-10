package hw

import (
	"errors"
	"sync"
)

// GPUInfo is a plain-string device description: keeping it free of Vulkan types
// lets the default build report devices without importing Vulkan bindings.
type GPUInfo struct {
	Name          string `json:"name"`
	DriverVersion string `json:"driver_version"`
	APIVersion    string `json:"api_version"`
}

// VulkanProbe is the seam internal/vkbackend registers into. An interface here
// keeps Vulkan out of this package so the default build stays CPU-only.
type VulkanProbe interface {
	Devices() ([]GPUInfo, error)
}

// ErrVulkanUnavailable is reported rather than inventing devices when no probe
// is registered, in keeping with the project's "no invented facts" rule.
var ErrVulkanUnavailable = errors.New("hw: no Vulkan probe registered")

// errVulkanProbeRegistered is unexported because callers only need to know that
// installation failed; identifying the condition is for in-package tests.
var errVulkanProbeRegistered = errors.New("hw: Vulkan probe already registered")

var (
	vulkanMu    sync.RWMutex
	vulkanProbe VulkanProbe
)

// RegisterVulkanProbe installs p. A nil p clears the probe so shutdown paths and
// tests can restore the unregistered state; a second live probe is rejected
// instead of silently replacing one, which would make enumeration order-dependent.
func RegisterVulkanProbe(p VulkanProbe) error {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()

	if p == nil {
		vulkanProbe = nil
		return nil
	}
	if vulkanProbe != nil {
		return errVulkanProbeRegistered
	}
	vulkanProbe = p
	return nil
}

// VulkanDevices snapshots the registered probe's devices. The probe reference is
// captured under RLock and used after unlocking so a slow Devices call cannot
// stall registration and cannot deadlock by re-entering hw. The slice is copied
// so a caller mutating it cannot corrupt the probe's own state.
func VulkanDevices() ([]GPUInfo, error) {
	vulkanMu.RLock()
	p := vulkanProbe
	vulkanMu.RUnlock()

	if p == nil {
		return nil, ErrVulkanUnavailable
	}
	devices, err := p.Devices()
	if err != nil {
		return nil, err
	}
	return append([]GPUInfo(nil), devices...), nil
}
