//go:build faust_vulkan

package vkbackend

import (
	"errors"
	"testing"

	"faust/internal/hw"
)

func TestProbeDevices(t *testing.T) {
	devs, err := Probe{}.Devices()
	if err != nil {
		t.Skipf("Vulkan loader/instance unavailable here: %v", err)
	}
	if len(devs) == 0 {
		t.Skip("no Vulkan physical devices")
	}
	for i, d := range devs {
		if d.Name == "" || d.APIVersion == "" || d.DriverVersion == "" {
			t.Errorf("device %d incomplete: %+v", i, d)
		}
	}
}

func TestRegisterIntoHW(t *testing.T) {
	if err := hw.RegisterVulkanProbe(nil); err != nil {
		t.Fatal(err)
	}
	if err := Register(); err != nil {
		t.Fatalf("Register: %v", err)
	}
	t.Cleanup(func() {
		if err := hw.RegisterVulkanProbe(nil); err != nil {
			t.Errorf("cleanup: %v", err)
		}
	})
	if err := Register(); err == nil {
		t.Fatal("duplicate Register accepted")
	}
	devs, err := hw.VulkanDevices()
	if err != nil {
		if errors.Is(err, hw.ErrVulkanUnavailable) {
			t.Fatal("probe registered but hw reports unavailable")
		}
		t.Skipf("Vulkan unavailable here: %v", err)
	}
	_ = devs
}
