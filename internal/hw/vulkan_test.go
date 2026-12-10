package hw

import (
	"errors"
	"reflect"
	"sync"
	"testing"
)

// fakeVulkanProbe hands out its own slice so tests can detect whether
// VulkanDevices copied it instead of exposing probe-internal state.
type fakeVulkanProbe struct {
	devices []GPUInfo
	err     error
}

func (f *fakeVulkanProbe) Devices() ([]GPUInfo, error) {
	return f.devices, f.err
}

// resetVulkanProbe guarantees each test starts and ends with no probe, since the
// registry is package-global and tests share one process.
func resetVulkanProbe(t *testing.T) {
	t.Helper()
	if err := RegisterVulkanProbe(nil); err != nil {
		t.Fatalf("RegisterVulkanProbe(nil): %v", err)
	}
}

func TestVulkanDevicesUnregistered(t *testing.T) {
	resetVulkanProbe(t)
	t.Cleanup(func() { resetVulkanProbe(t) })

	if _, err := VulkanDevices(); !errors.Is(err, ErrVulkanUnavailable) {
		t.Fatalf("VulkanDevices() error = %v, want ErrVulkanUnavailable", err)
	}
}

func TestVulkanDevicesDefensiveCopy(t *testing.T) {
	resetVulkanProbe(t)
	t.Cleanup(func() { resetVulkanProbe(t) })

	want := []GPUInfo{
		{Name: "GTX 1650", DriverVersion: "1.0.0", APIVersion: "1.4.357"},
		{Name: "Radeon", DriverVersion: "2.0.0", APIVersion: "1.3.260"},
	}
	if err := RegisterVulkanProbe(&fakeVulkanProbe{devices: want}); err != nil {
		t.Fatalf("RegisterVulkanProbe: %v", err)
	}

	got, err := VulkanDevices()
	if err != nil {
		t.Fatalf("VulkanDevices: %v", err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("VulkanDevices() = %+v, want %+v", got, want)
	}

	got[0].Name = "mutated"
	got[1] = GPUInfo{Name: "overwritten"}

	again, err := VulkanDevices()
	if err != nil {
		t.Fatalf("second VulkanDevices: %v", err)
	}
	if !reflect.DeepEqual(again, want) {
		t.Fatalf("second VulkanDevices() = %+v, want %+v", again, want)
	}
	if want[0].Name != "GTX 1650" {
		t.Fatalf("probe's internal slice was mutated: %+v", want)
	}
}

func TestRegisterVulkanProbeDuplicateAndClear(t *testing.T) {
	resetVulkanProbe(t)
	t.Cleanup(func() { resetVulkanProbe(t) })

	first := &fakeVulkanProbe{devices: []GPUInfo{{Name: "first"}}}
	if err := RegisterVulkanProbe(first); err != nil {
		t.Fatalf("first RegisterVulkanProbe: %v", err)
	}
	if err := RegisterVulkanProbe(&fakeVulkanProbe{devices: []GPUInfo{{Name: "second"}}}); !errors.Is(err, errVulkanProbeRegistered) {
		t.Fatalf("duplicate RegisterVulkanProbe error = %v, want errVulkanProbeRegistered", err)
	}

	got, err := VulkanDevices()
	if err != nil {
		t.Fatalf("VulkanDevices after duplicate: %v", err)
	}
	if len(got) != 1 || got[0].Name != "first" {
		t.Fatalf("duplicate registration replaced the probe: %+v", got)
	}

	if err := RegisterVulkanProbe(nil); err != nil {
		t.Fatalf("RegisterVulkanProbe(nil): %v", err)
	}
	if _, err := VulkanDevices(); !errors.Is(err, ErrVulkanUnavailable) {
		t.Fatalf("VulkanDevices after clear = %v, want ErrVulkanUnavailable", err)
	}
}

func TestVulkanDevicesProbeError(t *testing.T) {
	resetVulkanProbe(t)
	t.Cleanup(func() { resetVulkanProbe(t) })

	boom := errors.New("probe failed")
	if err := RegisterVulkanProbe(&fakeVulkanProbe{err: boom}); err != nil {
		t.Fatalf("RegisterVulkanProbe: %v", err)
	}

	devices, err := VulkanDevices()
	if err != boom {
		t.Fatalf("VulkanDevices error = %v, want the probe's error %v unchanged", err, boom)
	}
	if devices != nil {
		t.Fatalf("VulkanDevices returned devices %+v alongside an error", devices)
	}
}

func TestVulkanProbeConcurrentAccess(t *testing.T) {
	resetVulkanProbe(t)
	t.Cleanup(func() { resetVulkanProbe(t) })

	// One shared probe whose Devices returns its own slice: without the defensive
	// copy, concurrent callers mutating the result would race under -race.
	shared := &fakeVulkanProbe{devices: []GPUInfo{{Name: "shared"}}}
	if err := RegisterVulkanProbe(shared); err != nil {
		t.Fatalf("RegisterVulkanProbe: %v", err)
	}

	const goroutines = 8
	const iterations = 100
	var wg sync.WaitGroup
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < iterations; i++ {
				devices, err := VulkanDevices()
				if err == nil {
					for j := range devices {
						devices[j].Name = "mutated"
					}
				} else if !errors.Is(err, ErrVulkanUnavailable) {
					t.Errorf("VulkanDevices error = %v", err)
				}
				if err := RegisterVulkanProbe(nil); err != nil {
					t.Errorf("RegisterVulkanProbe(nil): %v", err)
				}
				if err := RegisterVulkanProbe(shared); err != nil && !errors.Is(err, errVulkanProbeRegistered) {
					t.Errorf("RegisterVulkanProbe(shared): %v", err)
				}
			}
		}()
	}
	wg.Wait()
}
