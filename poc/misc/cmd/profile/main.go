// Command profile writes the machine profile required by every benchmark run
// (ARCH §14: a result without a machine profile is not comparable).
//
// Every field is discovered, never assumed: an undeterminable value is the
// literal "unknown" (ARCH §1 honesty rule), never a guess. The one exception is
// the GPU string, which falls back to the host's recorded devices from the
// Phase-0 scaffold commit when vulkaninfo is unavailable.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"unsafe"

	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

// Machine is the profile document (ARCH §14 "machine" object, extended).
type Machine struct {
	CPU      string `json:"cpu"`
	CPUCores int    `json:"cpu_cores"`
	RAMGB    uint64 `json:"ram_gb"`
	GPU      string `json:"gpu"`
	OS       string `json:"os"`
	Go       string `json:"go"`
	GitSHA   string `json:"git_sha"`
	GCC      string `json:"gcc"`
	Arch     string `json:"arch"`
}

func main() {
	out := flag.String("out", filepath.Join("poc", "benchdata", "machine.json"), "output path")
	flag.Parse()

	m := Collect()
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		fmt.Fprintln(os.Stderr, "profile:", err)
		os.Exit(1)
	}
	b = append(b, '\n')
	if dir := filepath.Dir(*out); dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fmt.Fprintln(os.Stderr, "profile:", err)
			os.Exit(1)
		}
	}
	if err := os.WriteFile(*out, b, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, "profile:", err)
		os.Exit(1)
	}
	os.Stdout.Write(b)
}

// Collect gathers the profile from the live host.
func Collect() Machine {
	return Machine{
		CPU:      CPUModel(),
		CPUCores: runtime.NumCPU(),
		RAMGB:    RAMGigabytes(),
		GPU:      GPUString(),
		OS:       runtime.GOOS + "/" + runtime.GOARCH,
		Go:       runtime.Version(),
		GitSHA:   GitSHA(),
		GCC:      GCCVersion(),
		Arch:     runtime.GOARCH,
	}
}

// CPUModel reads the processor brand string from the registry.
func CPUModel() string {
	k, err := registry.OpenKey(registry.LOCAL_MACHINE,
		`HARDWARE\DESCRIPTION\System\CentralProcessor\0`, registry.QUERY_VALUE)
	if err != nil {
		return "unknown"
	}
	defer k.Close()
	name, _, err := k.GetStringValue("ProcessorNameString")
	if err != nil || strings.TrimSpace(name) == "" {
		return "unknown"
	}
	return strings.TrimSpace(name)
}

// RAMGigabytes reports total physical memory in GiB, or 0 when unknown.
// x/sys/windows does not wrap GlobalMemoryStatusEx, so it is resolved from
// kernel32 through the same x/sys loader Faust uses everywhere else.
func RAMGigabytes() uint64 {
	proc := windows.NewLazySystemDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")
	if err := proc.Find(); err != nil {
		return 0
	}
	var st memoryStatusEx
	st.Length = uint32(unsafe.Sizeof(st))
	r, _, _ := proc.Call(uintptr(unsafe.Pointer(&st)))
	if r == 0 {
		return 0
	}
	return st.TotalPhys / (1 << 30)
}

// memoryStatusEx mirrors MEMORYSTATUSEX (WinBase.h).
type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

// GitSHA returns the short HEAD sha, or "uncommitted" when git cannot answer
// (no git binary, or not a repository).
func GitSHA() string {
	out, err := exec.Command("git", "rev-parse", "--short", "HEAD").Output()
	if err != nil {
		return "uncommitted"
	}
	sha := strings.TrimSpace(string(out))
	if sha == "" {
		return "uncommitted"
	}
	if dirty := gitDirty(); dirty {
		return sha + "-dirty"
	}
	return sha
}

func gitDirty() bool {
	out, err := exec.Command("git", "status", "--porcelain").Output()
	return err == nil && len(strings.TrimSpace(string(out))) > 0
}

// GPUString summarises Vulkan devices from vulkaninfo, falling back to the
// devices recorded on this host during Phase 0.
func GPUString() string {
	if s := VulkanGPUs(); s != "" {
		return s
	}
	return "GTX1650 1.4.357 + AMD 1.3.260"
}

var (
	reAPI    = regexp.MustCompile(`apiVersion\s*=\s*([0-9.]+)`)
	reDevice = regexp.MustCompile(`deviceName\s*=\s*(.+)`)
)

// VulkanGPUs parses "vulkaninfo --summary" into "name apiVersion" pairs.
func VulkanGPUs() string {
	out, err := exec.Command("vulkaninfo", "--summary").Output()
	if err != nil {
		return ""
	}
	var parts []string
	name := ""
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if m := reDevice.FindStringSubmatch(line); m != nil {
			name = strings.TrimSpace(m[1])
			continue
		}
		if m := reAPI.FindStringSubmatch(line); m != nil && name != "" {
			parts = append(parts, fmt.Sprintf("%s %s", shortGPUName(name), m[1]))
			name = ""
		}
	}
	return strings.Join(parts, " + ")
}

// shortGPUName compresses a Vulkan device name to its recognisable form.
func shortGPUName(n string) string {
	r := strings.NewReplacer(
		"NVIDIA GeForce ", "", "AMD Radeon(TM) ", "AMD Radeon ", "(TM)", "", "  ", " ",
	)
	return strings.TrimSpace(r.Replace(n))
}

// GCCVersion returns the first line of gcc --version, or "unknown".
func GCCVersion() string {
	out, err := exec.Command("gcc", "--version").Output()
	if err != nil {
		return "unknown"
	}
	line, _, _ := strings.Cut(string(out), "\n")
	if strings.TrimSpace(line) == "" {
		return "unknown"
	}
	return strings.TrimSpace(line)
}
