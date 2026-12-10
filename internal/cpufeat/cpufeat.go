// Package cpufeat detects host CPU instruction-set features for kernel
// dispatch (ARCHITECTURE.md §7.2). It wraps golang.org/x/sys/cpu behind a
// Detector seam so a richer backend (e.g. klauspost/cpuid/v2) can be swapped in
// later without touching callers. It never imports simd/archsimd: those stay in
// internal/kern.
package cpufeat

import (
	"fmt"
	"os"
	"runtime"
	"sync"

	"golang.org/x/sys/cpu"
)

// Features is a snapshot of the host CPU capabilities Faust kernels dispatch on.
// Every bit is populated only from golang.org/x/sys/cpu fields that exist in the
// pinned v0.51.0 API; anything that source cannot prove stays false or "unknown".
type Features struct {
	// Intel reports that the x86/Intel-style SIMD feature block applies
	// (GOARCH amd64 or 386). It says nothing about the vendor: AMD CPUs
	// implement the same ISA (see Vendor).
	Intel bool
	// AMD64 reports GOARCH == "amd64" (x86-64).
	AMD64 bool
	// ARM64 reports GOARCH == "arm64".
	ARM64 bool

	AVX      bool // X86.HasAVX
	AVX2     bool // X86.HasAVX2
	AVX512F  bool // X86.HasAVX512F
	AVX512BW bool // X86.HasAVX512BW
	FMA3     bool // X86.HasFMA (x/sys names the FMA3 instructions just "FMA")
	AVXVNNI  bool // X86.HasAVXVNNI
	SSE42    bool // X86.HasSSE42
	NEON     bool // ARM64.HasASIMD (Advanced SIMD is the architectural name for NEON)
	SVE2     bool // ARM64.HasSVE2

	// LogicalCPUs is runtime.NumCPU(): logical processors usable by this
	// process (OS-affinity aware). GOMAXPROCS may differ.
	LogicalCPUs int
	// Vendor is best-effort: x/sys/cpu exposes no vendor string, so it comes
	// from FAUST_CPU_VENDOR or is "unknown". It is never guessed from feature bits.
	Vendor string
}

// HasAVX2Plus reports whether 256-bit AVX2 kernels (AVX2 with FMA) can run, or
// better (AVX-512F implies the AVX2 register state).
func (f Features) HasAVX2Plus() bool {
	return f.AVX512F || (f.AVX2 && f.FMA3)
}

// String renders the full feature set, including false flags, so logs and bench
// JSON are self-describing.
func (f Features) String() string {
	return fmt.Sprintf(
		"cpu: arch=%s intel=%t amd64=%t arm64=%t cpus=%d vendor=%s | avx=%t avx2=%t avx512f=%t avx512bw=%t fma3=%t avxvnni=%t sse42=%t neon=%t sve2=%t",
		runtime.GOARCH, f.Intel, f.AMD64, f.ARM64, f.LogicalCPUs, f.Vendor,
		f.AVX, f.AVX2, f.AVX512F, f.AVX512BW, f.FMA3, f.AVXVNNI, f.SSE42, f.NEON, f.SVE2,
	)
}

// Detector is the seam for alternative CPU-feature backends (e.g.
// klauspost/cpuid/v2 if AMX/AVX10/X64-level detail ever proves necessary).
type Detector interface {
	Detect() Features
}

type xsysDetector struct{}

func (xsysDetector) Detect() Features { return Detect() }

// Default is the process-wide detector backed by golang.org/x/sys/cpu.
var Default Detector = xsysDetector{}

func detect() Features {
	f := Features{
		Intel:       runtime.GOARCH == "amd64" || runtime.GOARCH == "386",
		AMD64:       runtime.GOARCH == "amd64",
		ARM64:       runtime.GOARCH == "arm64",
		LogicalCPUs: runtime.NumCPU(),
		Vendor:      envOr("FAUST_CPU_VENDOR", "unknown"),
	}
	// x/sys/cpu folds OS XSAVE/XCR0 support into HasAVX, HasAVX2, HasAVX512F
	// and HasAVX512BW (cpu_x86.go), so these are safe to dispatch on directly.
	f.AVX = cpu.X86.HasAVX
	f.AVX2 = cpu.X86.HasAVX2
	f.AVX512F = cpu.X86.HasAVX512F
	f.AVX512BW = cpu.X86.HasAVX512BW
	f.SSE42 = cpu.X86.HasSSE42
	// HasFMA and HasAVXVNNI carry no OS-state check in x/sys; they can only
	// execute when the wider register state they build on is enabled.
	f.FMA3 = cpu.X86.HasFMA && cpu.X86.HasAVX
	f.AVXVNNI = cpu.X86.HasAVXVNNI && cpu.X86.HasAVX2
	f.NEON = cpu.ARM64.HasASIMD
	f.SVE2 = cpu.ARM64.HasSVE2
	return f
}

var cached = sync.OnceValue(detect)

// Detect returns the host's CPU features. The probe runs once per process.
func Detect() Features { return cached() }

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
