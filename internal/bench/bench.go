// Package bench is Faust's end-to-end benchmark harness (ARCHITECTURE.md §14,
// docs/contract.md §5): it runs generation cases against a loaded model and
// emits the archived JSON result document. Metrics that the stdlib cannot
// measure portably (GPU utilization, peak RSS) stay zero rather than being
// invented; consumers must treat zero as "not measured".
package bench

import (
	"context"
	"runtime"
	"runtime/debug"
	"sort"
	"time"

	"faust"
	"faust/internal/hw"
)

// Machine is the mandatory machine profile: a result without it is not
// comparable (§14).
type Machine struct {
	CPU    string `json:"cpu"`
	RAMGB  int    `json:"ram_gb"`
	GPU    string `json:"gpu"`
	OS     string `json:"os"`
	Go     string `json:"go"`
	GitSHA string `json:"git_sha"`
}

// Case is one benchmark workload.
type Case struct {
	Name   string
	Prompt string
	MaxNew int
}

// Metrics is the per-run result block (§14 metric list).
type Metrics struct {
	LoadMS          float64 `json:"load_ms"`
	TTFTMS          float64 `json:"ttft_ms"`
	PromptTokPerS   float64 `json:"prompt_tok_per_s"`
	GenTokPerS      float64 `json:"gen_tok_per_s"`
	InterTokenMsP50 float64 `json:"inter_token_ms_p50"`
	PeakRSSMB       float64 `json:"peak_rss_mb"`
	PeakVRAMMB      float64 `json:"peak_vram_mb"`
	CpuPct          float64 `json:"cpu_pct"`
	GpuPct          float64 `json:"gpu_pct"`
	GCRuns          uint32  `json:"gc_runs"`
	AllocMBPerTok   float64 `json:"alloc_mb_per_tok"`
}

// Result is one archived JSON document.
type Result struct {
	Machine Machine `json:"machine"`
	Bench   string  `json:"bench"`
	Results Metrics `json:"results"`
	Reps    int     `json:"reps"`
	Median  bool    `json:"median"`
	Tokens  int     `json:"tokens"`
}

// MachineProfile probes the host. FAUST_CPU_MODEL overrides the CPU string
// (hw.Info never guesses a model name) and FAUST_GPU overrides the GPU list
// when a Vulkan probe is not registered.
func MachineProfile() Machine {
	c := hw.Info()
	gpu := "none"
	if gpus, err := hw.VulkanDevices(); err == nil && len(gpus) > 0 {
		gpu = gpus[0].Name
	}
	return Machine{
		CPU:    c.Model,
		RAMGB:  0, // stdlib has no portable physical-memory API; 0 = unknown
		GPU:    gpu,
		OS:     c.GOOS + "/" + c.GOARCH,
		Go:     runtime.Version(),
		GitSHA: vcsRevision(),
	}
}

// vcsRevision reads the VCS stamp the Go toolchain embeds at build time.
func vcsRevision() string {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return "unknown"
	}
	for _, s := range info.Settings {
		if s.Key == "vcs.revision" {
			return s.Value
		}
	}
	return "unknown"
}

// Run executes c reps times against m and returns the median result. loadMS
// is the time already spent loading the model (measured by the caller).
// Greedy sampling is used so reps are directly comparable.
func Run(ctx context.Context, m *faust.Model, c Case, reps int, loadMS float64) (Result, error) {
	if reps < 1 {
		reps = 1
	}
	if c.MaxNew <= 0 {
		c.MaxNew = 8
	}
	gens := make([]float64, 0, reps)
	ttfts := make([]float64, 0, reps)
	p50s := make([]float64, 0, reps)
	allocMB := make([]float64, 0, reps)
	var gcRuns uint32
	var tokens int

	for i := 0; i < reps; i++ {
		s, err := m.NewSession(faust.WithContextLength(c.MaxNew+64), faust.WithSampling(faust.Sampling{}))
		if err != nil {
			return Result{}, err
		}
		var memBefore, memAfter runtime.MemStats
		runtime.ReadMemStats(&memBefore)
		gcRuns = memAfter.NumGC // refreshed after the run below

		start := time.Now()
		var first time.Time
		var gaps []float64
		last := start
		count := 0
		err = s.Generate(ctx, c.Prompt, func(tok faust.Token) error {
			now := time.Now()
			if count == 0 {
				first = now
			} else {
				gaps = append(gaps, float64(now.Sub(last).Microseconds())/1000)
			}
			last = now
			count++
			return nil
		})
		elapsed := time.Since(start)
		s.Close()
		runtime.ReadMemStats(&memAfter)
		if err != nil {
			return Result{}, err
		}
		// Sub-tick runs would divide by zero and emit +Inf, which JSON
		// cannot encode; treat them as unmeasurable rather than fake a rate.
		if count == 0 || elapsed <= 0 {
			continue
		}
		tokens = count
		ttft := float64(first.Sub(start).Microseconds()) / 1000
		ttfts = append(ttfts, ttft)
		gens = append(gens, float64(count)/elapsed.Seconds())
		if len(gaps) > 0 {
			sort.Float64s(gaps)
			p50s = append(p50s, gaps[len(gaps)/2])
		} else {
			p50s = append(p50s, 0)
		}
		allocMB = append(allocMB, float64(memAfter.TotalAlloc-memBefore.TotalAlloc)/float64(count)/(1<<20))
		gcRuns = memAfter.NumGC - memBefore.NumGC
	}
	res := Result{
		Machine: MachineProfile(),
		Bench:   "B11",
		Results: Metrics{LoadMS: loadMS}, // measured by the caller, always known
		Reps:    reps,
		Median:  true,
		Tokens:  tokens,
	}
	if len(gens) == 0 {
		// Every rep finished inside one clock tick: rates are unmeasurable,
		// so they stay zero instead of being invented.
		return res, nil
	}
	sort.Float64s(gens)
	res.Results.TTFTMS = median(ttfts)
	res.Results.GenTokPerS = median(gens)
	res.Results.InterTokenMsP50 = median(p50s)
	res.Results.GCRuns = gcRuns
	res.Results.AllocMBPerTok = median(allocMB)
	return res, nil
}

func median(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	return s[len(s)/2]
}
