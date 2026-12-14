// Command faust is the CLI: inspect models, list devices, and run inference.
// It is a thin shell over the public faust API plus read-only internal format
// helpers; no inference logic lives here.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"faust"
	"faust/internal/format"
	"faust/internal/format/ggufx"
	"faust/internal/format/hfconfig"
	"faust/internal/format/safetensors"
	"faust/internal/hw"
	"faust/internal/mmapx"
	"faust/internal/session"

	"github.com/spf13/cobra"
)

// version is overridden at build time via -ldflags "-X main.version=...".
var version = "v0.2.1"

func main() {
	if err := newRootCmd().Execute(); err != nil {
		fmt.Fprintln(os.Stderr, "faust:", err)
		os.Exit(1)
	}
}

// logo is the CLI wordmark. It is plain ASCII-art block text (no ANSI color)
// so it renders identically in every terminal, redirect and CI log.
const logo = `
    ███████╗ █████╗ ██╗   ██╗ ███████╗ ████████╗
    ██╔════╝██╔══██╗██║   ██║ ██╔════╝ ╚══██╔══╝
    █████╗  ███████║██║   ██║ ███████╗    ██║
    ██╔══╝  ██╔══██║██║   ██║ ╚════██║    ██║
    ██║     ██║  ██║╚██████╔╝ ███████║    ██║
    ╚═╝     ╚═╝  ╚═╝ ╚═════╝  ╚══════╝    ╚═╝
`

func newRootCmd() *cobra.Command {
	root := &cobra.Command{
		Use:   "faust",
		Short: "Faust: Go inference engine (models, devices, generation)",
		Long: logo + `
Faust is a pure-Go inference engine: GGUF/Safetensors/ONNX import, a graph
IR, scalar+SIMD CPU kernels, and an optional Vulkan backend.

  faust inspect <model>   validate a model container and print its structure
  faust run <model>       stream generated text
  faust devices           list CPU and Vulkan devices`,
		Version:       version,
		SilenceUsage:  true,
		SilenceErrors: true,
	}
	root.AddCommand(newVersionCmd(), newDevicesCmd(), newInspectCmd(), newRunCmd(), newTuneCmd(), newManCmd())
	return root
}

func newVersionCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "version",
		Short: "Print the version and host platform",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			c := hw.Info()
			fmt.Fprintf(cmd.OutOrStdout(), "faust %s (%s/%s)\n", version, c.GOOS, c.GOARCH)
			return nil
		},
	}
}

func newDevicesCmd() *cobra.Command {
	var asJSON bool
	cmd := &cobra.Command{
		Use:   "devices",
		Short: "List CPU and Vulkan devices",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			out := cmd.OutOrStdout()
			c := hw.Info()
			devices := []map[string]string{{"kind": "cpu", "name": fmt.Sprintf("%s/%s, %d logical CPUs", c.GOOS, c.GOARCH, c.NumCPU)}}
			if gpus, err := hw.VulkanDevices(); err != nil {
				if !errors.Is(err, hw.ErrVulkanUnavailable) {
					fmt.Fprintf(out, "vulkan probe error: %v\n", err)
				}
			} else {
				for _, g := range gpus {
					devices = append(devices, map[string]string{
						"kind": "vulkan", "name": g.Name, "api": g.APIVersion, "driver": g.DriverVersion,
					})
				}
			}
			if asJSON {
				enc := json.NewEncoder(out)
				enc.SetIndent("", "  ")
				return enc.Encode(devices)
			}
			for _, d := range devices {
				if d["kind"] == "cpu" {
					fmt.Fprintf(out, "CPU: %s\n", d["name"])
				} else {
					fmt.Fprintf(out, "Vulkan: %s (api %s, driver %s)\n", d["name"], d["api"], d["driver"])
				}
			}
			if len(devices) == 1 {
				fmt.Fprintln(out, "Vulkan: unavailable (build with -tags faust_vulkan, or `make vulkan`)")
			}
			return nil
		},
	}
	cmd.Flags().BoolVar(&asJSON, "json", false, "emit machine-readable JSON")
	return cmd
}

// sniffPath reads a bounded head and classifies the container.
func sniffPath(path string) (format.Kind, error) {
	f, err := os.Open(path)
	if err != nil {
		return format.Unknown, err
	}
	defer f.Close()
	head := make([]byte, 32)
	n, _ := f.Read(head)
	return format.Sniff(head[:n]), nil
}

func modelArchitecture(path string) (string, error) {
	kind, err := sniffPath(path)
	if err != nil {
		return "", err
	}
	switch kind {
	case format.GGUF:
		g, err := ggufx.Open(path, ggufx.Limits{})
		if err != nil {
			return "", err
		}
		defer g.Close()
		return g.Arch(), nil
	case format.Safetensors:
		data, err := os.ReadFile(filepath.Join(filepath.Dir(path), "config.json"))
		if err != nil {
			return "", err
		}
		cfg, err := hfconfig.Load(data)
		if err != nil {
			return "", err
		}
		return cfg.ModelType, nil
	default:
		return "", nil
	}
}

func lfm3Prompt(prompt string, think bool) string {
	thinking := "<think>"
	if !think {
		thinking = "<think></think>"
	}
	return "<|startoftext|><|im_start|>user\n" + prompt +
		"<|im_end|>\n<|im_start|>assistant\n" + thinking
}

func preparePrompt(arch, prompt string, think bool) string {
	if arch != "lfm3" || strings.Contains(prompt, "<|im_start|>") {
		return prompt
	}
	return lfm3Prompt(prompt, think)
}

func terminalInput(r io.Reader) bool {
	f, ok := r.(*os.File)
	if !ok {
		return false
	}
	info, err := f.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

func runSpinner() func() {
	frames := []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}
	stop := make(chan struct{})
	done := make(chan struct{})
	start := time.Now()
	go func() {
		defer close(done)
		for i := 0; ; i++ {
			select {
			case <-stop:
				return
			default:
			}
			fmt.Fprintf(os.Stderr, "\r\x1b[K  %s loading model… %.1fs", frames[i%len(frames)], time.Since(start).Seconds())
			select {
			case <-stop:
				return
			case <-time.After(100 * time.Millisecond):
			}
		}
	}()
	return func() {
		close(stop)
		<-done
		fmt.Fprint(os.Stderr, "\r\x1b[K")
	}
}

func runSpinnerGen(start time.Time) func() {
	frames := []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; ; i++ {
			select {
			case <-stop:
				return
			default:
			}
			fmt.Fprintf(os.Stderr, "\r\x1b[K  %s generating… %.1fs  (prefill)", frames[i%len(frames)], time.Since(start).Seconds())
			select {
			case <-stop:
				return
			case <-time.After(100 * time.Millisecond):
			}
		}
	}()
	return func() {
		close(stop)
		<-done
		fmt.Fprint(os.Stderr, "\r\x1b[K")
	}
}

func readPrompt(in io.Reader, out io.Writer, showMarker bool) (string, error) {
	if showMarker {
		if _, err := fmt.Fprint(out, "> "); err != nil {
			return "", err
		}
	}
	line, err := bufio.NewReader(in).ReadString('\n')
	line = strings.TrimSuffix(line, "\n")
	line = strings.TrimSuffix(line, "\r")
	if err != nil && !errors.Is(err, io.EOF) {
		return "", err
	}
	if strings.TrimSpace(line) == "" {
		if errors.Is(err, io.EOF) {
			return "", io.EOF
		}
		return "", fmt.Errorf("prompt cannot be empty")
	}
	return line, nil
}

func newInspectCmd() *cobra.Command {
	var showNames bool
	cmd := &cobra.Command{
		Use:   "inspect <model>",
		Short: "Validate a model container and print its structure",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			out := cmd.OutOrStdout()
			path := args[0]
			kind, err := sniffPath(path)
			if err != nil {
				return err
			}
			switch kind {
			case format.GGUF:
				g, err := ggufx.Open(path, ggufx.Limits{})
				if err != nil {
					return err
				}
				defer g.Close()
				names := g.Names()
				fmt.Fprintf(out, "format: GGUF\narchitecture: %s\ntensors: %d\n", g.Arch(), len(names))
				if showNames {
					for _, n := range names {
						fmt.Fprintf(out, "  %s\n", n)
					}
				}
			case format.Safetensors:
				mapped, err := mmapx.Open(path, -1)
				if err != nil {
					return err
				}
				defer mapped.Close()
				st, err := safetensors.Open(mapped.Bytes())
				if err != nil {
					return err
				}
				fmt.Fprintf(out, "format: Safetensors\ntensors: %d\n", len(st.Names()))
				if showNames {
					for _, n := range st.Names() {
						fmt.Fprintf(out, "  %s\n", n)
					}
				}
				if cfgData, err := os.ReadFile(filepath.Join(filepath.Dir(path), "config.json")); err == nil {
					if cfg, err := hfconfig.Load(cfgData); err == nil {
						fmt.Fprintf(out, "config: model_type=%s hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d\n",
							cfg.ModelType, cfg.HiddenSize, cfg.NumHiddenLayers, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.VocabSize)
					}
				}
			case format.Pickle:
				return fmt.Errorf("%s: %w (convert .pt/.bin offline first)", path, format.ErrPickle)
			default:
				return fmt.Errorf("%s: unrecognized model container", path)
			}
			return nil
		},
	}
	cmd.Flags().BoolVar(&showNames, "names", false, "list every tensor name")
	return cmd
}

func newRunCmd() *cobra.Command {
	var prompt string
	var maxNew int
	var ctxLen int
	var threads, blockTokens int
	var memoryBudget int64
	var gcPercent int
	var gpuLayers int
	var quiet bool
	var think bool
	var verbose bool
	var sampling faust.Sampling
	cmd := &cobra.Command{
		Use:   "run <model>",
		Short: "Generate text from a model (streams tokens to stdout)",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			out := cmd.OutOrStdout()
			arch, err := modelArchitecture(args[0])
			if err != nil {
				return err
			}
			runInteractive := !cmd.Flags().Changed("prompt") && terminalInput(cmd.InOrStdin())
			var promptCh = make(chan string, 1)
			var promptErrCh = make(chan error, 1)
			if runInteractive {
				reader := bufio.NewReader(cmd.InOrStdin())
				go func() {
					for {
						fmt.Fprint(out, "> ")
						line, err := reader.ReadString('\n')
						line = strings.TrimSuffix(line, "\n")
						line = strings.TrimSuffix(line, "\r")
						if strings.TrimSpace(line) == "" {
							if err != nil && errors.Is(err, io.EOF) {
								promptErrCh <- io.EOF
								return
							}
							continue
						}
						promptCh <- line
						return
					}
				}()
			}

			// Ctrl-C cancels generation between kernel steps.
			ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
			defer stop()

			engOpts := []faust.Option{}
			if memoryBudget > 0 {
				engOpts = append(engOpts, faust.WithMemoryBudget(memoryBudget))
			}
			if gcPercent > 0 {
				engOpts = append(engOpts, faust.WithGCPercent(gcPercent))
			}
			if cmd.Flags().Changed("gpu-layers") {
				engOpts = append(engOpts, faust.WithGPUOffloadLayers(gpuLayers))
			}
			eng, err := faust.Open(engOpts...)
			if err != nil {
				return err
			}
			var stopSpinner func()
			type loadResult struct {
				model *faust.Model
				err   error
			}
			loadCh := make(chan loadResult, 1)
			if !quiet {
				stopSpinner = runSpinner()
			}
			go func() {
				m, err := eng.LoadModel(ctx, args[0])
				loadCh <- loadResult{model: m, err: err}
			}()
			var m *faust.Model
			select {
			case res := <-loadCh:
				if stopSpinner != nil {
					stopSpinner()
				}
				if res.err != nil {
					return res.err
				}
				m = res.model
			case <-ctx.Done():
				if stopSpinner != nil {
					stopSpinner()
				}
				return ctx.Err()
			}
			defer m.Close()
			sessOpts := []faust.SessionOption{faust.WithContextLength(ctxLen), faust.WithSampling(sampling)}
			if threads > 0 {
				sessOpts = append(sessOpts, faust.WithThreads(threads))
			}
			if blockTokens > 0 {
				sessOpts = append(sessOpts, faust.WithKVBlockTokens(blockTokens))
			}
			s, err := m.NewSession(sessOpts...)
			if err != nil {
				return err
			}
			defer s.Close()

			if !quiet {
				fmt.Fprintf(cmd.ErrOrStderr(), "faust: model loaded (%s)\n", arch)
			}

			if !quiet {
				// Effective settings, defaults included, on stderr so stdout
				// stays pure generated text. A silent run would leave users
				// guessing which context/thread/memory policy applied.
				effThreads := threads
				if effThreads <= 0 {
					effThreads = session.DefaultThreads()
				}
				effBlock := blockTokens
				if effBlock <= 0 {
					effBlock = 16 // kvcache.DefaultBlockTokens
				}
				budget := "unset"
				if memoryBudget > 0 {
					budget = strconv.FormatInt(memoryBudget, 10) + " bytes"
				}
				gc := "default"
				if gcPercent > 0 {
					gc = strconv.Itoa(gcPercent)
				}
				fmt.Fprintf(cmd.ErrOrStderr(),
					"faust: context=%d threads=%d kv-block-tokens=%d temp=%.2f top-k=%d top-p=%.2f seed=%d memory-budget=%s gc-percent=%s\n"+
						"      (defaults shown; override with flags, see `faust run --help`, or --quiet to silence)\n",
					ctxLen, effThreads, effBlock, sampling.Temperature, sampling.TopK, sampling.TopP, sampling.Seed, budget, gc)
			}

			genPrompt := prompt
			if !cmd.Flags().Changed("prompt") {
				if runInteractive {
					select {
					case line := <-promptCh:
						genPrompt = line
					case perr := <-promptErrCh:
						return fmt.Errorf("read prompt: %w", perr)
					case <-ctx.Done():
						return ctx.Err()
					}
				} else {
					interactive := terminalInput(cmd.InOrStdin())
					input, readErr := readPrompt(cmd.InOrStdin(), out, interactive)
					if readErr == nil {
						genPrompt = input
					} else if !errors.Is(readErr, io.EOF) {
						return fmt.Errorf("read prompt: %w", readErr)
					} else if interactive {
						return fmt.Errorf("read prompt: no prompt provided")
					} else {
						genPrompt = "Hello"
					}
				}
			}
			genPrompt = preparePrompt(arch, genPrompt, think)
			if verbose {
				fmt.Fprintf(cmd.ErrOrStderr(), "faust: architecture=%s think=%v verbose=%v prompt=%q\n", arch, think, verbose, genPrompt)
			}

			inTokens, err := s.CountTokens(genPrompt)
			if err != nil {
				return err
			}

			// The public Generate is open-ended; the CLI's token budget is
			// enforced by a sentinel the callback returns at the limit.
			limit := errors.New("token limit reached")
			errOut := cmd.ErrOrStderr()
			start := time.Now()
			var first time.Time
			count := 0
			var genStopSpinner func()
			if !quiet {
				genStopSpinner = runSpinnerGen(start)
			}
			err = s.Generate(ctx, genPrompt, func(tok faust.Token) error {
				if genStopSpinner != nil {
					genStopSpinner()
					genStopSpinner = nil
				}
				if _, werr := fmt.Fprint(out, tok.Text); werr != nil {
					return werr
				}
				count++
				if count == 1 {
					first = time.Now()
				}
				if !quiet {
					// Realtime line: TTFT first, then generation rate since the
					// first token (prompt processing is excluded from tok/s).
					elapsed := time.Since(first)
					tps := 0.0
					if count > 1 && elapsed > 0 {
						tps = float64(count-1) / elapsed.Seconds()
					}
					// \x1b[K clears the rest of the line: without it, a shorter
					// update leaves the previous line's tail on screen.
					fmt.Fprintf(errOut, "\r\x1b[K  ttft=%s tokens=%d tok/s=%.1f",
						first.Sub(start).Round(time.Millisecond), count, tps)
				}
				if maxNew > 0 && count >= maxNew {
					return limit
				}
				return nil
			})
			fmt.Fprintln(out)
			if !quiet {
				elapsed := time.Since(start)
				genElapsed := time.Since(first)
				tps := 0.0
				if count > 1 && genElapsed > 0 {
					tps = float64(count-1) / genElapsed.Seconds()
				}
				fmt.Fprintf(errOut, "\r  in=%d out=%d total=%d ttft=%s tok/s=%.1f elapsed=%s\n",
					inTokens, count, inTokens+count, first.Sub(start).Round(time.Millisecond),
					tps, elapsed.Round(time.Millisecond))
			}
			if errors.Is(err, limit) || (err != nil && ctx.Err() != nil) {
				return nil
			}
			return err
		},
	}
	cmd.Flags().StringVarP(&prompt, "prompt", "p", "", "prompt text (omit to read one line after `> ` in a terminal)")
	cmd.Flags().IntVar(&maxNew, "max-new", 32, "maximum tokens to generate (0 = until context is full)")
	cmd.Flags().IntVar(&ctxLen, "context", 512, "session context length (prompt + generated)")
	cmd.Flags().Float64Var(&sampling.Temperature, "temp", 0.8, "sampling temperature (0 = greedy)")
	cmd.Flags().IntVar(&sampling.TopK, "top-k", 40, "top-k filter (0 = disabled)")
	cmd.Flags().Float64Var(&sampling.TopP, "top-p", 0.95, "top-p (nucleus) filter (1 = disabled)")
	cmd.Flags().Int64Var(&sampling.Seed, "seed", 1, "random seed for reproducible sampling")
	cmd.Flags().IntVar(&threads, "threads", 0, "MatVec worker count (0 = auto: NumCPU capped at 16; 1 = single-threaded)")
	cmd.Flags().IntVar(&blockTokens, "block-tokens", 0, "KV cache block size in tokens (0 = default 16)")
	cmd.Flags().Int64Var(&memoryBudget, "memory-budget", 0, "soft Go heap limit in bytes (0 = leave unset)")
	cmd.Flags().IntVar(&gcPercent, "gc-percent", 0, "heap growth target override (0 = default policy)")
	cmd.Flags().IntVar(&gpuLayers, "gpu-layers", 0, "GPU-offload last N layers (built with faust_vulkan; -1 = all fitting VRAM, 0 = CPU only)")
	cmd.Flags().BoolVar(&quiet, "quiet", false, "suppress the effective-settings line on stderr")
	cmd.Flags().BoolVar(&think, "think", true, "enable model thinking/reasoning output")
	cmd.Flags().BoolVar(&verbose, "verbose", false, "print verbose diagnostics")
	return cmd
}
