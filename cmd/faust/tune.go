package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"

	"faust/internal/format"
	"faust/internal/format/ggufx"
	"faust/internal/format/hfconfig"
	"faust/internal/format/safetensors"
	"faust/internal/mmapx"
	"github.com/spf13/cobra"
)

// modelMeta is the dimension subset the sizing estimates need. Zero means the
// container did not reveal the value; estimates then fall back to a warning
// rather than inventing a number.
type modelMeta struct {
	Arch      string
	Layers    int
	Heads     int
	KVHeads   int
	Hidden    int
	Inter     int
	Vocab     int
	Tensors   int
	FileBytes int64
}

func metaInt(v any) int {
	switch x := v.(type) {
	case int:
		return x
	case int32:
		return int(x)
	case int64:
		return int(x)
	case uint32:
		return int(x)
	case uint64:
		return int(x)
	case float32:
		return int(x)
	case float64:
		return int(x)
	}
	return 0
}

func readModelMeta(path string) (*modelMeta, error) {
	kind, err := sniffPath(path)
	if err != nil {
		return nil, err
	}
	mm := &modelMeta{}
	if fi, err := os.Stat(path); err == nil {
		mm.FileBytes = fi.Size()
	}
	switch kind {
	case format.GGUF:
		g, err := ggufx.Open(path, ggufx.Limits{})
		if err != nil {
			return nil, err
		}
		defer g.Close()
		mm.Arch = g.Arch()
		mm.Tensors = len(g.Names())
		get := func(key string) any { v, _ := g.Meta(key); return v }
		mm.Layers = metaInt(get("llama.block_count"))
		mm.Heads = metaInt(get("llama.attention.head_count"))
		mm.KVHeads = metaInt(get("llama.attention.head_count_kv"))
		mm.Hidden = metaInt(get("llama.embedding_length"))
		mm.Inter = metaInt(get("llama.feed_forward_length"))
		if toks, ok := get("tokenizer.ggml.tokens").([]string); ok {
			mm.Vocab = len(toks)
		}
	case format.Safetensors:
		mapped, err := mmapx.Open(path, -1)
		if err != nil {
			return nil, err
		}
		defer mapped.Close()
		st, err := safetensors.Open(mapped.Bytes())
		if err != nil {
			return nil, err
		}
		mm.Tensors = len(st.Names())
		if cfgData, err := os.ReadFile(filepath.Join(filepath.Dir(path), "config.json")); err == nil {
			cfg, err := hfconfig.Load(cfgData)
			if err != nil {
				return nil, err
			}
			mm.Arch = cfg.ModelType
			mm.Layers = cfg.NumHiddenLayers
			mm.Heads = cfg.NumAttentionHeads
			mm.KVHeads = cfg.NumKeyValueHeads
			mm.Hidden = cfg.HiddenSize
			mm.Inter = cfg.IntermediateSize
			mm.Vocab = cfg.VocabSize
		}
	default:
		return nil, fmt.Errorf("%s: not a GGUF or Safetensors model", path)
	}
	if mm.KVHeads <= 0 {
		mm.KVHeads = mm.Heads
	}
	return mm, nil
}

// estimate returns the KV cache and per-session scratch sizes in bytes for
// one context, mirroring what internal/kvcache and internal/session allocate:
// KV = layers × padded tokens × (K+V) × kvWidth × 4; scratch covers the
// activation buffers, attention scores and the full-context gather buffers.
func estimate(mm *modelMeta, contextLen, blockTokens int) (kvBytes, scratchBytes int64, ok bool) {
	if mm.Hidden <= 0 || mm.Heads <= 0 || mm.KVHeads <= 0 || mm.Layers <= 0 {
		return 0, 0, false
	}
	headDim := mm.Hidden / mm.Heads
	kvWidth := mm.KVHeads * headDim
	blocks := (contextLen + blockTokens - 1) / blockTokens
	padded := blocks * blockTokens
	kvBytes = int64(mm.Layers) * int64(padded) * int64(kvWidth) * 2 * 4
	elem := int64(8*mm.Hidden + 2*kvWidth + contextLen + 2*kvWidth*contextLen + 2*mm.Vocab + 5*mm.Inter)
	scratchBytes = elem * 4
	return kvBytes, scratchBytes, true
}

func mib(bytes int64) float64 { return math.Ceil(float64(bytes)/(1<<20)*10) / 10 }

func newTuneCmd() *cobra.Command {
	var contextLen, blockTokens, ramGB int
	cmd := &cobra.Command{
		Use:   "tune [model]",
		Short: "Show sizing info and recommend run flags for this machine",
		Long: `Show the machine and model facts the runtime knobs depend on, then
print a recommended flag set. Recommendations are starting points, not
measurements: verify with 'make bench' or the B11 harness.

With no model argument only the system guidance is printed.`,
		Args: cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			out := cmd.OutOrStdout()
			if contextLen <= 0 {
				return fmt.Errorf("--context must be positive")
			}
			if blockTokens <= 0 {
				return fmt.Errorf("--block-tokens must be positive")
			}

			threads := min(runtime.NumCPU(), 8)
			fmt.Fprintf(out, "FAUST tuning report\n\n")
			fmt.Fprintf(out, "system\n")
			fmt.Fprintf(out, "  logical CPUs : %d (GOMAXPROCS %d)\n", runtime.NumCPU(), runtime.GOMAXPROCS(0))
			fmt.Fprintf(out, "  platform     : %s/%s, %s\n", runtime.GOOS, runtime.GOARCH, runtime.Version())
			if ramGB > 0 {
				fmt.Fprintf(out, "  RAM (given)  : %d GiB\n", ramGB)
			} else {
				fmt.Fprintf(out, "  RAM          : unknown (stdlib has no portable API; pass --ram-gb to check the budget fits)\n")
			}

			var mm *modelMeta
			if len(args) == 1 {
				var err error
				mm, err = readModelMeta(args[0])
				if err != nil {
					return err
				}
				fmt.Fprintf(out, "\nmodel %s\n", args[0])
				fmt.Fprintf(out, "  architecture : %s\n", mm.Arch)
				fmt.Fprintf(out, "  file         : %d tensors, %.1f MiB\n", mm.Tensors, mib(mm.FileBytes))
				fmt.Fprintf(out, "  dims         : layers=%d hidden=%d heads=%d kv_heads=%d ffn=%d vocab=%d\n",
					mm.Layers, mm.Hidden, mm.Heads, mm.KVHeads, mm.Inter, mm.Vocab)
			}

			budgetMiB := 0.0
			if mm != nil {
				kv, scratch, ok := estimate(mm, contextLen, blockTokens)
				fmt.Fprintf(out, "\nestimates at context=%d, block-tokens=%d\n", contextLen, blockTokens)
				if !ok {
					fmt.Fprintf(out, "  container lacks llama dimensions; cannot size KV or scratch\n")
				} else {
					budget := (kv + scratch) * 3 / 2 // 1.5x headroom for pool growth and metadata
					budgetMiB = mib(budget)
					fmt.Fprintf(out, "  KV cache     : ~%.1f MiB (%d layers, %d tok blocks)\n",
						mib(kv), mm.Layers, (contextLen+blockTokens-1)/blockTokens)
					fmt.Fprintf(out, "  session scratch: ~%.2f MiB\n", mib(scratch))
					fmt.Fprintf(out, "  memory budget: ~%.0f MiB (1.5x KV+scratch; weights are mmap'd outside it)\n", budgetMiB)
					if ramGB > 0 && budgetMiB > float64(ramGB)*1024/4 {
						fmt.Fprintf(out, "  warning      : budget is over 25%% of given RAM; lower --context\n")
					}
				}
			}

			fmt.Fprintf(out, "\nsettings and recommendations (heuristics; verify by measuring)\n")
			fmt.Fprintf(out, "  --threads %-5d MatVec workers (1 = single-threaded). Start at min(CPUs, 8); measured 4 workers = 3.5x on this class of host.\n", threads)
			fmt.Fprintf(out, "  --block-tokens %-2d KV block size. 16 balances waste vs blocks; raise to 32-64 for many forked prefixes, lower for very short prompts.\n", blockTokens)
			fmt.Fprintf(out, "  --context %-6d tokens kept (prompt + generated). Must fit the model's trained context.\n", contextLen)
			if budgetMiB > 0 {
				fmt.Fprintf(out, "  --memory-budget %.0f  soft heap cap in bytes; GC stays on and respects it.\n", budgetMiB*(1<<20))
				fmt.Fprintf(out, "  --gc-percent 200    heap growth target; B8 measured 200 as best under a memory limit.\n")
			} else {
				fmt.Fprintf(out, "  --memory-budget N   soft heap cap in bytes (size it from KV + scratch + headroom).\n")
				fmt.Fprintf(out, "  --gc-percent 200    heap growth target; B8 measured 200 as best under a memory limit.\n")
			}

			fmt.Fprintf(out, "\nrecommended flags:\n  faust run")
			if len(args) == 1 {
				fmt.Fprintf(out, " %s", args[0])
			} else {
				fmt.Fprintf(out, " <model>")
			}
			fmt.Fprintf(out, " --threads %d --block-tokens %d --context %d", threads, blockTokens, contextLen)
			if budgetMiB > 0 {
				fmt.Fprintf(out, " --memory-budget %.0f --gc-percent 200", budgetMiB*(1<<20))
			}
			fmt.Fprintf(out, "\n")
			return nil
		},
	}
	cmd.Flags().IntVar(&contextLen, "context", 4096, "context length the estimate targets")
	cmd.Flags().IntVar(&blockTokens, "block-tokens", 16, "KV block size the estimate targets")
	cmd.Flags().IntVar(&ramGB, "ram-gb", 0, "physical RAM for a budget sanity check (0 = unknown)")
	return cmd
}
