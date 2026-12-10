package main

import (
	"fmt"
	"io"

	"github.com/spf13/cobra"
)

// manPage is the hand-written prose for one command. Flags come from the
// command itself (FlagUsages), so the manual cannot drift from the CLI.
type manPage struct {
	def      string
	examples []string
}

// Example model used throughout the manual.
const exampleModel = "LFM3-1.7B-QAD-Q4_0.gguf"

var manOrder = []string{"version", "devices", "inspect", "tune", "run", "man"}

var manPages = map[string]manPage{
	"version": {
		def:      "Prints the Faust version and the host platform the binary was built for.",
		examples: []string{"faust version", "faust --version"},
	},
	"devices": {
		def: "Lists the CPU and every Vulkan device the build can see. The default build is CPU-only: " +
			"Vulkan enumeration requires the faust_vulkan build tag (make vulkan). --json emits machine-readable output.",
		examples: []string{"faust devices", "faust devices --json"},
	},
	"inspect": {
		def: "Validates a model container (GGUF or Safetensors) and prints its structure: architecture, " +
			"tensor count and, with --names, every tensor name. Safetensors also reads its sibling config.json.",
		examples: []string{
			"faust inspect " + exampleModel,
			"faust inspect " + exampleModel + " --names",
		},
	},
	"tune": {
		def: "Shows machine and model facts, estimates KV-cache and scratch memory for a context length, " +
			"and recommends run flags. Heuristics only: verify with make bench. --ram-gb adds a budget sanity check.",
		examples: []string{
			"faust tune " + exampleModel,
			"faust tune " + exampleModel + " --context 4096 --ram-gb 16",
		},
	},
	"run": {
		def: "Loads a model and streams generated text to stdout. Effective settings are printed to stderr " +
			"unless --quiet. Currently F32 weights execute; quantized weights (e.g. Q4_0) load once the " +
			"Phase 4 quant kernels are wired into the session.",
		examples: []string{
			`faust run ` + exampleModel + ` --prompt "Once upon a time" --max-new 64`,
			`faust run ` + exampleModel + ` --threads 8 --context 4096 --temp 0 --seed 1`,
			`faust run ` + exampleModel + ` --prompt "ab" --max-new 2 --quiet`,
		},
	},
	"man": {
		def:      "Shows this manual: an index with no argument, or one command's definition, usage, flags and examples.",
		examples: []string{"faust man", "faust man run"},
	},
}

func newManCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "man [command]",
		Short: "Manual pages: definitions, usage and examples per command",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if len(args) == 1 {
				return renderMan(cmd.OutOrStdout(), cmd.Root(), args[0])
			}
			return renderManIndex(cmd.OutOrStdout(), cmd.Root())
		},
	}
}

func renderManIndex(w io.Writer, root *cobra.Command) error {
	fmt.Fprintf(w, "FAUST(1)\n\nNAME\n  faust - Go inference engine: models, devices, generation\n\nCOMMANDS\n")
	for _, name := range manOrder {
		c, _, err := root.Find([]string{name})
		if err != nil || c.Name() != name {
			return fmt.Errorf("man: command %q is not registered", name)
		}
		fmt.Fprintf(w, "  %-8s %s\n", name, c.Short)
	}
	fmt.Fprintf(w, "\nUse `faust man <command>` for definition, usage, flags and examples.\n")
	return nil
}

func renderMan(w io.Writer, root *cobra.Command, name string) error {
	page, ok := manPages[name]
	if !ok {
		return fmt.Errorf("man: no manual entry for %q (try `faust man`)", name)
	}
	c, _, err := root.Find([]string{name})
	if err != nil || c.Name() != name {
		return fmt.Errorf("man: command %q is not registered", name)
	}
	fmt.Fprintf(w, "FAUST-%s(1)\n\nNAME\n  %s - %s\n\nDEFINITION\n  %s\n\nUSAGE\n  %s\n",
		upper(name), name, c.Short, page.def, c.UseLine())
	if flags := c.Flags().FlagUsages(); flags != "" {
		fmt.Fprintf(w, "\nFLAGS\n%s", flags)
	}
	fmt.Fprintf(w, "\nEXAMPLES\n")
	for _, ex := range page.examples {
		fmt.Fprintf(w, "  $ %s\n", ex)
	}
	return nil
}

func upper(s string) string {
	out := []byte(s)
	for i, b := range out {
		if b >= 'a' && b <= 'z' {
			out[i] = b - 'a' + 'A'
		}
	}
	return string(out)
}
