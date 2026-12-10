// faust-bench runs the B11 end-to-end benchmark and archives the JSON result
// document (ARCHITECTURE.md §14, docs/contract.md §5). The llama.cpp
// comparison needs that binary configured separately; this tool measures the
// Faust side and always records the machine profile.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"

	"faust"
	"faust/internal/bench"
)

func main() {
	modelPath := flag.String("model", "", "path to a .gguf model or .safetensors file")
	prompt := flag.String("prompt", "Hello", "prompt text")
	maxNew := flag.Int("max-new", 8, "tokens to generate per rep")
	reps := flag.Int("reps", 3, "repetitions (median reported)")
	out := flag.String("out", "", "archive JSON here (default: stdout)")
	flag.Parse()
	if *modelPath == "" {
		fmt.Fprintln(os.Stderr, "faust-bench: -model is required")
		os.Exit(2)
	}

	ctx := context.Background()
	eng, err := faust.Open()
	if err != nil {
		fmt.Fprintln(os.Stderr, "faust-bench:", err)
		os.Exit(1)
	}
	start := time.Now()
	m, err := eng.LoadModel(ctx, *modelPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "faust-bench:", err)
		os.Exit(1)
	}
	loadMS := float64(time.Since(start).Microseconds()) / 1000
	defer m.Close()

	res, err := bench.Run(ctx, m, bench.Case{Name: "B11", Prompt: *prompt, MaxNew: *maxNew}, *reps, loadMS)
	if err != nil {
		fmt.Fprintln(os.Stderr, "faust-bench:", err)
		os.Exit(1)
	}
	doc, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		fmt.Fprintln(os.Stderr, "faust-bench:", err)
		os.Exit(1)
	}
	doc = append(doc, '\n')
	if *out == "" {
		os.Stdout.Write(doc)
		return
	}
	if err := os.WriteFile(*out, doc, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, "faust-bench:", err)
		os.Exit(1)
	}
	fmt.Printf("wrote %s (%d reps, median)\n", *out, *reps)
}
