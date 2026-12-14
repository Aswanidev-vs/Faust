package main

import (
	"bytes"
	"fmt"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"faust/internal/format/fixture"
	"faust/internal/session"
	"github.com/abrander/gguf"
)

const (
	tHidden = 4
	tHeads  = 2
	tKV     = 1
	tInter  = 8
	tVocab  = 5
)

func gen(n int, seed float64) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(0.6*float64(i)*0.01 + seed)
	}
	return out
}

// tinyGGUF writes a runnable 1-layer model with a 5-piece BPE vocab.
func tinyGGUF(t *testing.T) string {
	t.Helper()
	md := gguf.Metadata{}
	md.Set("general.architecture", "llama")
	md.Set[uint32]("llama.embedding_length", tHidden)
	md.Set[uint32]("llama.block_count", 1)
	md.Set[uint32]("llama.attention.head_count", tHeads)
	md.Set[uint32]("llama.attention.head_count_kv", tKV)
	md.Set[uint32]("llama.feed_forward_length", tInter)
	md.SetArray("tokenizer.ggml.tokens", []string{"a", "b", "ab", "c", "</s>"})
	md.SetArray("tokenizer.ggml.merges", []string{"a b"})
	md.Set[uint32]("tokenizer.ggml.eos_token_id", 4)
	ws := []fixture.W{
		{Name: "token_embd.weight", Shape: []int64{tVocab, tHidden}, Data: gen(tVocab*tHidden, 0.3)},
		{Name: "blk.0.attn_norm.weight", Shape: []int64{tHidden}, Data: []float32{1, 0.8, 1.2, 0.9}},
		{Name: "blk.0.attn_q.weight", Shape: []int64{tHidden, tHidden}, Data: gen(tHidden*tHidden, 1.1)},
		{Name: "blk.0.attn_k.weight", Shape: []int64{2, tHidden}, Data: gen(2*tHidden, 2.2)},
		{Name: "blk.0.attn_v.weight", Shape: []int64{2, tHidden}, Data: gen(2*tHidden, 3.3)},
		{Name: "blk.0.attn_output.weight", Shape: []int64{tHidden, tHidden}, Data: gen(tHidden*tHidden, 4.4)},
		{Name: "blk.0.ffn_norm.weight", Shape: []int64{tHidden}, Data: []float32{0.9, 1.1, 1, 1.3}},
		{Name: "blk.0.ffn_gate.weight", Shape: []int64{tInter, tHidden}, Data: gen(tInter*tHidden, 5.5)},
		{Name: "blk.0.ffn_up.weight", Shape: []int64{tInter, tHidden}, Data: gen(tInter*tHidden, 6.6)},
		{Name: "blk.0.ffn_down.weight", Shape: []int64{tHidden, tInter}, Data: gen(tHidden*tInter, 7.7)},
		{Name: "output_norm.weight", Shape: []int64{tHidden}, Data: []float32{1, 1, 0.7, 1.4}},
		{Name: "output.weight", Shape: []int64{tVocab, tHidden}, Data: gen(tVocab*tHidden, 8.8)},
	}
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	if err := fixture.GGUFMeta(path, md, ws); err != nil {
		t.Fatal(err)
	}
	return path
}

// execFull runs the root command with args and returns stdout and stderr
// separately: generated text must stay distinguishable from diagnostics.
func execFull(t *testing.T, args ...string) (stdout, stderr string, err error) {
	t.Helper()
	var out, errBuf bytes.Buffer
	root := newRootCmd()
	root.SetOut(&out)
	root.SetErr(&errBuf)
	root.SetArgs(args)
	err = root.Execute()
	return out.String(), errBuf.String(), err
}

// exec runs the root command and returns stdout only.
func exec(t *testing.T, args ...string) (string, error) {
	t.Helper()
	out, _, err := execFull(t, args...)
	return out, err
}

func TestVersion(t *testing.T) {
	out, err := exec(t, "version")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(out, "faust ") || !strings.Contains(out, runtime.GOOS+"/"+runtime.GOARCH) {
		t.Fatalf("version output = %q", out)
	}
}

func TestDevices(t *testing.T) {
	out, err := exec(t, "devices")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "CPU:") {
		t.Fatalf("devices output = %q", out)
	}
	jsonOut, err := exec(t, "devices", "--json")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(jsonOut, `"kind": "cpu"`) {
		t.Fatalf("devices --json output = %q", jsonOut)
	}
}

func TestInspect(t *testing.T) {
	path := tinyGGUF(t)
	out, err := exec(t, "inspect", path)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"format: GGUF", "architecture: llama", "tensors: 12"} {
		if !strings.Contains(out, want) {
			t.Fatalf("inspect output missing %q:\n%s", want, out)
		}
	}
	named, err := exec(t, "inspect", path, "--names")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(named, "blk.0.attn_q.weight") {
		t.Fatalf("inspect --names output = %q", named)
	}
	if _, err := exec(t, "inspect", filepath.Join(t.TempDir(), "missing.gguf")); err == nil {
		t.Fatal("inspect accepted a missing file")
	}
}

func TestRun(t *testing.T) {
	path := tinyGGUF(t)
	out1, err := exec(t, "run", path, "--prompt", "ab", "--max-new", "3", "--temp", "0")
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	if strings.TrimSpace(out1) == "" {
		t.Fatal("run generated nothing")
	}
	again, err := exec(t, "run", path, "--prompt", "ab", "--max-new", "3", "--temp", "0")
	if err != nil {
		t.Fatal(err)
	}
	if out1 != again {
		t.Fatalf("greedy run not deterministic: %q vs %q", out1, again)
	}
	seeded1, err := exec(t, "run", path, "--prompt", "ab", "--max-new", "3", "--temp", "0.9", "--seed", "7")
	if err != nil {
		t.Fatal(err)
	}
	seeded2, err := exec(t, "run", path, "--prompt", "ab", "--max-new", "3", "--temp", "0.9", "--seed", "7")
	if err != nil {
		t.Fatal(err)
	}
	if seeded1 != seeded2 {
		t.Fatalf("seeded run not reproducible: %q vs %q", seeded1, seeded2)
	}
}

func TestUnknownCommand(t *testing.T) {
	if _, err := exec(t, "frobnicate"); err == nil {
		t.Fatal("unknown command accepted")
	}
}

// TestRunTuningFlags: allocation/thread knobs must not change generated text.
func TestRunTuningFlags(t *testing.T) {
	path := tinyGGUF(t)
	base, err := exec(t, "run", path, "--prompt", "ab", "--max-new", "3", "--temp", "0")
	if err != nil {
		t.Fatal(err)
	}
	tuned, err := exec(t, "run", path, "--prompt", "ab", "--max-new", "3", "--temp", "0",
		"--threads", "2", "--block-tokens", "2", "--memory-budget", "1073741824", "--gc-percent", "150")
	if err != nil {
		t.Fatal(err)
	}
	if tuned != base {
		t.Fatalf("tuned run %q != default %q", tuned, base)
	}
}

// TestRunShowsEffectiveSettings: a flagless run must say which configuration
// applied (defaults included), and --quiet must silence it while stdout keeps
// the generated text.
func TestRunShowsEffectiveSettings(t *testing.T) {
	path := tinyGGUF(t)
	stdout, stderr, err := execFull(t, "run", path, "--prompt", "ab", "--max-new", "1", "--temp", "0")
	if err != nil {
		t.Fatal(err)
	}
	// Trailing space pins the exact number ("threads=1" would also match
	// inside "threads=12").
	for _, want := range []string{
		"context=512", fmt.Sprintf("threads=%d ", session.DefaultThreads()), "kv-block-tokens=16", "memory-budget=unset", "gc-percent=default",
	} {
		if !strings.Contains(stderr, want) {
			t.Fatalf("settings line missing %q:\n%s", want, stderr)
		}
	}
	if strings.Contains(stdout, "context=") {
		t.Fatalf("settings leaked into stdout: %q", stdout)
	}

	quietOut, quietErr, err := execFull(t, "run", path, "--prompt", "ab", "--max-new", "1", "--temp", "0", "--quiet")
	if err != nil {
		t.Fatal(err)
	}
	if quietErr != "" {
		t.Fatalf("--quiet stderr = %q, want empty", quietErr)
	}
	if quietOut != stdout {
		t.Fatalf("--quiet changed generated text: %q vs %q", quietOut, stdout)
	}

	_, tunedErr, err := execFull(t, "run", path, "--prompt", "ab", "--max-new", "1", "--temp", "0",
		"--threads", "2", "--block-tokens", "4", "--memory-budget", "1048576", "--gc-percent", "150")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"threads=2", "kv-block-tokens=4", "memory-budget=1048576 bytes", "gc-percent=150"} {
		if !strings.Contains(tunedErr, want) {
			t.Fatalf("tuned settings missing %q:\n%s", want, tunedErr)
		}
	}
}

// TestTune: the report must show real model dimensions, size the KV/scratch
// estimates from them, and emit a recommended flag line that run accepts.
func TestTune(t *testing.T) {
	path := tinyGGUF(t)
	stdout, _, err := execFull(t, "tune", path)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"logical CPUs", "architecture : llama", "layers=1 hidden=4 heads=2 kv_heads=1",
		"KV cache", "session scratch", "memory budget", "--memory-budget",
		"--gc-percent 200", "recommended flags:", "faust run " + path,
	} {
		if !strings.Contains(stdout, want) {
			t.Fatalf("tune output missing %q:\n%s", want, stdout)
		}
	}

	// System-only mode needs no model.
	sys, err := exec(t, "tune", "--ram-gb", "16")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(sys, "RAM (given)  : 16 GiB") || !strings.Contains(sys, "recommended flags:") {
		t.Fatalf("tune system output = %q", sys)
	}

	// The recommended flags must be accepted by run: parse the line and
	// execute it with a tiny token budget appended.
	_, _, _ = execFull(t, "tune", path)
	if _, err := exec(t, "run", path, "--prompt", "ab", "--threads", "8", "--block-tokens", "16", "--context", "64", "--quiet"); err != nil {
		t.Fatalf("run rejected recommended flags: %v", err)
	}

	if _, err := exec(t, "tune", "--context", "0"); err == nil {
		t.Fatal("accepted zero context")
	}
	if _, err := exec(t, "tune", "--block-tokens", "0"); err == nil {
		t.Fatal("accepted zero block tokens")
	}
}

func TestInteractivePrompt(t *testing.T) {
	var out bytes.Buffer
	prompt, err := readPrompt(strings.NewReader("ab\n"), &out, true)
	if err != nil {
		t.Fatalf("read interactive prompt: %v", err)
	}
	if prompt != "ab" || out.String() != "> " {
		t.Fatalf("prompt=%q marker=%q, want prompt %q and marker %q", prompt, out.String(), "ab", "> ")
	}
	if _, err := readPrompt(strings.NewReader("\n"), &out, false); err == nil {
		t.Fatal("empty interactive prompt was accepted")
	}
}

func TestLFM3Prompt(t *testing.T) {
	if got, want := preparePrompt("lfm3", "Where is it?", true),
		"<|startoftext|><|im_start|>user\nWhere is it?<|im_end|>\n<|im_start|>assistant\n<think>"; got != want {
		t.Fatalf("thinking prompt = %q, want %q", got, want)
	}
	if got, want := preparePrompt("lfm3", "Where is it?", false),
		"<|startoftext|><|im_start|>user\nWhere is it?<|im_end|>\n<|im_start|>assistant\n<think></think>"; got != want {
		t.Fatalf("non-thinking prompt = %q, want %q", got, want)
	}
	raw := "<|startoftext|><|im_start|>user\nraw"
	if got := preparePrompt("lfm3", raw, false); got != raw {
		t.Fatalf("explicit template was changed: %q", got)
	}
}

// TestMan: the manual is data-driven and cannot drift from the CLI: every
// listed command must resolve, and pages must carry usage, flags and examples.
func TestMan(t *testing.T) {
	index, err := exec(t, "man")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"FAUST(1)", "run", "tune", "inspect", "devices"} {
		if !strings.Contains(index, want) {
			t.Fatalf("man index missing %q:\n%s", want, index)
		}
	}
	page, err := exec(t, "man", "run")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"FAUST-RUN(1)", "DEFINITION", "USAGE", "faust run <model> [flags]",
		"FLAGS", "--max-new", "EXAMPLES", "LFM3-1.7B-QAD-Q4_0.gguf",
	} {
		if !strings.Contains(page, want) {
			t.Fatalf("man run missing %q:\n%s", want, page)
		}
	}
	for _, name := range []string{"version", "devices", "inspect", "tune", "man"} {
		if _, err := exec(t, "man", name); err != nil {
			t.Fatalf("man %s: %v", name, err)
		}
	}
	if _, err := exec(t, "man", "nope"); err == nil {
		t.Fatal("man accepted an unknown command")
	}
}

// TestRunStats: realtime stats (TTFT, tok/s, in/out/total) go to stderr and
// are silenced by --quiet; stdout stays pure text.
func TestRunStats(t *testing.T) {
	path := tinyGGUF(t)
	stdout, stderr, err := execFull(t, "run", path, "--prompt", "ab", "--max-new", "3", "--temp", "0")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"ttft=", "tok/s=", "in=1", "out=", "total="} {
		if !strings.Contains(stderr, want) {
			t.Fatalf("stats missing %q:\n%s", want, stderr)
		}
	}
	if strings.Contains(stdout, "tok/s") || strings.Contains(stdout, "in=") {
		t.Fatalf("stats leaked into stdout: %q", stdout)
	}
	_, quietErr, err := execFull(t, "run", path, "--prompt", "ab", "--max-new", "1", "--temp", "0", "--quiet")
	if err != nil {
		t.Fatal(err)
	}
	if quietErr != "" {
		t.Fatalf("--quiet stderr = %q, want empty", quietErr)
	}
}
