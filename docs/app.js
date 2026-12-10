// Faust docs: phase table data + tab switching. No framework, no build step.
const PHASES = [
  { n: 0, name: "Feasibility, PoCs, benchmarks", state: "done", note: "Vulkan gate, SIMD, FFT, FFI, GC, mmap" },
  { n: 1, name: "Core tensor engine", state: "done", note: "kernels, registry, executor, planner, hw" },
  { n: 2, name: "GGUF + Safetensors", state: "done", note: "identical IR from both containers" },
  { n: 3, name: "Basic LLM inference", state: "done", note: "decode, KV cache, sampling, public API" },
  { n: 4, name: "CPU performance", state: "partial", note: "SIMD dot, Q8_0 fused, parallel MatVec; more quant types pending" },
  { n: 5, name: "Vulkan backend", state: "partial", note: "device manager only; compute pipelines pending" },
  { n: 6, name: "ONNX frontend", state: "partial", note: "MatMul/Gemm/norms/elementwise; movement ops pending" },
  { n: 7, name: "Audio, image, video", state: "partial", note: "STFT/mel + FFmpeg boundary; image/video pending" },
  { n: 8, name: "Advanced inference", state: "partial", note: "prefix-sharing forks; batching, speculative decoding pending" },
  { n: 9, name: "Production readiness", state: "partial", note: "cross-compile CI, fuzz soaks, docs; packaging pending" },
];

const STATE_LABEL = { done: "✅ complete", partial: "◐ partial", pending: "○ pending" };

function renderPhases() {
  const list = document.getElementById("phase-list");
  if (!list) return;
  for (const p of PHASES) {
    const li = document.createElement("li");
    const num = document.createElement("span");
    num.className = "num";
    num.textContent = String(p.n).padStart(2, "0");
    const name = document.createElement("span");
    name.className = "name";
    name.textContent = p.name;
    const note = document.createElement("span");
    note.className = "note";
    note.textContent = p.note;
    const state = document.createElement("span");
    state.className = "state " + p.state;
    state.textContent = STATE_LABEL[p.state];
    li.append(num, name, note, state);
    list.append(li);
  }
}

function wireTabs() {
  for (const tabs of document.querySelectorAll("[data-tabs]")) {
    const buttons = tabs.querySelectorAll("[data-tab]");
    const panels = tabs.querySelectorAll("[data-panel]");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        buttons.forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
        panels.forEach((p) => { p.hidden = p.dataset.panel !== btn.dataset.tab; });
      });
    });
  }
}

renderPhases();
wireTabs();
