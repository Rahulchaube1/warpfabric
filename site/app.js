/* WarpFabric Interactive Engineering Workbench
 * 1. 5D Zero-OOM Cluster Planner (Inference + Training)
 * 2. DeepSeek DualPath Eq. 9 Bandwidth Solver
 * 3. Prefix-Chained vs Modular KV-Cache Hash Simulator
 * 4. Terminal Readouts, Benchmark Switcher & Code Examples
 */

(() => {
  // Theme Toggle (Paper default / Ink dark)
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  const saved = localStorage.getItem("wf-theme");
  if (saved === "ink") {
    root.setAttribute("data-theme", "ink");
    themeBtn.textContent = "Paper";
  }
  themeBtn.addEventListener("click", () => {
    const isInk = root.getAttribute("data-theme") === "ink";
    if (isInk) {
      root.removeAttribute("data-theme");
      localStorage.setItem("wf-theme", "paper");
      themeBtn.textContent = "Ink";
    } else {
      root.setAttribute("data-theme", "ink");
      localStorage.setItem("wf-theme", "ink");
      themeBtn.textContent = "Paper";
    }
  });

  // Helper: copy text with inline button feedback
  function bindCopy(btn, getText) {
    btn.addEventListener("click", () => {
      const text = typeof getText === "function" ? getText() : getText;
      navigator.clipboard.writeText(text).catch(() => {});
      const prev = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = prev; }, 1200);
    });
  }

  // Hero Quick Install Switcher
  const qTabs = document.querySelectorAll(".qtab");
  const qCode = document.getElementById("quick-code");
  qTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      qTabs.forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      qCode.textContent = tab.dataset.cmd;
    });
  });
  bindCopy(document.getElementById("quick-copy"), () => qCode.textContent);

  // Hero Terminal Readouts (exact outputs from WarpFabric v0.1.0)
  const TERM_OUTPUTS = {
    plan: `<span class="t-prompt">$</span> warpfabric plan --model llama-3.1-8b --gpus 1 --vram 24 \\
    --precision bf16 --kv-precision fp16 --seq-len 8192 --batch 4

<span class="t-dim">{</span>
  "model_name": "Llama-3.1-8B",
  "mode": "inference",
  "parallelism": { "dp": 1, "tp": 1, "pp": 1, "cp": 1, "ep": 1 },
  "weights_gb_per_gpu": 14.96,
  "kv_cache_gb_per_gpu": 4.00,
  "runtime_overhead_gb": 1.50,
  "total_vram_gb_per_gpu": 20.46,
  "utilization_pct": 85.24,
  "headroom_gb": 3.54,
  "will_oom": <span class="t-ok">false</span>,
  "recommendation": "<span class="t-ok">SAFE: 3.5 GiB headroom per GPU</span>"
<span class="t-dim">}</span>`,
    bench: `<span class="t-prompt">$</span> warpfabric bench
<span class="t-dim">WarpFabric v0.1.0 native Rust core micro-benchmarks (2-vCPU Linux VM)</span>

SlabAllocator (10k churn)      <span class="t-ok">2.73 ms</span>   7,336,728 ops/s · 0.0% frag
TieredKvCache (64K BLAKE3)     <span class="t-ok">1.59 ms</span>   41.2M tokens/s
TieredKvCache (10,240 hits)    <span class="t-ok">0.94 ms</span>   92 ns/hit (10.9M hits/s)
pack_sequences (5k seqs)       <span class="t-ok">19.48 ms</span>  99.9% util (5.04x less pad)
WarpTokenizer (2k docs)        <span class="t-ok">5.12 ms</span>   33.3 MB/s on 2 cores
AtomicWeightStore (100k reads) <span class="t-ok">3.00 ms</span>   30 ns/read (33.3M reads/s)
PrefixDualPathRouter (10k req) <span class="t-ok">245.8 ms</span>  24.6 us/req (40.7k req/s)`,
    inspect: `<span class="t-prompt">$</span> python -c "from warpfabric import SafetensorsReader; ..."
<span class="t-dim"># Zero-copy mmap view skipping optimizer states</span>

>>> reader = SafetensorsReader("checkpoint-step-4000.safetensors")
>>> views = reader.zero_copy_views(skip_prefixes=["optimizer."])
>>> len(views), sum(len(v) for v in views.values())
<span class="t-ok">(32, 50331648)</span>  <span class="t-dim"># 48 MiB mapped in 0.26 ms · 0 bytes copied</span>
>>> mv = memoryview(views["layers.0.weight"])
>>> mv.readonly, mv.nbytes
<span class="t-ok">(True, 1572864)</span>`,
  };

  const termBody = document.getElementById("term-body");
  const termTabs = document.querySelectorAll(".ttab");
  function setTerm(key) {
    termBody.innerHTML = TERM_OUTPUTS[key];
  }
  termTabs.forEach((t) => {
    t.addEventListener("click", () => {
      termTabs.forEach((x) => x.classList.remove("active"));
      t.classList.add("active");
      setTerm(t.dataset.term);
    });
  });
  setTerm("plan");

  // Workbench Tab Switching
  const wbTabs = document.querySelectorAll(".wbtab");
  const wbPanels = document.querySelectorAll(".wb-panel");
  wbTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      wbTabs.forEach((t) => t.classList.remove("active"));
      wbPanels.forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById("wb-" + tab.dataset.wb).classList.add("active");
    });
  });

  // =========================================================================
  // Workbench 1: 5D Zero-OOM Cluster Planner (Inference + Training)
  // =========================================================================
  const MODELS = {
    "llama-3.1-8b": {
      label: "Llama 3.1 8B (GQA)",
      paramsB: 8.03,
      layers: 32,
      hidden: 4096,
      kvBytesFp16: 131072,
    },
    "llama-3.1-70b": {
      label: "Llama 3.1 70B (GQA)",
      paramsB: 70.6,
      layers: 80,
      hidden: 8192,
      kvBytesFp16: 327680,
    },
    "qwen2.5-72b": {
      label: "Qwen 2.5 72B (GQA)",
      paramsB: 72.7,
      layers: 80,
      hidden: 8192,
      kvBytesFp16: 327680,
    },
    "mixtral-8x7b": {
      label: "Mixtral 8x7B (MoE)",
      paramsB: 46.7,
      layers: 32,
      hidden: 4096,
      kvBytesFp16: 131072,
    },
    "llama-3.1-405b": {
      label: "Llama 3.1 405B (GQA)",
      paramsB: 405.9,
      layers: 126,
      hidden: 16384,
      kvBytesFp16: 516096,
    },
    "deepseek-v3": {
      label: "DeepSeek-V3 671B (MoE + MLA)",
      paramsB: 671.0,
      layers: 61,
      hidden: 7168,
      kvBytesFp16: 70272,
    },
  };

  const PREC_B = { bf16: 2, fp16: 2, fp8: 1, int4: 0.5 };
  const GIB = 1024 ** 3;
  let plannerMode = "inference";

  document.querySelectorAll("[data-pmode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-pmode]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      plannerMode = btn.dataset.pmode;
      document.getElementById("train-only-row").style.display =
        plannerMode === "training" ? "block" : "none";
      renderPlanner();
    });
  });

  function renderPlanner() {
    const key = document.getElementById("p-model").value;
    const gpus = Math.max(1, parseInt(document.getElementById("p-gpus").value || "1", 10));
    const vram = Math.max(8, parseFloat(document.getElementById("p-vram").value || "24"));
    const prec = document.getElementById("p-prec").value;
    const kvPrec = document.getElementById("p-kv").value;
    const seq = Math.max(256, parseInt(document.getElementById("p-seq").value || "8192", 10));
    const batch = Math.max(1, parseInt(document.getElementById("p-batch").value || "4", 10));
    const zeroStage = parseInt(document.getElementById("p-zero").value || "3", 10);

    const m = MODELS[key];
    const params = m.paramsB * 1e9;
    let weightsGb = 0;
    let kvGb = 0;
    let optGb = 0;
    let gradGb = 0;
    let actGb = 0;
    const overheadGb = 1.5;

    if (plannerMode === "inference") {
      weightsGb = (params * PREC_B[prec]) / GIB / gpus;
      const kvScale = kvPrec === "fp8" ? 0.5 : 1.0;
      kvGb = (m.kvBytesFp16 * kvScale * seq * batch) / GIB / gpus;
      actGb = (batch * seq * m.hidden * 2) / GIB / gpus * 0.25;
    } else {
      const shardW = zeroStage === 3 ? gpus : 1;
      const shardG = zeroStage >= 2 ? gpus : 1;
      const shardO = zeroStage >= 1 ? gpus : 1;
      weightsGb = (params * PREC_B[prec]) / GIB / shardW;
      gradGb = (params * 2) / GIB / shardG;
      optGb = (params * 12) / GIB / shardO; // AdamW FP32 master + m + v
      actGb = (m.layers * batch * seq * m.hidden * 2 * 2) / GIB / gpus; // w/ activation ckpt
    }

    const totalGb = weightsGb + kvGb + optGb + gradGb + actGb + overheadGb;
    const util = (totalGb / vram) * 100;
    const fits = totalGb <= vram;

    const tag = document.getElementById("p-verdict-tag");
    tag.textContent = fits ? "FITS IN VRAM" : "WILL OOM";
    tag.className = "verdict-tag " + (fits ? "verdict-ok" : "verdict-oom");

    document.getElementById("p-verdict-num").textContent =
      `${totalGb.toFixed(2)} / ${vram.toFixed(0)} GiB (${util.toFixed(1)}%)`;

    const denom = Math.max(vram, totalGb);
    document.getElementById("gw").style.width = `${(weightsGb / denom) * 100}%`;
    document.getElementById("gk").style.width = `${(kvGb / denom) * 100}%`;
    document.getElementById("go").style.width = `${(optGb / denom) * 100}%`;
    document.getElementById("gg").style.width = `${(gradGb / denom) * 100}%`;
    document.getElementById("ga").style.width = `${((actGb + overheadGb) / denom) * 100}%`;

    const rows = [
      ["g-w", "Model Weights / GPU", weightsGb],
      ...(plannerMode === "inference"
        ? [["g-k", `KV Cache (${kvPrec.toUpperCase()})`, kvGb]]
        : [
            ["g-o", `AdamW Optimizer States (ZeRO-${zeroStage})`, optGb],
            ["g-g", "Gradients (BF16)", gradGb],
          ]),
      ["g-a", "Activations + CUDA Runtime", actGb + overheadGb],
      [null, fits ? "Available Headroom" : "Memory Deficit (OOM)", fits ? vram - totalGb : -(totalGb - vram)],
    ];

    document.getElementById("p-breakdown").innerHTML = rows
      .map(
        ([cls, label, val]) =>
          `<tr><td>${cls ? `<span class="swatch ${cls}"></span>` : ""}${label}</td><td>${val >= 0 ? "" : "-"}${Math.abs(val).toFixed(2)} GiB</td></tr>`
      )
      .join("");

    const cli =
      plannerMode === "inference"
        ? `warpfabric plan --model ${key} --gpus ${gpus} --vram ${vram} --precision ${prec} --kv-precision ${kvPrec} --seq-len ${seq} --batch ${batch}`
        : `warpfabric plan --mode train --model ${key} --gpus ${gpus} --vram ${vram} --precision ${prec} --seq-len ${seq} --batch ${batch}`;

    document.getElementById("p-cli").textContent = cli;
  }

  ["p-model", "p-gpus", "p-vram", "p-prec", "p-kv", "p-seq", "p-batch", "p-zero"].forEach((id) => {
    document.getElementById(id).addEventListener("input", renderPlanner);
  });
  bindCopy(document.getElementById("p-copy-cli"), () => document.getElementById("p-cli").textContent);
  renderPlanner();

  // =========================================================================
  // Workbench 2: DeepSeek DualPath Eq. 9 Bandwidth Solver
  // =========================================================================
  function renderDualPath() {
    const bS = parseFloat(document.getElementById("dp-bs").value);
    const bNet = parseFloat(document.getElementById("dp-bnet").value);
    const pNodes = parseInt(document.getElementById("dp-p").value, 10);
    const dNodes = parseInt(document.getElementById("dp-d").value, 10);

    document.getElementById("dp-bs-val").textContent = `${bS} GB/s`;
    document.getElementById("dp-bnet-val").textContent = `${bNet} GB/s`;
    document.getElementById("dp-p-val").textContent = `${pNodes} prefill`;
    document.getElementById("dp-d-val").textContent = `${dNodes} decode`;

    const s = dNodes / pNodes; // Decode-to-prefill ratio
    const baselinePerPrefill = bS; // Standard: only prefill storage NICs pull KV cache
    const dualStoragePool = (1 + s) * bS; // DualPath pools idle decode storage NICs
    const rdmaCeiling = bNet; // Interconnect ceiling per prefill node
    const effectiveDual = Math.min(dualStoragePool, rdmaCeiling);
    const speedup = effectiveDual / baselinePerPrefill;
    const bottleneck = dualStoragePool <= rdmaCeiling ? "STORAGE-BOUND" : "RDMA-BOUND";
    const decodeSharePct = ((effectiveDual - baselinePerPrefill) / effectiveDual) * 100;

    document.getElementById("dp-speedup").textContent = `${speedup.toFixed(2)}×`;
    document.getElementById("dp-bottleneck").textContent = bottleneck;
    document.getElementById("dp-bottleneck").className =
      "verdict-tag " + (bottleneck === "RDMA-BOUND" ? "verdict-ok" : "verdict-oom");

    const maxBw = Math.max(effectiveDual, baselinePerPrefill, 1);
    document.getElementById("dp-bar-base").style.width = `${(baselinePerPrefill / maxBw) * 100}%`;
    document.getElementById("dp-bar-dual").style.width = `${(effectiveDual / maxBw) * 100}%`;
    document.getElementById("dp-base-txt").textContent = `${baselinePerPrefill.toFixed(1)} GB/s`;
    document.getElementById("dp-dual-txt").textContent = `${effectiveDual.toFixed(1)} GB/s`;

    document.getElementById("dp-metrics").innerHTML = `
      <tr><td>Decode-to-Prefill Ratio (s = D/P)</td><td>${s.toFixed(2)}</td></tr>
      <tr><td>Pooled Storage Ceiling ((1+s)·B_s)</td><td>${dualStoragePool.toFixed(1)} GB/s</td></tr>
      <tr><td>RDMA Interconnect Ceiling (B_net)</td><td>${rdmaCeiling.toFixed(1)} GB/s</td></tr>
      <tr><td>KV Traffic Offloaded via Decode NICs</td><td>${Math.max(0, decodeSharePct).toFixed(1)}%</td></tr>
    `;

    document.getElementById("dp-cli").textContent =
      `warpfabric dualpath --storage-gbps ${bS} --rdma-gbps ${bNet} --prefill-nodes ${pNodes} --decode-nodes ${dNodes}`;
  }

  ["dp-bs", "dp-bnet", "dp-p", "dp-d"].forEach((id) => {
    document.getElementById(id).addEventListener("input", renderDualPath);
  });
  bindCopy(document.getElementById("dp-copy"), () => document.getElementById("dp-cli").textContent);
  renderDualPath();

  // =========================================================================
  // Workbench 3: Live Prefix-Chained vs Modular KV-Cache Hash Simulator
  // =========================================================================
  function fnv32(str) {
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h.toString(16).padStart(8, "0");
  }

  const BASE_BLOCKS = [
    "system: date=2026-12-15 role=assistant",
    "tools: read_file search_code run_tests",
    "repo_context: warpfabric-core slab vtm",
    "user_query: explain dualpath kv routing",
  ];

  function renderKvSim() {
    const current = [0, 1, 2, 3].map((i) => document.getElementById(`kv-b${i}`).value.trim());

    let prevBase = "00000000";
    let prevCur = "00000000";
    let chainBroken = false;
    let chainHits = 0;
    let modHits = 0;

    const chainHtml = [];
    const modHtml = [];

    for (let i = 0; i < 4; i++) {
      const baseChain = fnv32(prevBase + "|" + BASE_BLOCKS[i]);
      const curChain = fnv32(prevCur + "|" + current[i]);
      prevBase = baseChain;
      prevCur = curChain;

      const cHit = !chainBroken && baseChain === curChain;
      if (!cHit) chainBroken = true;
      if (cHit) chainHits++;

      const baseMod = fnv32(`seg:${i}|` + BASE_BLOCKS[i]);
      const curMod = fnv32(`seg:${i}|` + current[i]);
      const mHit = baseMod === curMod;
      if (mHit) modHits++;

      chainHtml.push(
        `<div class="kv-block ${cHit ? "hit" : "miss"}">
          <span class="kv-status">${cHit ? "HIT" : "MISS"}</span>
          <div>Block ${i}</div>
          <div style="color:var(--ink-3);margin-top:4px;">0x${curChain}</div>
        </div>`
      );
      modHtml.push(
        `<div class="kv-block ${mHit ? "hit" : "miss"}">
          <span class="kv-status">${mHit ? "HIT" : "MISS"}</span>
          <div>Block ${i}</div>
          <div style="color:var(--ink-3);margin-top:4px;">0x${curMod}</div>
        </div>`
      );
    }

    document.getElementById("kv-chain-out").innerHTML = chainHtml.join("");
    document.getElementById("kv-mod-out").innerHTML = modHtml.join("");
    document.getElementById("kv-chain-stat").textContent = `${chainHits}/4 blocks reused (${chainHits * 25}%)`;
    document.getElementById("kv-mod-stat").textContent = `${modHits}/4 blocks reused (${modHits * 25}%)`;
  }

  [0, 1, 2, 3].forEach((i) => {
    document.getElementById(`kv-b${i}`).addEventListener("input", renderKvSim);
  });
  document.getElementById("kv-mutate").addEventListener("click", () => {
    document.getElementById("kv-b0").value = "system: date=2026-12-16 role=assistant";
    renderKvSim();
  });
  document.getElementById("kv-reset").addEventListener("click", () => {
    BASE_BLOCKS.forEach((txt, i) => { document.getElementById(`kv-b${i}`).value = txt; });
    renderKvSim();
  });
  renderKvSim();

  // =========================================================================
  // Benchmark Tab Switcher
  // =========================================================================
  const bTabs = document.querySelectorAll("[data-btab]");
  bTabs.forEach((t) => {
    t.addEventListener("click", () => {
      bTabs.forEach((x) => x.classList.remove("active"));
      t.classList.add("active");
      document.getElementById("bench-py").style.display = t.dataset.btab === "py" ? "table" : "none";
      document.getElementById("bench-rs").style.display = t.dataset.btab === "rs" ? "table" : "none";
    });
  });

  // =========================================================================
  // Real Code Example Switcher
  // =========================================================================
  const CODE_SNIPPETS = {
    safetensors: `from warpfabric import SafetensorsReader

# Open a checkpoint via zero-copy mmap and skip optimizer tensors
reader = SafetensorsReader("checkpoint.safetensors")
views = reader.zero_copy_views(skip_prefixes=["optimizer.", "ema."])

# CPython Buffer Protocol: 0 bytes copied into Python heap
for name, view in views.items():
    buf = memoryview(view)
    print(f"{name:32s} shape={view.shape} dtype={view.dtype} bytes={buf.nbytes}")`,
    kvcache: `from warpfabric import WarpFabricKvConnector

# In-process RAM + NVMe spillover KV cache with BLAKE3 prefix hashing
cache = WarpFabricKvConnector(
    ram_capacity_bytes=512 * 1024 * 1024,
    spill_dir="/tmp/warpfabric-kv",
    block_tokens=64,
)

cache.store_prefix_blocks(prompt_tokens, block_payloads)
matched_tokens, reused_blocks = cache.fetch_prefix_blocks(next_turn_tokens)
print(f"Reused {matched_tokens} prefix tokens across {len(reused_blocks)} blocks")`,
    dataloader: `from warpfabric import WarpDataLoader, pack_sequences

# GIL-free Rust prefetch ring + FFD sequence packing (zero fork/pickle)
loader = WarpDataLoader("train_shard.bin", record_bytes=2048, batch_size=64, prefetch=8)
for batch_bytes in loader:
    pass

# Pack variable-length sequences to 99.9% token utilization
packed = pack_sequences(token_lists, max_seq_len=4096)
print("Packing efficiency:", f"{packed['utilization_pct']:.2f}%")`,
    rlsync: `from warpfabric import AsyncRolloutBuffer, AtomicWeightStore

# Track per-token policy versions for async RLHF / GRPO rollouts
buf = AsyncRolloutBuffer(capacity=4096, max_staleness=4)
store = AtomicWeightStore()

# BLAKE3-verified atomic weight delta swap (~30 ns consistent reads)
store.publish_delta(version=42, name="lora_q_proj", payload=delta_bytes)
snap = store.read_snapshot("lora_q_proj")`,
    rust: `use warpfabric_core::planner::{plan_inference, ClusterSpec, ModelSpec, Precision};

fn main() {
    let model = ModelSpec::preset("deepseek-v3").expect("preset");
    let cluster = ClusterSpec { num_nodes: 1, gpus_per_node: 8, vram_gb_per_gpu: 80.0 };
    let plan = plan_inference(&model, &cluster, Precision::Fp8, Precision::Fp8, 32_768, 16);
    println!("Fits: {} | Total/GPU: {:.2} GiB", !plan.will_oom, plan.total_vram_gb_per_gpu);
}`,
  };

  const codePre = document.getElementById("code-pre");
  const cTabs = document.querySelectorAll("[data-ctab]");
  cTabs.forEach((t) => {
    t.addEventListener("click", () => {
      cTabs.forEach((x) => x.classList.remove("active"));
      t.classList.add("active");
      codePre.textContent = CODE_SNIPPETS[t.dataset.ctab];
    });
  });
  codePre.textContent = CODE_SNIPPETS.safetensors;
  bindCopy(document.getElementById("code-copy"), () => codePre.textContent);

  // Copy buttons inside distribution matrix
  document.querySelectorAll("[data-copy-text]").forEach((btn) => {
    bindCopy(btn, btn.dataset.copyText);
  });
})();
