<div align="center">

<img src="assets/logo.png" width="148" height="148" alt="WarpFabric Logo" />

# ⚡ WarpFabric

**The Unified Zero-Copy Rust Tensor Fabric for Modern AI Systems**

*Multi-Tier RAM ↔ NVMe KV-Cache · Zero-Copy Safetensors Streamer · GIL-Free DataLoader & Sequence Packer · Async RL & MoE-LoRA Atomic Sync · Static Zero-OOM 5D Planner · Hardware-Truth Cluster Stall Doctor · Prefix + DualPath Router*

<p>
  <a href="https://github.com/Rahulchaube1/warpfabric/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Rahulchaube1/warpfabric/ci.yml?style=for-the-badge&label=CI&logo=githubactions&logoColor=white" alt="CI Status" /></a>
  <a href="https://github.com/Rahulchaube1/warpfabric/releases"><img src="https://img.shields.io/github/v/release/Rahulchaube1/warpfabric?style=for-the-badge&color=00B4D8&label=Release" alt="Latest Release" /></a>
  <a href="https://github.com/Rahulchaube1/warpfabric/stargazers"><img src="https://img.shields.io/github/stars/Rahulchaube1/warpfabric?style=for-the-badge&color=6366F1&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/Rahulchaube1/warpfabric/network/members"><img src="https://img.shields.io/github/forks/Rahulchaube1/warpfabric?style=for-the-badge&color=8B5CF6&logo=github" alt="GitHub Forks" /></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-10B981?style=for-the-badge" alt="License" /></a>
  <a href="https://github.com/sponsors/Rahulchaube1"><img src="https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor" /></a>
</p>

<p>
  <a href="#-measured-benchmarks"><strong>Benchmarks</strong></a> ·
  <a href="#-60-second-quickstart"><strong>Quickstart</strong></a> ·
  <a href="ARCHITECTURE.md"><strong>Architecture</strong></a> ·
  <a href="docs/RESEARCH_EVIDENCE.md"><strong>Research Evidence</strong></a> ·
  <a href="LAUNCH_PLAYBOOK.md"><strong>Launch & Distribution</strong></a> ·
  <a href="CONTRIBUTING.md"><strong>Contribute</strong></a>
</p>

<img src="assets/banner.svg" width="100%" alt="WarpFabric Banner" />

> **Tired of losing 40%–75% of GPU spend to Python GIL stalls, cold-start model loads, KV-cache recomputation, silent NCCL hangs, and CUDA OOMs?**
> Give **[Rahulchaube1/warpfabric](https://github.com/Rahulchaube1/warpfabric)** a **⭐ Star** and **🍴 Fork** to build open, blazing-fast, memory-safe AI infrastructure together!

</div>

---

## 🔥 Why WarpFabric Exists (The 7 Pain Points Bleeding AI Teams)

Individual Tensor Core GEMMs already hit 85%–95% of silicon roofline. Yet across 2025–2026 frontier lab studies ([DeepSeek DualPath](https://arxiv.org/abs/2602.21548), [Hugging Face 16-Library Async RL Survey](https://huggingface.co/blog/async-rl-training-landscape), [RidgeScope GPU Failure Forensics](https://ridgescope.ai/blog/failures-that-hide-from-your-dashboards), [Meta SPDL](https://arxiv.org/abs/2504.20067), and [849 Distributed DL Bug Study](https://arxiv.org/abs/2512.20345)), **40%–75% of total compute dollars and engineering velocity are wasted in the Python-glued seams between 7 siloed libraries**:

| Production Pain Point | Industry Reality (2025–2026 Evidence) | How **WarpFabric** Solves It |
| :--- | :--- | :--- |
| **1. Cold-Start Model Loading** | Sequential Safetensors reads & unused optimizer weights create 30–180s cold starts. | **`SafetensorsReader`** — Zero-copy `mmap` + Python Buffer Protocol views (`0.26 ms` open, **131.96× faster**) + parallel selective prefix skipping + BLAKE3 verification. |
| **2. Agentic KV-Cache I/O Wall** | Multi-turn agents hit **98.7% KV reuse**; Ampere→Blackwell I/O-to-compute ratio fell **14.4×**; exact prefix hashes break on a single timestamp shift. | **`TieredKvCache` + `SlabAllocator` + `WarpFabricKvConnector`** — 0.0% external fragmentation, RAM ↔ NVMe auto-spill/promote, **both prefix-chained AND position-independent modular block caching**, plus DualPath Eq. 9 solver. |
| **3. Python DataLoader & Padding Waste** | `multiprocessing` fork breaks CoW (+50 GB RAM bloat), pickles IPC batches, and pads variable sequences by 3–5×. | **`WarpDataLoader` + `pack_sequences_flat` + `WarpTokenizer`** — Zero-GIL Rust `mmap` prefetch ring (**6.42× faster**), FFD sequence packing (**99.9% utilization, 5.07× fewer padded tokens**), multi-core lossless tokenizer (**12.6×–18× faster**). |
| **4. Trial-and-Error CUDA OOMs** | Engineers guess `tp`, `dp`, `ep`, `gpu_memory_utilization`, and `ZeRO` stages until crashes hours into runs. | **`plan_inference` / `plan_training` / `warpfabric plan`** — Static pre-flight Zero-OOM VRAM & 5D parallelism solver for Dense, MoE, GQA, and DeepSeek MLA models + sync checkpoint stall quantifier. |
| **5. Async RL 60% GPU Idle Wall** | Synchronous GRPO batches idle training GPUs 60%+ of wall-clock time; full weight syncs abort 32K+ CoT rollouts. | **`AsyncRolloutBuffer` + `AtomicWeightStore`** — Bounded per-token versioned queue with TIS + OPSM staleness math + nanosecond double-buffered BLAKE3-verified LoRA / MoE-LoRA atomic pointer swaps. |
| **6. Silent Cluster Hangs & Fail-Slow Ranks** | `nvidia-smi` reports **100% GPU-Util** while `SM_ACTIVE` sits at **2%**; >50% of 512–1024 GPU jobs suffer fail-slow stragglers (>33% runtime tax). | **`inspect_host_hardware` + `diagnose_gpu_telemetry` + `detect_stragglers` + `FlightRecorder`** — Live Linux sysfs PCIe/IB inspector, SM-Active vs Engine-Active detector, comparative straggler Z-scores, and collective hang culprit pinpointing. |
| **7. Multi-Process Control Plane Overhead** | Python RPC loops add 1–10+ ms overhead and fail to exploit idle decode storage NICs. | **`PrefixDualPathRouter`** — Zero-allocation bitset prefix-affinity + DualPath Algorithm 1 P/D router (**24–27 µs/req**, >37,000 req/s on 2 cores). |

See [`docs/RESEARCH_EVIDENCE.md`](docs/RESEARCH_EVIDENCE.md) for all full academic and production citations.

---

## 📊 Measured Benchmarks (100% Real, Zero Mocks, 1-Command Reproducible)

Measured directly via `python3 benchmarks/run_benchmarks.py` and `warpfabric bench` on a modest **2-vCPU Linux x86_64 VM (Python 3.12.16, Rust 1.100.0 release build)** — speedups scale even further on 16–128 core production servers!

| Benchmark (Python API Head-to-Head) | Pure Python | **WarpFabric (Rust + PyO3)** | **Measured Speedup** | Key Benefit |
| :--- | ---: | ---: | ---: | :--- |
| **Safetensors Zero-Copy Open & Map** *(64 MiB, skip optimizer)* | `33.87 ms` | **`0.26 ms`** | **`131.96×`** | 0 bytes copied via Python Buffer Protocol |
| **Batch Tokenization** *(2,500 code/text docs, lossless)* | `213.95 ms` | **`16.98 ms`** | **`12.60×`** *(up to 18×)* | Zero-GIL multi-core Rayon encoding |
| **Shuffled Binary Shard DataLoader** *(32 MiB, 16K × 2KB)* | `116.27 ms` | **`18.11 ms`** | **`6.42×`** | Lock-free prefetch ring, zero fork/pickle |
| **KV Prefix Block Hashing** *(64K tokens / 1,024 blocks)* | `2.26 ms` | **`0.61 ms`** | **`3.69×`** | Rust BLAKE3 vs C-OpenSSL SHA-256 |
| **FFD Sequence Packing** *(5,000 seqs → 987 packs)* | `253.72 ms` | **`75.31 ms`** *(19.5 ms native)* | **`3.37×`** | **99.9% util** (`5.07×` fewer padded slots!) |
| **Prefix + DualPath Router** *(5,000 reqs, 1K prompts)* | `266.16 ms` | **`135.23 ms`** *(24.6 µs native)* | **`1.97×`** | Zero-alloc bitset worker affinity + DualPath |

### Native Rust Core Micro-Benchmarks (`warpfabric bench`)
- **`SlabAllocator` (10,000 alloc/free churn):** `2.73 ms` (**7.34M ops/sec**, **0.0% external fragmentation**)
- **`TieredKvCache` (10,240 zero-copy RAM block hits):** `0.94 ms` (**92 ns/lookup**)
- **`AtomicWeightStore` (100,000 consistent policy reads / 4 MiB verified LoRA swap):** `3.00 ms` (**30 ns/read**) | `5.52 ms` swap

Reproduce every number on your own machine in 10 seconds:
```bash
./target/release/warpfabric bench
python3 benchmarks/run_benchmarks.py
```
Full methodology and raw JSON outputs live in [`BENCHMARKS.md`](BENCHMARKS.md).

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph API["Zero-Friction Developer Surface (Drop-In for PyTorch, vLLM & SGLang)"]
        PY["Python SDK (PyO3 Zero-Copy Buffer Protocol & GIL Release)"]
        CLI["Single Static Rust CLI (plan | inspect | doctor | dualpath | bench)"]
        CRATE["Rust Crate (warpfabric-core)"]
    end

    subgraph ENGINE["WarpFabric Single-Process Memory-Safe Rust Core"]
        M1["SafetensorsReader (mmap + Parallel Prefix Skip + BLAKE3)"]
        M2["Virtual Tensor Memory (0%-Frag SlabAllocator + RAM/NVMe KV Cache)"]
        M3["WarpDataLoader (Lock-Free Prefetch + FFD Packer + Parallel Tokenizer)"]
        M4["Zero-OOM 5D Planner (Dense, MoE, GQA, DeepSeek MLA)"]
        M5["Async RL Sync (Versioned Ring + TIS/OPSM + Atomic LoRA Swapper)"]
        M6["Cluster Watchdog (Sysfs PCIe/IB Doctor + SM-Active + FlightRecorder)"]
        M7["PrefixDualPathRouter (Bitset Affinity + DualPath P/D Scheduling)"]
    end

    API --> ENGINE
```

---

## ⚡ 60-Second Quickstart

### Install

**Option 1: Direct from GitHub Releases (Instant Prebuilt Wheel — Zero Rust Needed)**
```bash
pip install https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/warpfabric-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl
```

**Option 2: From Source (Any OS — Linux, macOS Apple Silicon, Windows)**
```bash
git clone https://github.com/Rahulchaube1/warpfabric.git
cd warpfabric
pip install maturin && maturin develop --release
cargo build --release -p warpfabric-cli
```

*(PyPI `pip install warpfabric` and crates.io `cargo install warpfabric-cli` automated pipelines are configured in [`.github/workflows/release.yml`](.github/workflows/release.yml) — see [`docs/PUBLISHING_CHECKLIST.md`](docs/PUBLISHING_CHECKLIST.md).)*

### 1. CLI: Pre-Flight Zero-OOM Planner & Live Hardware Doctor
```bash
# Plan DeepSeek-V3-671B FP8 inference on 2x8 H100s BEFORE renting GPUs
warpfabric plan --model deepseek-v3-671b --nodes 2 --gpus 8 --vram 80 --precision fp8 --kv-precision fp8 --batch 64 --seq-len 32768

# Inspect host PCIe link widths (catches x16 -> x4 downgrades!), InfiniBand HCAs & RAM
warpfabric doctor

# Verify DeepSeek DualPath Prefill/Decode bandwidth regime
warpfabric dualpath --prefill 2 --decode 4 --gpus 8 --cnic 50 --snic 50 --dram 500
```

### 2. Python: Zero-Copy Safetensors + Tiered RAM/NVMe Agentic KV Cache
```python
import warpfabric as wf

# 131x faster zero-copy Safetensors open (skips optimizer states, 0 bytes copied!)
reader = wf.SafetensorsReader("model.safetensors")
views = reader.zero_copy_views(skip_prefixes=["optimizer."])
q_proj_view = memoryview(views["model.layers.0.q_proj"])

# Multi-tier RAM <-> NVMe KV cache with BOTH prefix & position-independent modular reuse
kv = wf.WarpFabricKvConnector(ram_capacity_bytes=512 * 1024**2, disk_dir="/mnt/nvme/kv", disk_capacity_bytes=10 * 1024**3)
kv.store_modular_segment("mcp_tool_schema", [101, 102, 103, 104], b"\x00" * 4096)
cached_kv = kv.fetch_modular_segment("mcp_tool_schema", [101, 102, 103, 104])  # Survives timestamp shifts!
```

### 3. Python: Async RL Rollout Buffer (TIS + OPSM) & Zero-Abort Atomic MoE-LoRA Sync
```python
import warpfabric as wf

buf = wf.AsyncRolloutBuffer(capacity=1024, max_staleness=2)
weights = wf.AtomicWeightStore()

# Atomic BLAKE3-verified MoE-LoRA adapter hot-swap (30ns consistent reads, zero rollout abort!)
ver, digest = weights.publish_delta(1, [("layers.0.experts.12.lora_A", b"\x01" * 4096)], is_lora_only=True, expert_id=12)

# Exact Truncated Importance Sampling + Off-Policy Sequence Masking (OPSM)
tis = wf.compute_tis_weights([-0.8, -0.4], [-0.7, -0.35], [0, 1], current_policy_version=1, advantage=-0.3, ratio_cap=5.0, enable_opsm=True)
```

### 4. Python: Catch Hidden Frozen NCCL Collectives & Fail-Slow Stragglers
```python
import warpfabric as wf

# Catches frozen collective even when nvidia-smi lies and says GPU-Util = 100%!
print(wf.diagnose_gpu_telemetry(
    rank=3, gr_engine_active_pct=99.8, sm_active_pct=1.5,
    kernel_launches_per_sec=0.0, pcie_tx_gb_s=0.0,
    sm_clock_mhz=1980.0, boost_clock_mhz=1980.0,
    expected_rdma=True, active_transport="IB",
))
# -> {'rank': 3, 'verdict': 'FrozenCollectiveBusyWait', 'severity': 'CRITICAL', ...}

# Pinpoints fail-slow straggler rank before it wastes 40%+ of cluster runtime
print(wf.detect_stragglers([(0, 100.1), (1, 100.4), (2, 99.8), (3, 178.4)]))
# -> {'straggler_ranks': [3], 'estimated_cluster_waste_pct': 43.9, ...}
```

Explore all 5 runnable examples in [`examples/`](examples/).

---

## 🤝 Contributing & Forking

WarpFabric is dual-licensed under **MIT / Apache-2.0** and built for the entire open-source AI community to fork, benchmark, and extend!
- Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for a 60-second setup and curated **Good First Issues**.
- Have an NVIDIA H100/H200/B200, AMD MI300X, or Apple Silicon Mac? Run `python3 benchmarks/run_benchmarks.py` and submit a **Benchmark Submission** issue!
- See [`ROADMAP.md`](ROADMAP.md) for upcoming v0.2 (`io_uring` direct NVMe, DLPack CUDA virtual memory, native vLLM V1 connector) and v0.3 (`libibverbs`/UCX RDMA + live eBPF cluster watchdog daemon).

---

## 👨‍💻 Author & Connect With Me

Hi, I'm **Rahul Chaube** — AI/ML systems engineer, Founder of **[EverestQ](https://www.everestqai.com/)**, and creator of **[WarpFabric](https://github.com/Rahulchaube1/warpfabric)**, the **[Blyx](https://www.blyx-lang.space/)** programming language, and **[BS Code](https://github.com/Rahulchaube1/Bcode)**. I build high-performance language-model systems, compilers, agent evaluations, and open-source developer infrastructure.

<p>
  <a href="https://github.com/Rahulchaube1"><img src="https://img.shields.io/badge/GitHub-Rahulchaube1-181717?style=for-the-badge&logo=github" alt="GitHub" /></a>
  <a href="https://www.linkedin.com/in/rahulchaube1/"><img src="https://img.shields.io/badge/LinkedIn-rahulchaube1-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>
  <a href="https://x.com/RahulChaube_"><img src="https://img.shields.io/badge/X-@RahulChaube__-000000?style=for-the-badge&logo=x&logoColor=white" alt="X / Twitter" /></a>
  <a href="https://huggingface.co/oncody"><img src="https://img.shields.io/badge/Hugging%20Face-oncody-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face" /></a>
  <a href="https://www.rahulchaube1.com/"><img src="https://img.shields.io/badge/Portfolio-rahulchaube1.com-3B28F5?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Portfolio" /></a>
  <a href="https://www.everestqai.com/"><img src="https://img.shields.io/badge/EverestQ-everestqai.com-4F46E5?style=for-the-badge&logo=sparkles&logoColor=white" alt="EverestQ" /></a>
</p>

| Channel | Link |
| :--- | :--- |
| **Portfolio & Contact** | [https://www.rahulchaube1.com/](https://www.rahulchaube1.com/) · [Contact](https://www.rahulchaube1.com/contact) |
| **GitHub** | [https://github.com/Rahulchaube1](https://github.com/Rahulchaube1) |
| **X (Twitter)** | [https://x.com/RahulChaube_](https://x.com/RahulChaube_) |
| **LinkedIn** | [https://www.linkedin.com/in/rahulchaube1/](https://www.linkedin.com/in/rahulchaube1/) |
| **Hugging Face** | [https://huggingface.co/oncody](https://huggingface.co/oncody) |
| **EverestQ** | [https://www.everestqai.com/](https://www.everestqai.com/) |
| **Other Flagship Projects** | [Blyx Language](https://www.blyx-lang.space/) · [BS Code Agentic IDE](https://github.com/Rahulchaube1/Bcode) |

---

## 💖 Sponsor WarpFabric

Building open-source, vendor-neutral AI infrastructure takes deep research, hardware testing, and relentless engineering. If **WarpFabric** saves your team GPU hours, prevents OOMs, or speeds up your AI stack, consider sponsoring ongoing development:

<p>
  <a href="https://github.com/sponsors/Rahulchaube1"><img src="https://img.shields.io/badge/Sponsor%20on%20GitHub-Rahulchaube1-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors" /></a>
  <a href="https://buymeacoffee.com/rahulchaube"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-rahulchaube-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black" alt="Buy Me a Coffee" /></a>
</p>

- **Enterprise / AI Lab Sponsorship:** Need custom RDMA/NVMe KV connectors, PyTorch/vLLM integration, or multi-node cluster diagnostics? Reach out via [rahulchaube1.com/contact](https://www.rahulchaube1.com/contact) or [everestqai.com](https://www.everestqai.com/).

---

## 📜 Citation & License

Dual-licensed under **MIT** ([`LICENSE-MIT`](LICENSE-MIT)) or **Apache-2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)) at your option. See [`CITATION.cff`](CITATION.cff) to cite WarpFabric in papers and technical reports.

<div align="center">
  <strong>⭐ If WarpFabric helps you, please Star & Fork the repo so more AI engineers can discover it! ⭐</strong>
</div>
