# WarpFabric Architecture

## Design Philosophy: Collapse the 7 Silos Into One Zero-Copy Rust Fabric

Modern AI infrastructure suffers from **horizontal fragmentation**. Teams stitch together `PyTorch`, `DataLoader`, `Safetensors`, `NCCL`, `Ray`, `vLLM/SGLang`, and `LMCache/Mooncake/NIXL` using Python glue, pickling, and multi-process RPCs. While individual Tensor Core GEMMs run near hardware roofline (85–95%), **40%–75% of wall-clock time and GPU spend is lost at the system seams**:

1. **Cold starts & checkpoint I/O** (sequential file seeks + synchronous checkpoint cluster freezes).
2. **Agentic long-context KV-cache movement** (I/O-to-compute ratio dropped 14.4× from Ampere to Blackwell; multi-turn agents hit 95–98.7% KV reuse and saturate prefill storage NICs while decode NICs sit idle).
3. **Training–Inference RL idle gaps** (synchronous rollouts idle training GPUs 60%+ of wall-clock time; full-weight broadcasts abort long CoT trajectories).
4. **Python GIL & multi-process overhead** (fork/CoW RAM duplication in DataLoader, pickle IPC, 5–20 µs eager dispatch overhead, multi-process control-plane RPC bloat).
5. **Silent cluster failures** (`nvidia-smi` reporting 100% GPU-Util while `SM_ACTIVE` sits at ~2% during frozen NCCL collectives, PCIe `x16→x4` downgrades, thermal clock-halving, or fail-slow stragglers).

**WarpFabric** moves all seven hot-path control planes and data-movement fabrics into a single **memory-safe, zero-GIL Rust core (`warpfabric-core`)**, exposing thin zero-copy PyO3 bindings (`warpfabric`) and a standalone CLI binary (`warpfabric`).

```mermaid
flowchart TB
    subgraph FRONT["Developer Surface (Zero Hot-Path Python Logic)"]
        PY["Python SDK (PyTorch & vLLM/SGLang Drop-In Wrappers)"]
        CLI["Static Rust CLI (plan | inspect | doctor | dualpath | bench)"]
        RS["Native Rust Crate (warpfabric-core)"]
    end

    subgraph CORE["WarpFabric Zero-GIL Rust Core"]
        M1["1. Safetensors Streamer (mmap + Rayon Parallel + Prefix Skip + BLAKE3)"]
        M2["2. Virtual Tensor Memory (0%-Frag Slab Allocator + RAM/NVMe KV Cache + DualPath)"]
        M3["3. Parallel DataLoader (Lock-Free Prefetch Ring + FFD Packer + Multi-Core Tokenizer)"]
        M4["4. Pre-Flight Zero-OOM Planner (Dense / MoE / GQA / MLA + 5D Solver)"]
        M5["5. Async RL Engine (Bounded Version Ring + TIS/OPSM + Atomic LoRA/MoE Swapper)"]
        M6["6. Cluster Watchdog (Sysfs PCIe/IB Doctor + SM-Active Detector + Flight Recorder)"]
        M7["7. Prefix-Affinity & DualPath Router (Sub-ms P/D Scheduling)"]
    end

    FRONT --> CORE
```

---

## Subsystem Deep Dives

### 1. Parallel Safetensors Streamer (`crates/warpfabric-core/src/safetensors.rs`)
- Parses the official Hugging Face `.safetensors` binary format (`u64` LE header size + JSON index + payload) with strict bounds, integer-overflow, and `numel * dtype_itemsize` validation (mitigating malformed checkpoint DoS).
- Uses read-only `mmap` (`memmap2`) so metadata inspection and selective tensor slicing touch **zero** unused disk pages.
- `stream_into_contiguous_buffer()` pre-calculates 64-byte aligned offsets into one contiguous slab, filters out skipped prefixes (e.g., `optimizer.*`, unused adapters) *before* touching storage, and copies active tensors in parallel across all CPU cores via Rayon disjoint mutable slice splitting.

### 2. Virtual Tensor Memory & Multi-Tier KV-Cache (`crates/warpfabric-core/src/vtm.rs`)
- **`SlabAllocator`:** OS-style fixed-page virtual memory table mapping arbitrary virtual tensor handles onto non-contiguous physical pages—structurally guaranteeing **0.0% external fragmentation** under heavy dynamic sequence churn and O(1) alloc/free.
- **`TieredKvCache`:** Sharded `DashMap` Tier-0 RAM pool paired with an automatic Tier-1 NVMe/local-disk spillover store (`*.wfkv` content-addressed blocks). Cold blocks spill to disk instead of triggering costly prefill recomputation; hits on Tier 1 automatically promote back to Tier 0.
- **Dual Hashing Strategy:**
  - `hash_prefix_block`: Chained `BLAKE3(parent || tokens)` matching PagedAttention / RadixAttention exact prefix reuse.
  - `hash_modular_segment`: Position-independent `BLAKE3(namespace || tokens)` enabling KV reuse for system prompts, MCP tool schemas, and RAG chunks even when upstream prompt timestamps or chunk ordering change.
- **`analyze_dualpath_bandwidth`:** Implements DeepSeek DualPath (`arXiv:2602.21548v2`, Eq. 9) bottleneck-free Prefill/Decode ratio verification:
  $$\frac{s}{g-s} \le \frac{P}{D} \le \min\left\{\frac{g-2s}{s},\;\frac{g-s}{2s},\;\frac{M/(Bs)-3}{2}\right\}$$

### 3. GIL-Free DataLoader, Sequence Packer & Tokenizer (`crates/warpfabric-core/src/dataloader.rs`)
- **`BinaryShardDataset`:** Replaces Python `multiprocessing` workers (which duplicate pages via Copy-on-Write refcounting and serialize batches through `pickle`) with a single-process `mmap` + background `crossbeam-channel` bounded prefetch ring + Rayon parallel batch gather.
- **`pack_sequences`:** First-Fit Decreasing (FFD) bin packing consolidates variable-length LLM/RL sequences into fixed context lengths and emits exact segment lengths (`cu_seqlens` compatible with FlashAttention varlen), typically achieving **95%–99.9% token utilization**.
- **`WarpTokenizer`:** Multi-core lossless byte-level + subword longest-match encoder releasing Python's GIL via `py.allow_threads(...)`.

### 4. Static Pre-Flight Zero-OOM 5D Planner (`crates/warpfabric-core/src/planner.rs`)
- Models exact memory geometry for Dense (`Llama-3.1`, `Qwen3-32B`) and Sparse MoE / MLA architectures (`Mixtral-8x22B`, `Qwen3-235B-A22B`, `DeepSeek-V3-671B`).
- Distinguishes GQA KV footprint ($2 \cdot L \cdot H_{kv} \cdot D \cdot b$) from DeepSeek MLA compressed latent footprint ($L \cdot (r_{kv} + d_{\text{rope}}) \cdot b$), models ZeRO-1/2/3 & FSDP2 sharding, LoRA trainable fractions, FlashAttention selective activation checkpointing, and quantifies synchronous checkpoint freeze times.

### 5. Async RL Rollout Buffer & Atomic LoRA/MoE Sync (`crates/warpfabric-core/src/rl_sync.rs`)
- **`AsyncRolloutBuffer`:** Bounded version-tagged queue supporting per-token `policy_version` arrays so long-horizon chain-of-thought rollouts survive mid-sequence weight swaps without aborting.
- **TIS + OPSM Math:** Computes clipped Truncated Importance Sampling ratios $\min(\rho_{\text{cap}}, \exp(\log \pi_\theta - \log \pi_{\text{old}}))$ and masks negative-advantage stale off-policy tokens to zero.
- **`AtomicWeightStore`:** Double-buffered `RwLock<Arc<PolicySnapshot>>` with BLAKE3-verified `WeightDeltaPacket` framing—readers acquire consistent immutable weight snapshots in nanoseconds without ever witnessing torn layers.

### 6. Hardware-Truth Cluster Watchdog & Flight Recorder (`crates/warpfabric-core/src/diagnostics.rs`)
- **`inspect_host_hardware`:** Directly reads Linux `/sys/bus/pci/devices/*/current_link_width` vs `max_link_width`, `/sys/class/infiniband`, and `/proc/meminfo` with zero external daemon dependencies.
- **`diagnose_gpu_telemetry`:** Correlates `GR_ENGINE_ACTIVE`, `SM_ACTIVE`, kernel launch rates, PCIe TX throughput, SM clocks, and negotiated fabric transport to unmask frozen collectives, checkpoint stalls, thermal/power throttling, and silent InfiniBand→TCP fallbacks.
- **`detect_stragglers` & `FlightRecorder`:** Computes per-group CV and Z-scores to catch fail-slow ranks, and compares per-rank circular collective fingerprints `(seq_id, op, bytes, dtype)` to pinpoint the exact rank causing a hang.

### 7. Prefix-Affinity & DualPath Router (`crates/warpfabric-core/src/router.rs`)
- Uses sharded concurrent `DashMap` prefix-block location tables combined with DualPath Algorithm 1 (load-balanced `unfinished_tokens` + `disk_read_queue_len`) to select `(PrefillEngine, DecodeEngine, PeDirectRead | DeIndirectRdmaRead)` in microseconds.
