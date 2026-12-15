# WarpFabric Roadmap

WarpFabric is built using a disciplined **Wedge-to-Platform** strategy: every release ships **100% working, tested, benchmarked Rust + Python capabilities** that deliver immediate wins inside existing PyTorch, vLLM, and SGLang workflows—then expands into a full unified AI runtime.

## ✅ v0.1.0 — The Unified Zero-Copy Rust Fabric (Shipped Today)
- [x] **Module 1:** Zero-copy `mmap` + Rayon parallel `.safetensors` streamer with selective prefix skipping & BLAKE3 verification (`SafetensorsReader`).
- [x] **Module 2:** Zero-fragmentation Virtual Tensor Memory (`SlabAllocator`), multi-tier RAM ↔ NVMe KV cache (`TieredKvCache`), prefix-chained AND position-independent modular block hashing, and DeepSeek DualPath bandwidth solver.
- [x] **Module 3:** GIL-free lock-free Rust prefetch `BinaryShardLoader` / `WarpDataLoader`, First-Fit Decreasing sequence packer (`pack_sequences`), and multi-core lossless `WarpTokenizer`.
- [x] **Module 4:** Deterministic Pre-Flight Zero-OOM VRAM & 5D Parallelism Planner (`plan_inference`, `plan_training`) supporting Dense, MoE, GQA, and DeepSeek MLA models.
- [x] **Module 5:** Async RL rollout ring buffer with per-token policy versioning + TIS/OPSM staleness (`AsyncRolloutBuffer`) and double-buffered zero-abort atomic LoRA/MoE weight swapper (`AtomicWeightStore`).
- [x] **Module 6:** Hardware-truth cluster doctor (`inspect_host_hardware` reading real Linux PCIe/IB sysfs), SM-Active vs Engine-Active frozen-collective detector, per-rank straggler analyzer, and Collective Flight Recorder.
- [x] **Module 7:** Sub-millisecond prefix-affinity & DualPath Prefill/Decode request router (`PrefixDualPathRouter`).
- [x] Full PyO3 Python bindings (`warpfabric`), single static Rust CLI (`warpfabric`), cross-platform CI/CD, and reproducible benchmarks.

## 🚧 v0.2.0 — Kernel-Bypass I/O & Native DLPack / vLLM V1 Integration
- [ ] Feature-gated Linux `io_uring` direct-NVMe KV-cache tier (`O_DIRECT` aligned async reads/writes).
- [ ] Zero-copy DLPack & CUDA Virtual Memory (`cuMemCreate` / `cuMemMap`) GPU slab backing for PyTorch & JAX tensors.
- [ ] Native `vLLM V1` `KVConnectorBase_V1` drop-in plugin + `SGLang HiCache` adapter.
- [ ] Parquet / Lance / WebDataset native Rust multimodal shard readers (with SIMD JPEG/audio prefetch).

## 🔮 v0.3.0 — RDMA / NIC-QoS Fabric & Live Cluster Watchdog Daemon
- [ ] Pluggable `libibverbs` / UCX / RoCEv2 CNIC-centric RDMA mover with InfiniBand Virtual Lane (VL) & DSCP QoS isolation.
- [ ] Live `warpfabric-agent` eBPF + DCGM/ROCm-SMI sidecar emitting Prometheus/OpenTelemetry metrics and automatic CoW checkpoint + straggler node eviction.
- [ ] Distributed multi-node `AtomicWeightStore` over RDMA for zero-abort GRPO/RLHF MoE-LoRA training at 64–1,024+ GPU scale.

## 🌟 v1.0.0 — Full Portable Execution Runtime
- [ ] Unified Rust continuous co-scheduler running bit-identical forward rollouts and backward passes via portable Tile/MLIR backends (NVIDIA, AMD ROCm, Apple Metal, Intel XPU).
