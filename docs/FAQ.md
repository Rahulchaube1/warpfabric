# Frequently Asked Questions (FAQ)

### 1. Does WarpFabric replace PyTorch or vLLM?
**No—it supercharges them immediately as a drop-in Rust fabric.** You don't rewrite your models or abandon PyTorch's 2M+ ecosystem. WarpFabric eliminates the exact system-boundary bottlenecks where AI companies and developers lose 40–75% of wall-clock time: Safetensors cold opens, Python DataLoader multiprocessing overhead, KV-cache NVMe spillover & modular block reuse, async RL rollout buffering & LoRA hot-swapping, pre-flight OOM planning, and silent cluster hang diagnosis.

### 2. Does WarpFabric require a GPU or CUDA to install and run?
**No!** WarpFabric ships as a pure memory-safe Rust binary & Python wheel with **zero CUDA/NVCC compile-on-install requirements**. It runs on Linux, macOS (Apple Silicon & Intel), and Windows—on laptops, CPU data prep nodes, and multi-node H100/H200/B200/MI300X GPU clusters alike.

### 3. Why Rust instead of C++?
Recent 2026 security audits exposed 10+ memory-safety CVEs (including server Use-After-Free vulnerabilities) in C/C++ AI runtimes, while Python AI control planes hit 10–15× latency/memory overhead walls. Rust delivers C++-class zero-cost performance, native multi-core Rayon parallelism outside the Python GIL, and compile-time memory safety.

### 4. Are the benchmarks real and reproducible?
**Yes — 100%.** Every benchmark number in `README.md` and `BENCHMARKS.md` comes directly from running `warpfabric bench` and `python benchmarks/run_benchmarks.py` with zero mocked delays and full hardware specs disclosed.

### 5. How can I contribute or sponsor?
- Fork the repo and check [CONTRIBUTING.md](../CONTRIBUTING.md) for high-impact Good First Issues.
- Submit hardware benchmarks from H100, H200, B200, AMD MI300X, or Apple Silicon via our Benchmark Submission issue template.
- Support ongoing open-source development via [GitHub Sponsors](https://github.com/sponsors/Rahulchaube1) or [Buy Me a Coffee](https://buymeacoffee.com/rahulchaube).
