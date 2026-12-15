# Contributing to WarpFabric

Thank you for helping build the fastest, cleanest open-source tensor fabric for AI developers and labs! Everyone is welcome to fork, experiment, submit hardware benchmarks, report issues, and ship PRs.

## Quick Local Dev Setup

### Prerequisites
- **Rust** (stable via [rustup.rs](https://rustup.rs/))
- **Python 3.9+** with `pip install maturin pytest`

### Build & Test Everything in 60 Seconds
```bash
git clone https://github.com/Rahulchaube1/warpfabric.git
cd warpfabric

# 1. Run all Rust unit tests & CLI release build
cargo test -p warpfabric-core
cargo build --release -p warpfabric-cli

# 2. Compile & install the native Rust-backed Python wheel
maturin develop --release

# 3. Run Python integration tests & examples
pytest -v tests/
python benchmarks/run_benchmarks.py
```

## High-Impact Good First Issues (Great Ways to Contribute!)

1. **New Model Presets (`crates/warpfabric-core/src/planner.rs`):** Add verified specs for Gemma-3, Command-A, MiniMax, GLM, Kimi, or vision-language models.
2. **Real `io_uring` / GPUDirect / RDMA Backends (`crates/warpfabric-core/src/vtm.rs`):** Add feature-gated Linux `io_uring` async NVMe spillover and `libibverbs`/UCX RDMA transport plugins.
3. **PyTorch / vLLM / SGLang Native Connectors (`python/warpfabric/`):** Expand zero-copy DLPack tensor views and native vLLM V1 `KVConnectorBase_V1` hooks.
4. **Hardware Benchmark Submissions:** Run `warpfabric bench` and `python benchmarks/run_benchmarks.py` on NVIDIA H100/H200/B200, AMD MI300X/MI355X, or Apple Silicon and open a **Benchmark Submission** issue!
5. **CLI & Observability (`crates/warpfabric-cli`):** Add Prometheus metrics exporter and live DCGM/ROCm-SMI polling to `warpfabric doctor`.

## Code Standards
- **Zero fake benchmarks:** Every performance claim must be reproducible via `benchmarks/` or `warpfabric bench`.
- **Memory safety first:** Avoid `unsafe` outside strictly bounds-checked FFI/`mmap` boundaries with explicit `// SAFETY:` comments.
- **Keep Python hot-path free:** Heavy loops, hashing, packing, and I/O belong in `warpfabric-core` with `py.allow_threads(...)` releasing the GIL.
- **Formatting & linting:** Run `cargo fmt --all` and `cargo clippy --all-targets -- -D warnings` before opening a PR.

## Dual Licensing
By contributing, you agree that your contributions will be dual-licensed under both **MIT** and **Apache-2.0**.
