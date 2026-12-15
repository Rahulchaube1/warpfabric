# AGENTS.md — WarpFabric Guide for AI Coding Agents

This repository contains **WarpFabric**, a memory-safe Rust core (`warpfabric-core`) with zero-copy PyO3 Python bindings (`warpfabric`) and a standalone Rust CLI (`warpfabric-cli`).

## Repository Layout
- `crates/warpfabric-core/` — Pure Rust engine (7 modules: `safetensors`, `vtm`, `dataloader`, `planner`, `rl_sync`, `diagnostics`, `router`).
- `crates/warpfabric-py/` — PyO3 native extension (`warpfabric._native`) exposing zero-copy Buffer Protocol (`MmapTensorView`) and GIL-free Rust calls.
- `crates/warpfabric-cli/` — Single-binary CLI (`warpfabric plan`, `inspect`, `doctor`, `dualpath`, `bench`).
- `python/warpfabric/` — High-level Python API, PyTorch & vLLM/SGLang compatibility adapters, and `warpfabric-py` entry point.
- `tests/` — Python integration tests (`pytest`).
- `examples/` — 5 runnable CPU-only end-to-end examples.
- `benchmarks/` — Reproducible Python + Rust benchmark suite.

## Build & Verification Commands
```sh
cargo fmt --all -- --check
cargo test --locked -p warpfabric-core -p warpfabric-cli
cargo clippy -p warpfabric-core -p warpfabric-cli --all-targets -- -D warnings
maturin develop --release --locked
pytest -v tests/
```

## Engineering Conventions
- Keep hot-path Python/Rust FFI zero-copy or direct PyO3 object construction (avoid JSON round-trips on hot paths).
- Preserve all existing public Python and Rust signatures unless version-bumped.
- Report only verified, reproducible benchmark measurements and keep CPU-only examples runnable without GPU weights.
- Never commit secrets or credentials.
