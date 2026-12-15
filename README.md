# ![WarpFabric](https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/assets/warpfabric.png)

**WarpFabric** is a Rust library with Python bindings and a command-line interface for working with language model checkpoints, key/value (KV) caches and GPU memory estimates.

Use the planner before you allocate a GPU, inspect a Safetensors file without loading every tensor, or add a RAM and disk cache to an existing inference loop. Each component runs in your process. The examples below run on a CPU without model weights.

[Examples](https://github.com/Rahulchaube1/warpfabric/tree/main/examples) ·
[Architecture](https://github.com/Rahulchaube1/warpfabric/blob/main/ARCHITECTURE.md) ·
[Benchmarks](https://github.com/Rahulchaube1/warpfabric/blob/main/BENCHMARKS.md) ·
[Contributing](https://github.com/Rahulchaube1/warpfabric/blob/main/CONTRIBUTING.md)

## Installation

These commands build version 0.1.0 from the Git tag. Install Git, [stable Rust](https://rustup.rs/) and a C compiler first.

### Python

Use Python 3.9–3.13. The following commands create a virtual environment on Linux or macOS.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install "git+https://github.com/Rahulchaube1/warpfabric.git@v0.1.0"
```

The Python package includes the `warpfabric-py` command for planning and host diagnostics.

### Rust CLI

Install the standalone CLI for checkpoint inspection, bandwidth analysis and native benchmarks. It also includes the planner and host diagnostics.

```sh
cargo install --locked --git https://github.com/Rahulchaube1/warpfabric --tag v0.1.0 warpfabric-cli
```

To use the library from Rust, add the core crate to your project's `Cargo.toml` under `[dependencies]`.

```toml
warpfabric-core = { git = "https://github.com/Rahulchaube1/warpfabric", tag = "v0.1.0" }
```

## How many sequences fit on one GPU?

Consider Llama 3.1 8B with BF16 weights, an FP16 KV cache and a context of 8,192 tokens per sequence. Start with a batch of four on a 24 GiB GPU.

```sh
warpfabric-py plan --model llama-3.1-8b --gpus 1 --vram 24 \
  --precision bf16 --kv-precision fp16 --seq-len 8192 --batch 4
```

The planner estimates **20.46 GiB** per GPU. Change `--batch 4` to `--batch 8` and the KV cache doubles from 4 to 8 GiB. The weights stay the same, but the total rises to **24.46 GiB**.

![Estimated GPU memory at batch sizes four and eight. The larger batch exceeds the 24 GiB budget by 0.46 GiB.](https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/assets/memory-plan.png)

The planner uses model presets and a fixed runtime allowance. It reports binary units (GiB) in fields ending in `_gb`. Check peak memory with your own inference engine before sizing a deployment.

## Reuse a prompt prefix

`WarpFabricKvConnector` stores blocks of bytes supplied by your inference engine. Each key depends on the tokens in the block and the hash of the previous block. Lookup stops at the first miss.

This example uses two tokens per block and short byte strings in place of model data.

```python
from warpfabric import WarpFabricKvConnector

cache = WarpFabricKvConnector(ram_capacity_bytes=4096, block_tokens=2)
cache.store_prefix_blocks([10, 11, 12, 13], [b"first", b"second"])

# Append two tokens. Both original blocks still match.
matched, blocks = cache.fetch_prefix_blocks([10, 11, 12, 13, 14, 15])
assert matched == 4
assert blocks == [b"first", b"second"]

# Change the third token. Only the first block matches.
matched, blocks = cache.fetch_prefix_blocks([10, 11, 99, 13])
assert matched == 2
assert blocks == [b"first"]
```

Use a separate cache for each model and adapter configuration. The prefix key only includes token history. Your application handles tensor serialization and decides when reuse is valid. See the [disk spill example](https://github.com/Rahulchaube1/warpfabric/blob/main/examples/02_tiered_kv_cache_agent.py) for a cache larger than its RAM budget.

## Examples

| Task | Entry points | Example |
| --- | --- | --- |
| Estimate inference or training memory | `plan_inference`, `plan_training` | [Compare model plans](https://github.com/Rahulchaube1/warpfabric/blob/main/examples/01_zero_oom_planner.py) |
| Read selected tensors and pack batches | `stream_safetensors_state_dict`, `WarpDataLoader`, `pack_sequences` | [Read a checkpoint and a binary shard](https://github.com/Rahulchaube1/warpfabric/blob/main/examples/03_fast_dataloader_and_stream.py) |
| Track rollout staleness and update adapter weights | `AsyncRolloutBuffer`, `AtomicWeightStore` | [Synchronize policy versions](https://github.com/Rahulchaube1/warpfabric/blob/main/examples/04_async_rl_lora_sync.py) |
| Investigate slow workers and mismatched collectives | `detect_stragglers`, `FlightRecorder` | [Analyze rank telemetry](https://github.com/Rahulchaube1/warpfabric/blob/main/examples/05_cluster_stall_watchdog.py) |

## Development

From the repository root, activate a Python virtual environment and run the following commands.

```sh
python -m pip install 'maturin>=1.7,<2' pytest
maturin develop --release --locked
cargo test --locked -p warpfabric-core -p warpfabric-cli
python -m pytest -q tests/
```

Run `python benchmarks/run_benchmarks.py` for the Python comparisons or `warpfabric bench` for the native microbenchmarks. The Safetensors comparison times the creation of mapped views and a read of the first and last byte of each selected tensor. The Python baseline copies all selected bytes. To measure end-to-end load time, include the work your application does with those views.

## Project

Created by [Rahul Chaube](https://github.com/Rahulchaube1). See the [citation metadata](https://github.com/Rahulchaube1/warpfabric/blob/main/CITATION.cff) for research use or [sponsor the project](https://github.com/sponsors/Rahulchaube1).

Available under the [MIT License](https://github.com/Rahulchaube1/warpfabric/blob/main/LICENSE-MIT) or [Apache License 2.0](https://github.com/Rahulchaube1/warpfabric/blob/main/LICENSE-APACHE), at your option.
