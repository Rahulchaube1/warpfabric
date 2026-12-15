# ![WarpFabric](https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/assets/warpfabric.png)

**WarpFabric** is a Rust library with Python bindings and a command-line interface for working with language model checkpoints, key/value (KV) caches and GPU memory estimates.

Use the planner before you allocate a GPU, inspect a Safetensors file without loading every tensor, or add a RAM and disk cache to an existing inference loop. Each component runs in your process. The examples below run on a CPU without model weights.

[Website & Planner](https://rahulchaube1.github.io/warpfabric/) ·
[PyPI](https://pypi.org/project/warpfabric/) ·
[crates.io](https://crates.io/crates/warpfabric-cli) ·
[docs.rs](https://docs.rs/warpfabric-core) ·
[Examples](https://github.com/Rahulchaube1/warpfabric/tree/main/examples) ·
[Architecture](https://github.com/Rahulchaube1/warpfabric/blob/main/ARCHITECTURE.md) ·
[Benchmarks](https://github.com/Rahulchaube1/warpfabric/blob/main/BENCHMARKS.md) ·
[Contribute](#contribute) ·
[Sponsor](#sponsor-warpfabric)

![Animated comparison of the CLI planner at batch sizes 4, 8 and 6. The estimates are 20.46, 24.46 and 22.46 GiB on a 24 GiB GPU.](https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/assets/planner-demo.gif)

## Installation

### Python (PyPI)

Prebuilt wheels are published on [PyPI](https://pypi.org/project/warpfabric/) for Python 3.12 and 3.13 on Linux x86-64 (glibc 2.35+), macOS Apple Silicon and Windows x64, with a source distribution for Python 3.9–3.13.

```sh
pip install warpfabric
```

The Python package includes the `warpfabric-py` command for planning and host diagnostics.

### Rust (crates.io)

Install the standalone CLI from [crates.io](https://crates.io/crates/warpfabric-cli):

```sh
cargo install warpfabric-cli
```

Or add [`warpfabric-core`](https://crates.io/crates/warpfabric-core) to your project's `Cargo.toml`:

```toml
warpfabric-core = "0.1.0"
```

### Prebuilt binaries

Choose the wheel for your operating system and CPython version. The CLI runs independently of Python. Linux binaries require glibc 2.35 or newer.

| Platform | Python 3.12 | Python 3.13 | Standalone CLI |
| --- | --- | --- | --- |
| Linux x86-64 | [Wheel](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/warpfabric-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl) | [Wheel](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/warpfabric-0.1.0-cp313-cp313-manylinux_2_34_x86_64.whl) | [tar.gz](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/warpfabric-cli-linux-x86_64.tar.gz) |
| macOS Apple Silicon | [Wheel](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/warpfabric-0.1.0-cp312-cp312-macosx_11_0_arm64.whl) | [Wheel](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/warpfabric-0.1.0-cp313-cp313-macosx_11_0_arm64.whl) | [tar.gz](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/warpfabric-cli-macos-arm64.tar.gz) |
| Windows x64 | [Wheel](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/warpfabric-0.1.0-cp312-cp312-win_amd64.whl) | [Wheel](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/warpfabric-0.1.0-cp313-cp313-win_amd64.whl) | [ZIP](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/warpfabric-cli-windows-x86_64.zip) |

Check your download against the [Linux checksums](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/SHA256SUMS.txt) or the [macOS and Windows checksums](https://github.com/Rahulchaube1/warpfabric/releases/download/v0.1.0/SHA256SUMS-desktop.txt). On Linux use `sha256sum`, on macOS use `shasum -a 256`, and on Windows use `Get-FileHash`.

To install a wheel, open the download directory in an active virtual environment and run

```sh
python -m pip install --no-index --find-links . warpfabric==0.1.0
```

For the CLI, extract the archive and run `./warpfabric --help` or `.\warpfabric.exe --help` on Windows.

### Windows with Scoop

```powershell
scoop install https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/packaging/scoop/warpfabric.json
warpfabric --version
```

### Docker

The [Linux x86-64 image](https://github.com/Rahulchaube1/warpfabric/pkgs/container/warpfabric) includes both the Rust CLI and Python 3.12 bindings. The default entry point is the CLI.

```sh
docker run --rm ghcr.io/rahulchaube1/warpfabric:0.1.0 --version
docker run --rm --entrypoint python ghcr.io/rahulchaube1/warpfabric:0.1.0 \
  -c "import warpfabric as wf; print(wf.__version__)"
```

### Homebrew

The [CLI formula](https://github.com/Rahulchaube1/warpfabric/blob/main/Formula/warpfabric.rb) builds from source. Review the formula before trusting it. On Homebrew versions without a `trust` command, omit the second line.

```sh
brew tap rahulchaube1/warpfabric https://github.com/Rahulchaube1/warpfabric.git
brew trust --formula rahulchaube1/warpfabric/warpfabric
brew install rahulchaube1/warpfabric/warpfabric
```

### Shell & PowerShell installers (SHA-256 verified)

```sh
# Linux x86-64 / macOS Apple Silicon
curl -fsSL https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/install.sh | sh
```

```powershell
# Windows x64
irm https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/install.ps1 | iex
```

### Nix Flake

```sh
nix run github:Rahulchaube1/warpfabric -- --version
```

### Build from source

Install Git, [stable Rust](https://rustup.rs/) and a C compiler first.

#### Python

Use Python 3.9–3.13. The following commands create a virtual environment on Linux or macOS.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install "git+https://github.com/Rahulchaube1/warpfabric.git@v0.1.0"
```

The Python package includes the `warpfabric-py` command for planning and host diagnostics.

#### Rust CLI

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

![Appending two tokens preserves both cached blocks. Editing the third token leaves one match. Editing the first token invalidates the entire prefix.](https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/assets/prefix-demo.gif)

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

## Read a checkpoint selectively

A training checkpoint can contain both model weights and optimizer state. If you only need the weights, filter tensor names before creating the mapped views. This example writes a small file with two tensors, then reads just one.

![Two 16-byte tensors in a Safetensors file. The reader maps layer.weight and skips optimizer.m.](https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/assets/tensor-views.png)

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from warpfabric import SafetensorsReader, write_safetensors

with TemporaryDirectory() as directory:
    path = str(Path(directory) / "sample.safetensors")
    write_safetensors(path, [
        ("layer.weight", "F32", [2, 2], bytes(16)),
        ("optimizer.m", "F32", [2, 2], bytes(16)),
    ])
    reader = SafetensorsReader(path)
    views = reader.zero_copy_views(skip_prefixes=["optimizer."])
    assert set(views) == {"layer.weight"}
    assert memoryview(views["layer.weight"]).nbytes == 16
    del views, reader
```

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

## Contribute

**[Star the repository](https://github.com/Rahulchaube1/warpfabric)** to bookmark it and help other developers find it. Use **Watch → Custom → Releases** on GitHub for new version notifications.

| Ways to help | What to include |
| --- | --- |
| [Share a benchmark](https://github.com/Rahulchaube1/warpfabric/issues/new?template=benchmark_submission.yml) | Run `warpfabric bench` or the Python benchmark script. Include the raw output, CPU, RAM, storage type, OS and package version. CPU-only results are welcome. |
| [Report a bug](https://github.com/Rahulchaube1/warpfabric/issues/new?template=bug_report.yml) | Include a minimal example with synthetic data, the result you expected and what happened. Remove private prompts, file paths and credentials. |
| [Request a feature](https://github.com/Rahulchaube1/warpfabric/issues/new?template=feature_request.yml) | Describe the workload and where it slows down. For a new model preset, link the public model configuration. |
| [Start a discussion](https://github.com/Rahulchaube1/warpfabric/discussions) | Ask about a design choice or share how you integrated WarpFabric into your application. |

### Send a pull request

1. [Fork WarpFabric](https://github.com/Rahulchaube1/warpfabric/fork), clone your fork and create a branch. Check [open issues](https://github.com/Rahulchaube1/warpfabric/issues) for work already in progress.
2. Make one focused change. A small example, a regression test or a documented model preset is a good first contribution.
3. Run the [development checks](#development) and follow the [contribution guide](https://github.com/Rahulchaube1/warpfabric/blob/main/CONTRIBUTING.md). For Rust changes, include `cargo fmt --all -- --check` and Clippy.
4. [Open a pull request](https://github.com/Rahulchaube1/warpfabric/compare) against `main`. Describe how to reproduce the change and include before-and-after measurements for performance work.

Report security concerns through the [security policy](https://github.com/Rahulchaube1/warpfabric/security/policy).

## Sponsor WarpFabric

Sponsorship supports the maintainer’s work on release testing, documentation and benchmarks across different CPUs, storage devices and GPUs. If your team relies on WarpFabric, a recurring contribution helps cover ongoing maintenance.

[**Sponsor monthly**](https://github.com/sponsors/Rahulchaube1?frequency=recurring) ·
[**Give once**](https://github.com/sponsors/Rahulchaube1?frequency=one-time) ·
[**Buy Me a Coffee**](https://buymeacoffee.com/rahulchaube)

Teams with access to hardware can also contribute by running the [benchmark suite](https://github.com/Rahulchaube1/warpfabric/tree/main/benchmarks) and sharing reproducible results. For hardware sponsorship or a research collaboration, [contact Rahul Chaube](https://www.rahulchaube1.com/contact).

## Citation and license

Created by [Rahul Chaube](https://github.com/Rahulchaube1). If you use WarpFabric in a paper, see [CITATION.cff](https://github.com/Rahulchaube1/warpfabric/blob/main/CITATION.cff).

Available under the [MIT License](https://github.com/Rahulchaube1/warpfabric/blob/main/LICENSE-MIT) or [Apache License 2.0](https://github.com/Rahulchaube1/warpfabric/blob/main/LICENSE-APACHE), at your option.
