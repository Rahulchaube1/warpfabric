#!/usr/bin/env python3
"""Collect real multi-trial statistical benchmarks and analytical model outputs
from WarpFabric v0.1.0 for the arXiv technical paper.
Every empirical value is measured live on this host with zero synthetic data.
"""
from __future__ import annotations

import array
import hashlib
import json
import math
import os
import platform
import random
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import warpfabric as wf


def stats_summary(samples_ms: list[float]) -> dict:
    s = sorted(samples_ms)
    n = len(s)
    p95_idx = min(n - 1, int(math.ceil(0.95 * n)) - 1)
    return {
        "n": n,
        "median_ms": statistics.median(s),
        "mean_ms": statistics.mean(s),
        "std_ms": statistics.stdev(s) if n > 1 else 0.0,
        "min_ms": s[0],
        "p95_ms": s[p95_idx],
        "max_ms": s[-1],
    }


def bench_safetensors_sweep(trials: int = 7) -> list[dict]:
    sizes_mib = [4, 16, 32, 64, 128]
    rows = []
    for total_mib in sizes_mib:
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, f"shard_{total_mib}m.safetensors")
            n_active = 12
            n_opt = 4
            per_tensor_bytes = (total_mib * 1024 * 1024) // (n_active + n_opt)
            # Ensure multiple of 4 bytes
            per_tensor_bytes = (per_tensor_bytes // 4) * 4
            tensors = []
            for i in range(n_active):
                tensors.append((f"model.layers.{i}.weight", "BF16", [per_tensor_bytes // 2], bytes([i % 251]) * per_tensor_bytes))
            for i in range(n_opt):
                tensors.append((f"optimizer.m.{i}", "F32", [per_tensor_bytes // 4], bytes([99]) * per_tensor_bytes))
            wf.write_safetensors(path, tensors, {"format": "pt"})

            py_times, wf_mmap_times, wf_stream_times = [], [], []
            for _ in range(trials):
                # Pure Python sequential read
                t0 = time.perf_counter()
                with open(path, "rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    header = json.loads(f.read(hlen))
                    data_start = 8 + hlen
                    py_loaded = {}
                    for k, v in header.items():
                        if k == "__metadata__" or k.startswith("optimizer."):
                            continue
                        s_off, e_off = v["data_offsets"]
                        f.seek(data_start + s_off)
                        py_loaded[k] = f.read(e_off - s_off)
                py_times.append((time.perf_counter() - t0) * 1000.0)

                # WarpFabric zero-copy mmap Buffer Protocol views
                t0 = time.perf_counter()
                reader = wf.SafetensorsReader(path)
                views = reader.zero_copy_views(skip_prefixes=["optimizer."])
                mvs = {k: memoryview(v) for k, v in views.items()}
                chk = sum(mv[0] + mv[-1] for mv in mvs.values())
                wf_mmap_times.append((time.perf_counter() - t0) * 1000.0)
                assert len(mvs) == n_active and chk >= 0
                del mvs, views, reader

                # WarpFabric parallel contiguous stream copy
                t0 = time.perf_counter()
                reader2 = wf.SafetensorsReader(path)
                buf, layout, report = reader2.stream_contiguous(skip_prefixes=["optimizer."])
                wf_stream_times.append((time.perf_counter() - t0) * 1000.0)
                assert len(buf) > 0 and len(layout) == n_active
                del buf, layout, report, reader2

            py_s = stats_summary(py_times)
            mm_s = stats_summary(wf_mmap_times)
            st_s = stats_summary(wf_stream_times)
            rows.append({
                "total_mib": total_mib,
                "active_mib": total_mib * 0.75,
                "python": py_s,
                "wf_mmap": mm_s,
                "wf_stream": st_s,
                "speedup_mmap": py_s["median_ms"] / max(mm_s["median_ms"], 1e-9),
                "speedup_stream": py_s["median_ms"] / max(st_s["median_ms"], 1e-9),
            })
    return rows


def bench_head_to_head(trials: int = 7) -> dict:
    results = {}

    # 1. KV Prefix Hashing (64K tokens -> 1,024 blocks)
    tokens = list(range(65_536))
    token_bytes = array.array("I", tokens).tobytes()
    block_tokens = 64
    stride = block_tokens * 4
    py_t, wf_t = [], []
    for _ in range(trials):
        t0 = time.perf_counter()
        prev = b""
        py_h = []
        for i in range(0, len(token_bytes), stride):
            h = hashlib.sha256(prev + token_bytes[i : i + stride]).digest()
            py_h.append(h)
            prev = h
        py_t.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        wf_d = wf.compute_prefix_chain_bytes(token_bytes, block_tokens)
        wf_t.append((time.perf_counter() - t0) * 1000.0)
        assert len(wf_d) == len(py_h) * 32
    results["kv_prefix_hash"] = {
        "python": stats_summary(py_t),
        "warpfabric": stats_summary(wf_t),
        "speedup": statistics.median(py_t) / statistics.median(wf_t),
    }

    # 2. FFD Sequence Packing (5,000 seqs -> max_len 4096)
    rng = random.Random(42)
    seqs = [[i % 997] * rng.randint(64, 1536) for i in range(5_000)]
    lengths = [len(s) for s in seqs]
    flat_bytes = array.array("I", (tok for s in seqs for tok in s)).tobytes()
    max_len = 4096
    py_t, wf_t = [], []
    packed_meta = {}
    for _ in range(trials):
        t0 = time.perf_counter()
        indexed = sorted(((i, min(len(s), max_len)) for i, s in enumerate(seqs)), key=lambda x: -x[1])
        bins, rem = [], []
        for orig_idx, eff in indexed:
            sl = seqs[orig_idx][:eff]
            placed = False
            for b in range(len(bins)):
                if rem[b] >= eff:
                    bins[b].extend(sl)
                    rem[b] -= eff
                    placed = True
                    break
            if not placed:
                bins.append(list(sl))
                rem.append(max_len - eff)
        for b in bins:
            if len(b) < max_len:
                b.extend([0] * (max_len - len(b)))
        py_t.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        packed = wf.pack_sequences_flat(flat_bytes, lengths, max_len, 0)
        wf_t.append((time.perf_counter() - t0) * 1000.0)
        packed_meta = {
            "output_packs": packed["output_packs"],
            "utilization": packed["utilization"],
            "padding_reduction": packed["naive_padding_reduction_factor"],
        }
    results["ffd_packing"] = {
        "python": stats_summary(py_t),
        "warpfabric": stats_summary(wf_t),
        "speedup": statistics.median(py_t) / statistics.median(wf_t),
        "meta": packed_meta,
    }

    # 3. Parallel Lossless Tokenizer (2,500 docs)
    common = [
        " the", " and", " to", " of", " in", " is", " for", " that", " with", " on",
        "fn ", "def ", "class ", "return ", "import ", "async ", "await ", "pub ", "let ",
        "struct ", "impl ", "self", "true", "false", "None", "null", "->", "::", "==", "!=",
        "  ", "    ", "\n\n", "ing", "tion", "ment", "able", "http://", "https://", "tensor",
        "model", "cache", "token", "batch", "layer", "weight", "kernel", "memory", "async",
    ]
    vocab = {bytes([b]): b for b in range(256)}
    max_tok_len = 1
    for tok_s in common:
        tb = tok_s.encode()
        if tb not in vocab:
            vocab[tb] = len(vocab)
            max_tok_len = max(max_tok_len, len(tb))
    docs = [
        f"def forward_layer_{i}(tensor, weight, cache): return async_kernel(tensor, weight, cache) # model memory\n"
        for i in range(2_500)
    ]
    tok = wf.WarpTokenizer()
    py_t, wf_t = [], []
    for _ in range(trials):
        t0 = time.perf_counter()
        py_out = []
        for doc in docs:
            b = doc.encode()
            n, i, ids = len(b), 0, []
            while i < n:
                matched = False
                for end in range(min(i + max_tok_len, n), i + 1, -1):
                    tid = vocab.get(b[i:end])
                    if tid is not None:
                        ids.append(tid)
                        i = end
                        matched = True
                        break
                if not matched:
                    ids.append(b[i])
                    i += 1
            py_out.append(ids)
        py_t.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        wf_out = tok.encode_batch(docs)
        wf_t.append((time.perf_counter() - t0) * 1000.0)
        assert len(wf_out) == len(py_out)
    results["tokenizer"] = {
        "python": stats_summary(py_t),
        "warpfabric": stats_summary(wf_t),
        "speedup": statistics.median(py_t) / statistics.median(wf_t),
    }

    # 4. Shuffled Binary Shard DataLoader (32 MiB)
    with tempfile.TemporaryDirectory() as td:
        shard = os.path.join(td, "shard_32m.bin")
        rec_bytes, num_records, batch_size = 2048, 16_384, 64
        with open(shard, "wb") as f:
            chunk = b"\x5a" * (rec_bytes * 256)
            for _ in range(num_records // 256):
                f.write(chunk)
        py_t, wf_t = [], []
        for _ in range(trials):
            t0 = time.perf_counter()
            indices = list(range(num_records))
            random.Random(42).shuffle(indices)
            with open(shard, "rb") as f:
                for start in range(0, num_records, batch_size):
                    b_idx = indices[start : start + batch_size]
                    buf = bytearray(len(b_idx) * rec_bytes)
                    for pos, idx in enumerate(b_idx):
                        f.seek(idx * rec_bytes)
                        buf[pos * rec_bytes : (pos + 1) * rec_bytes] = f.read(rec_bytes)
            py_t.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            loader = wf.WarpDataLoader(shard, record_bytes=rec_bytes, batch_size=batch_size, prefetch_batches=8, shuffle=True, seed=42)
            for cnt, mv in loader:
                assert len(mv) == cnt * rec_bytes
            wf_t.append((time.perf_counter() - t0) * 1000.0)
        results["dataloader"] = {
            "python": stats_summary(py_t),
            "warpfabric": stats_summary(wf_t),
            "speedup": statistics.median(py_t) / statistics.median(wf_t),
        }

    # 5. Router Benchmark (5,000 requests, 16 workers)
    prompts = [array.array("I", [(i % 25) * 10_000 + j for j in range(1024)]).tobytes() for i in range(5_000)]
    router = wf.PrefixDualPathRouter(block_tokens=64, short_queue_threshold=4, max_unfinished_tokens=32_768)
    py_workers = []
    for i in range(8):
        router.update_worker(f"pe-{i}", "prefill", 1, i * 1000, i % 6, 4096)
        router.update_worker(f"de-{i}", "decode", 2, i * 500, 0, 8192)
        py_workers.append({"id": f"pe-{i}", "role": "prefill", "ut": i * 1000, "dq": i % 6, "free": 4096})
        py_workers.append({"id": f"de-{i}", "role": "decode", "ut": i * 500, "dq": 0, "free": 8192})
    py_blocks: dict[bytes, set[str]] = {}
    for p_idx in range(25):
        wid = f"pe-{p_idx % 8}"
        toks = [p_idx * 10_000 + j for j in range(1024)]
        router.record_cached_prefix(wid, toks)
        prev = b""
        tb = prompts[p_idx]
        for off in range(0, len(tb), 256):
            h = hashlib.sha256(prev + tb[off : off + 256]).digest()
            py_blocks.setdefault(h, set()).add(wid)
            prev = h

    py_t, wf_t = [], []
    for _ in range(trials):
        t0 = time.perf_counter()
        for tb in prompts:
            hits: dict[str, int] = {}
            prev = b""
            for off in range(0, len(tb), 256):
                h = hashlib.sha256(prev + tb[off : off + 256]).digest()
                for wid in py_blocks.get(h, ()):
                    hits[wid] = hits.get(wid, 0) + 1
                prev = h
            best_pe = min(
                (w for w in py_workers if w["role"] == "prefill"),
                key=lambda w: (w["ut"] > 32_768, w["dq"] > 4, max(0, w["ut"] - hits.get(w["id"], 0) * 64)),
            )
            best_de = min((w for w in py_workers if w["role"] == "decode"), key=lambda w: w["ut"])
            assert best_pe and best_de
        py_t.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for tb in prompts:
            dec = router.route_bytes(tb, 16)
            assert dec["prefill_worker_id"]
        wf_t.append((time.perf_counter() - t0) * 1000.0)
    results["router"] = {
        "python": stats_summary(py_t),
        "warpfabric": stats_summary(wf_t),
        "speedup": statistics.median(py_t) / statistics.median(wf_t),
    }

    return results


def bench_ffd_distributions() -> list[dict]:
    rng = random.Random(123)
    dists = {
        "Uniform (64–1536)": [rng.randint(64, 1536) for _ in range(4000)],
        "Bimodal (SFT/Chat)": [rng.randint(64, 256) if rng.random() < 0.7 else rng.randint(1200, 2800) for _ in range(4000)],
        "Heavy-Tail (Agent CoT)": [min(3800, max(48, int(rng.paretovariate(1.8) * 180))) for _ in range(4000)],
        "Short Queries (32–512)": [rng.randint(32, 512) for _ in range(4000)],
    }
    rows = []
    for name, lengths in dists.items():
        flat = array.array("I", [1] * sum(lengths)).tobytes()
        t0 = time.perf_counter()
        res = wf.pack_sequences_flat(flat, lengths, 4096, 0)
        ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "distribution": name,
            "mean_len": statistics.mean(lengths),
            "output_packs": res["output_packs"],
            "utilization_pct": res["utilization"] * 100.0,
            "padding_reduction": res["naive_padding_reduction_factor"],
            "elapsed_ms": ms,
        })
    return rows


def bench_router_scaling() -> list[dict]:
    worker_counts = [8, 16, 32, 64, 128, 192, 256]
    prompts = [array.array("I", [(i % 20) * 10_000 + j for j in range(1024)]).tobytes() for i in range(2_000)]
    rows = []
    for n_w in worker_counts:
        router = wf.PrefixDualPathRouter(block_tokens=64, short_queue_threshold=4, max_unfinished_tokens=32_768)
        half = n_w // 2
        for i in range(half):
            router.update_worker(f"pe-{i}", "prefill", 1, (i % 8) * 1000, i % 6, 4096)
            router.update_worker(f"de-{i}", "decode", 2, (i % 8) * 500, 0, 8192)
        for p_idx in range(20):
            router.record_cached_prefix(f"pe-{p_idx % half}", [p_idx * 10_000 + j for j in range(1024)])
        times_us = []
        for _ in range(5):
            t0 = time.perf_counter()
            for tb in prompts:
                router.route_bytes(tb, 16)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_us.append((dt_ms * 1000.0) / len(prompts))
        rows.append({
            "workers": n_w,
            "median_us_per_req": statistics.median(times_us),
            "req_per_sec": 1e6 / statistics.median(times_us),
            "bitset_mode": "u128 stack" if n_w <= 128 else "u128 + overflow",
        })
    return rows


def bench_kv_prefix_vs_modular() -> dict:
    # 16 blocks of 64 tokens = 1,024 tokens; mutate 1 token at block k in [0..15]
    block_tokens = 64
    n_blocks = 16
    base_blocks = [[b * 1000 + j for j in range(block_tokens)] for b in range(n_blocks)]
    base_flat = [t for blk in base_blocks for t in blk]
    base_chain = wf.compute_prefix_chain(base_flat, block_tokens)
    base_mod = [wf.hash_modular_segment(f"seg_{b}", base_blocks[b]) for b in range(n_blocks)]

    curve = []
    for mutated_block in range(n_blocks):
        mod_blocks = [list(blk) for blk in base_blocks]
        mod_blocks[mutated_block][0] += 999_999
        mod_flat = [t for blk in mod_blocks for t in blk]
        cur_chain = wf.compute_prefix_chain(mod_flat, block_tokens)
        cur_mod = [wf.hash_modular_segment(f"seg_{b}", mod_blocks[b]) for b in range(n_blocks)]
        prefix_hits = 0
        for a, b in zip(base_chain, cur_chain):
            if a == b:
                prefix_hits += 1
            else:
                break
        modular_hits = sum(1 for a, b in zip(base_mod, cur_mod) if a == b)
        curve.append({
            "mutated_block": mutated_block,
            "prefix_hit_pct": (prefix_hits / n_blocks) * 100.0,
            "modular_hit_pct": (modular_hits / n_blocks) * 100.0,
        })

    # Real TieredKvCache RAM hit vs Disk spill hit latency
    with tempfile.TemporaryDirectory() as td:
        cache = wf.TieredKvCache(ram_capacity_bytes=64 * 1024, disk_dir=td, disk_capacity_bytes=8 * 1024 * 1024)
        payload = bytes(4096)  # 4 KiB blocks -> 16 fit in RAM, rest spill to disk
        keys = [wf.hash_modular_segment("k", [i]) for i in range(64)]
        for k in keys:
            cache.put(k, payload)
        # Keys 48..63 are hot in RAM; keys 0..15 spilled to disk
        t0 = time.perf_counter()
        for _ in range(500):
            for k in keys[48:64]:
                assert cache.get(k) is not None
        ram_us = ((time.perf_counter() - t0) * 1e6) / (500 * 16)

        t0 = time.perf_counter()
        for k in keys[0:16]:
            assert cache.get(k) is not None
        disk_promote_us = ((time.perf_counter() - t0) * 1e6) / 16
        stats = cache.stats()

    return {
        "survival_curve": curve,
        "ram_hit_us": ram_us,
        "disk_promote_us": disk_promote_us,
        "cache_stats": stats,
    }


def collect_planner_models() -> dict:
    inf_presets = [
        ("llama-3.1-8b", 1, 1, 24.0, "bf16", "fp16", 4, 8192),
        ("qwen3-32b", 1, 1, 80.0, "bf16", "fp16", 4, 8192),
        ("llama-3.3-70b", 1, 4, 80.0, "bf16", "fp16", 8, 16384),
        ("mixtral-8x22b", 1, 4, 80.0, "fp8", "fp8", 8, 16384),
        ("qwen3-235b-a22b", 1, 8, 80.0, "fp8", "fp8", 16, 32768),
        ("llama-3.1-405b", 2, 8, 80.0, "fp8", "fp8", 16, 32768),
        ("deepseek-v3-671b", 2, 8, 80.0, "fp8", "fp8", 32, 32768),
    ]
    inference = [
        wf.plan_inference(model, nodes, gpn, vram, prec, kv, batch, seq)
        for model, nodes, gpn, vram, prec, kv, batch, seq in inf_presets
    ]
    training = [
        wf.plan_training("llama-3.1-8b", 1, 8, 80.0, "bf16", 2, 8192, z, True, None, 2.0)
        for z in (0, 1, 2, 3)
    ] + [
        wf.plan_training("llama-3.3-70b", 4, 8, 80.0, "bf16", 2, 8192, 3, True, None, 2.0),
        wf.plan_training("llama-3.3-70b", 1, 8, 80.0, "bf16", 2, 8192, 3, True, 64, 2.0),
    ]
    return {"inference": inference, "training": training}


def collect_dualpath_grid() -> list[dict]:
    rows = []
    for p, d in [(1, 1), (1, 2), (1, 3), (1, 4), (2, 6), (2, 8), (4, 8)]:
        res = wf.analyze_dualpath(
            prefill_nodes=p,
            decode_nodes=d,
            gpus_per_node=8,
            cnic_bw_gb_s=50.0,
            snic_bw_gb_s=25.0,
            host_dram_bw_gb_s=400.0,
        )
        rows.append({"p": p, "d": d, **res})
    return rows


def run_rust_cli_bench() -> str:
    cli = Path("target/release/warpfabric")
    if not cli.exists():
        subprocess.run(["cargo", "build", "--release", "-p", "warpfabric-cli"], check=True)
    out = subprocess.check_output([str(cli), "bench"], text=True)
    return out


def main() -> None:
    out_dir = Path("paper/data")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "host": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "warpfabric_version": wf.__version__,
        },
        "safetensors_sweep": bench_safetensors_sweep(trials=7),
        "head_to_head": bench_head_to_head(trials=7),
        "ffd_distributions": bench_ffd_distributions(),
        "router_scaling": bench_router_scaling(),
        "kv_prefix_vs_modular": bench_kv_prefix_vs_modular(),
        "planner_models": collect_planner_models(),
        "dualpath_grid": collect_dualpath_grid(),
        "rust_cli_bench_raw": run_rust_cli_bench(),
    }
    out_path = out_dir / "paper_benchmarks.json"
    out_path.write_text(json.dumps(data, indent=2))
    print(f"Saved full empirical dataset to {out_path}")
    print("Safetensors 64MiB mmap speedup:", f"{data['safetensors_sweep'][3]['speedup_mmap']:.2f}x")
    for k, v in data["head_to_head"].items():
        print(f"  {k:16s}: py={v['python']['median_ms']:.2f}ms  wf={v['warpfabric']['median_ms']:.2f}ms  speedup={v['speedup']:.2f}x")


if __name__ == "__main__":
    main()
