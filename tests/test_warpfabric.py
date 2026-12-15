"""Comprehensive end-to-end test suite for all 7 WarpFabric subsystems."""

from __future__ import annotations

import os
import tempfile
import threading
import pytest

import warpfabric as wf


def test_version_exposed():
    assert isinstance(wf.__version__, str)
    assert wf.__version__.startswith("0.1")


# --- Module 1: Safetensors Zero-Copy Parallel Streamer ---
def test_safetensors_write_read_skip_and_fingerprint(tmp_path):
    path = str(tmp_path / "model.safetensors")
    w0 = bytes((i % 251 for i in range(4096)))
    w1 = bytes(((i * 5) % 251 for i in range(8192)))
    opt = b"\x2a" * 2048

    written = wf.write_safetensors(
        path,
        [
            ("model.layers.0.q_proj", "BF16", [32, 64], w0),
            ("model.layers.1.mlp_down", "F16", [64, 64], w1),
            ("optimizer.exp_avg", "F32", [512], opt),
        ],
        {"format": "pt", "author": "warpfabric"},
    )
    assert written > len(w0) + len(w1) + len(opt)

    reader = wf.SafetensorsReader(path)
    assert reader.metadata()["format"] == "pt"
    assert len(reader.tensors()) == 3
    assert reader.tensor_bytes("model.layers.0.q_proj") == w0
    assert len(reader.blake3_fingerprint()) == 64

    tensors, report = wf.stream_safetensors_state_dict(
        path, skip_prefixes=["optimizer."]
    )
    assert report["tensors_loaded"] == 2
    assert report["tensors_skipped"] == 1
    assert bytes(tensors["model.layers.0.q_proj"]) == w0
    assert bytes(tensors["model.layers.1.mlp_down"]) == w1

    zc_views = reader.zero_copy_views(skip_prefixes=["optimizer."])
    assert set(zc_views.keys()) == {"model.layers.0.q_proj", "model.layers.1.mlp_down"}
    mv0 = memoryview(zc_views["model.layers.0.q_proj"])
    assert bytes(mv0) == w0
    assert zc_views["model.layers.0.q_proj"].dtype == "BF16"
    assert zc_views["model.layers.0.q_proj"].shape == [32, 64]


# --- Module 2: Virtual Tensor Memory (SlabAllocator + TieredKvCache + DualPath) ---
def test_slab_allocator_zero_fragmentation():
    alloc = wf.SlabAllocator(64 * 1024, 4096)  # 16 pages
    h1, p1 = alloc.allocate(12_000)  # 3 pages
    h2, p2 = alloc.allocate(20_000)  # 5 pages
    h3, _ = alloc.allocate(32_768)  # 8 pages
    assert len(p1) == 3 and len(p2) == 5

    # OOM check when full
    with pytest.raises(RuntimeError):
        alloc.allocate(4096)

    # Free two non-contiguous allocations and reallocate across disjoint physical pages!
    assert alloc.free(h1) == 3
    assert alloc.free(h3) == 8
    h4, p4 = alloc.allocate(11 * 4096)
    assert len(p4) == 11
    st = alloc.stats()
    assert st["external_fragmentation_ratio"] == 0.0
    assert st["free_pages"] == 0
    alloc.free(h2)
    alloc.free(h4)
    assert alloc.stats()["used_pages"] == 0


def test_tiered_kv_cache_and_vllm_connector(tmp_path):
    disk_dir = str(tmp_path / "kv_nvme")
    conn = wf.WarpFabricKvConnector(
        ram_capacity_bytes=2048,
        disk_dir=disk_dir,
        disk_capacity_bytes=16384,
        block_tokens=4,
    )
    tokens = list(range(12))  # 3 blocks of 4 tokens
    payloads = [bytes([i + 1]) * 1024 for i in range(3)]
    assert conn.store_prefix_blocks(tokens, payloads) == 3

    st = conn.stats()
    assert st["spills_to_disk"] == 1
    assert st["disk_blocks"] == 1

    matched_toks, fetched = conn.fetch_prefix_blocks(tokens)
    assert matched_toks == 12
    assert len(fetched) == 3
    assert fetched[0][0] == 1 and fetched[2][0] == 3

    # Position-independent modular segment caching survives upstream prompt drift!
    seg_tokens = [900, 901, 902, 903]
    conn.store_modular_segment("rag_doc_42", seg_tokens, b"\xaa" * 512)
    got_seg = conn.fetch_modular_segment("rag_doc_42", seg_tokens)
    assert got_seg == b"\xaa" * 512


def test_dualpath_bandwidth_analysis():
    res = wf.analyze_dualpath(2, 4, 8, 50.0, 50.0, 500.0)
    assert res["is_bottleneck_free"] is True
    assert abs(res["theoretical_io_speedup"] - 3.0) < 1e-6


# --- Module 3: GIL-Free DataLoader, Sequence Packer & Tokenizer ---
def test_warp_dataloader_and_sequence_packing(tmp_path):
    shard = str(tmp_path / "train.bin")
    rec_bytes = 64
    with open(shard, "wb") as f:
        for i in range(120):
            f.write(bytes([i % 256]) * rec_bytes)

    loader = wf.WarpDataLoader(shard, record_bytes=rec_bytes, batch_size=16, shuffle=True, seed=7)
    assert len(loader) == 8
    seen = set()
    total = 0
    for cnt, mv in loader:
        assert len(mv) == cnt * rec_bytes
        for j in range(cnt):
            seen.add(mv[j * rec_bytes])
        total += cnt
    assert total == 120
    assert len(seen) == 120

    seqs = [[1] * 500, [2] * 450, [3] * 300, [4] * 524, [5] * 270]
    packed = wf.pack_sequences(seqs, max_seq_len=1024, pad_token_id=0)
    assert packed["output_packs"] == 2
    assert packed["utilization"] > 0.99


def test_parallel_tokenizer_lossless_roundtrip():
    tok = wf.WarpTokenizer()
    docs = [
        "def train_step(tensor, weight): return async_kernel(tensor)",
        "The model cache runs fast in Rust memory! ⚡🚀",
    ]
    encoded = tok.encode_batch(docs)
    for orig, ids in zip(docs, encoded):
        assert tok.decode(ids) == orig


# --- Module 4: Pre-Flight Zero-OOM Planner ---
def test_zero_oom_planner_inference_and_training():
    inf = wf.plan_inference("deepseek-v3-671b", num_nodes=2, gpus_per_node=8, vram_gb_per_gpu=80.0, weight_precision="fp8", kv_precision="fp8", batch_size=64, seq_len=32768)
    assert inf["will_oom"] is False
    assert inf["kv_bytes_per_token"] < 40_000  # MLA compression!

    oom = wf.plan_training("qwen3-32b", num_nodes=1, gpus_per_node=1, vram_gb_per_gpu=80.0, weight_precision="bf16", micro_batch_size=4, seq_len=8192, zero_stage=0, activation_checkpointing=False)
    assert oom["will_oom"] is True
    assert oom["sync_checkpoint_stall_secs"] > 180.0


# --- Module 5: Async RL Rollout Buffer & Atomic LoRA Swapper ---
def test_async_rl_buffer_tis_opsm_and_atomic_lora_swap():
    buf = wf.AsyncRolloutBuffer(capacity=8, max_staleness=2)
    buf.push(
        trajectory_id=1,
        prompt_group_id=10,
        tokens=[10, 20, 30],
        old_logprobs=[-1.0, -0.5, -0.2],
        token_policy_versions=[0, 0, 1],
        reward=1.0,
        advantage=-0.4,
    )
    buf.advance_policy_version(1)
    batch = buf.pop_batch(4)
    assert len(batch) == 1

    tis = wf.compute_tis_weights(
        old_logprobs=[-1.0, -0.5, -0.2],
        new_logprobs=[-0.9, -0.4, -0.1],
        token_policy_versions=[0, 0, 1],
        current_policy_version=1,
        advantage=-0.4,
        ratio_cap=5.0,
        enable_opsm=True,
    )
    assert tis[0] == 0.0 and tis[1] == 0.0 and tis[2] > 1.0

    store = wf.AtomicWeightStore()
    errors = []

    def reader_thread():
        for _ in range(500):
            res = store.get_tensor("expert.0.lora_A")
            if res is not None:
                ver, data = res
                if ver >= 1 and len(data) != 1024:
                    errors.append("torn read")

    t = threading.Thread(target=reader_thread)
    t.start()
    for v in range(1, 20):
        store.publish_delta(v, [("expert.0.lora_A", bytes([v]) * 1024)], is_lora_only=True, expert_id=0)
    t.join()
    assert not errors
    assert store.version() == 19


# --- Module 6: Hardware-Truth Cluster Diagnostics ---
def test_diagnostics_and_flight_recorder():
    host = wf.inspect_host_hardware()
    assert host["cpu_cores"] >= 1

    diag = wf.diagnose_gpu_telemetry(
        rank=5,
        gr_engine_active_pct=99.8,
        sm_active_pct=1.8,
        kernel_launches_per_sec=0.0,
        pcie_tx_gb_s=0.0,
        sm_clock_mhz=1980.0,
        boost_clock_mhz=1980.0,
        expected_rdma=True,
        active_transport="IB",
    )
    assert diag["verdict"] == "FrozenCollectiveBusyWait"

    strag = wf.detect_stragglers([(0, 100.0), (1, 101.0), (2, 99.8), (3, 100.2), (4, 182.0)], 1.8, 1.25)
    assert strag["straggler_ranks"] == [4]

    r0, r1, r2 = wf.FlightRecorder(0), wf.FlightRecorder(1), wf.FlightRecorder(2)
    r0.record(99, "AllReduce", 1048576, "BF16", False)
    r1.record(99, "AllReduce", 1048576, "BF16", False)
    r2.record(98, "AllReduce", 1048576, "BF16", True)
    cause = wf.analyze_flight_recorders([r0.dump(), r1.dump(), r2.dump()])
    assert cause["has_desync"] is True
    assert cause["lagging_ranks"] == [2]


# --- Module 7: Prefix-Aware DualPath Router ---
def test_prefix_dualpath_router():
    router = wf.PrefixDualPathRouter(block_tokens=16, short_queue_threshold=4, max_unfinished_tokens=100_000)
    router.update_worker("pe-0", "prefill", 10, 30_000, 15, 500)
    router.update_worker("de-0", "decode", 2, 5_000, 1, 500)
    prompt = list(range(128))
    router.record_cached_prefix("pe-0", prompt[:96])
    dec = router.route(prompt, required_kv_blocks=8)
    assert dec["prefill_worker_id"] == "pe-0"
    assert dec["decode_worker_id"] == "de-0"
    assert dec["kv_read_path"] == "DeIndirectRdmaRead"
    assert abs(dec["estimated_cache_hit_rate"] - 0.75) < 1e-6


def test_zero_copy_raw_byte_fast_paths():
    import array

    tokens = list(range(256))
    raw = array.array("I", tokens).tobytes()

    list_hashes = b"".join(wf.compute_prefix_chain(tokens, 64))
    fast_hashes = wf.compute_prefix_chain_bytes(raw, 64)
    assert fast_hashes == list_hashes

    packed = wf.pack_sequences_flat(raw, [100, 156], max_seq_len=256, pad_token_id=0)
    assert packed["output_packs"] == 1
    assert len(packed["packed_tensor_bytes"]) == 256 * 4

    router = wf.PrefixDualPathRouter(64, 4, 100_000)
    router.update_worker("pe-0", "prefill", 0, 0, 0, 1000)
    router.update_worker("de-0", "decode", 0, 0, 0, 1000)
    router.record_cached_prefix("pe-0", tokens)
    dec = router.route_bytes(raw, 4)
    assert dec["matched_prefix_blocks"] == 4

