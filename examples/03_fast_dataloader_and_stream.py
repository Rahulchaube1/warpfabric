"""Example 3: Parallel Safetensors Streaming, GIL-Free DataLoader & FFD Sequence Packing."""

import os
import tempfile
import warpfabric as wf

with tempfile.TemporaryDirectory() as td:
    # 1. Parallel Safetensors stream skipping optimizer weights
    ckpt = os.path.join(td, "model.safetensors")
    wf.write_safetensors(
        ckpt,
        [
            ("layers.0.q_proj", "BF16", [256, 256], b"\x11" * (256 * 256 * 2)),
            ("layers.1.v_proj", "BF16", [256, 256], b"\x22" * (256 * 256 * 2)),
            ("optimizer.adam_m", "F32", [1024], b"\x00" * 4096),
        ],
    )
    tensors, report = wf.stream_safetensors_state_dict(ckpt, skip_prefixes=["optimizer."])
    print("Safetensors load report:", report, "| loaded keys:", list(tensors.keys()))

    # 2. GIL-free parallel binary shard DataLoader
    shard = os.path.join(td, "tokens.bin")
    with open(shard, "wb") as f:
        for i in range(256):
            f.write(bytes([i % 256]) * 128)
    loader = wf.WarpDataLoader(shard, record_bytes=128, batch_size=32, prefetch_batches=4)
    print(f"Streamed {sum(cnt for cnt, _ in loader)} records across {len(loader)} batches with zero pickle.")

    # 3. First-Fit Decreasing sequence packing (eliminates padding waste)
    seqs = [[i] * (200 + (i * 97) % 800) for i in range(40)]
    packed = wf.pack_sequences(seqs, max_seq_len=2048, pad_token_id=0)
    print(
        f"Packed {packed['input_sequences']} variable sequences -> {packed['output_packs']} packs "
        f"({packed['utilization']*100:.1f}% utilization, {packed['naive_padding_reduction_factor']:.2f}x less padding)"
    )
