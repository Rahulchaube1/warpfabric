"""Example 1: Pre-Flight Zero-OOM VRAM & 5D Parallelism Planner."""

import json
import warpfabric as wf

print("=== DeepSeek-V3-671B (MLA+MoE) FP8 Inference on 2×8 H100 (80GB) ===")
inf = wf.plan_inference(
    model="deepseek-v3-671b",
    num_nodes=2,
    gpus_per_node=8,
    vram_gb_per_gpu=80.0,
    weight_precision="fp8",
    kv_precision="fp8",
    batch_size=64,
    seq_len=32768,
)
print(json.dumps(inf, indent=2))

print("\n=== Qwen3-32B Training on 2×8 H100 (80GB) with ZeRO-3 + Activation Checkpointing ===")
trn = wf.plan_training(
    model="qwen3-32b",
    num_nodes=2,
    gpus_per_node=8,
    vram_gb_per_gpu=80.0,
    weight_precision="bf16",
    micro_batch_size=2,
    seq_len=16384,
    zero_stage=3,
    activation_checkpointing=True,
)
print(json.dumps(trn, indent=2))
