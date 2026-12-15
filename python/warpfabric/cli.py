"""Lightweight Python CLI entrypoint exposing WarpFabric planner & cluster doctor."""

from __future__ import annotations

import argparse
import json

from warpfabric import __version__, inspect_host_hardware, plan_inference, plan_training


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="warpfabric-py",
        description=f"WarpFabric v{__version__} Python CLI (Rust-powered)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Pre-flight Zero-OOM VRAM & 5D parallelism planner")
    p_plan.add_argument("--model", default="llama-3.3-70b")
    p_plan.add_argument("--mode", choices=["inference", "training"], default="inference")
    p_plan.add_argument("--nodes", type=int, default=1)
    p_plan.add_argument("--gpus", type=int, default=8)
    p_plan.add_argument("--vram", type=float, default=80.0)
    p_plan.add_argument("--precision", default="bf16")
    p_plan.add_argument("--kv-precision", default="fp8")
    p_plan.add_argument("--batch", type=int, default=32)
    p_plan.add_argument("--seq-len", type=int, default=16384)

    sub.add_parser("doctor", help="Inspect host PCIe/InfiniBand/RAM/CPU health")

    args = parser.parse_args()
    if args.cmd == "doctor":
        print(json.dumps(inspect_host_hardware(), indent=2))
    elif args.cmd == "plan":
        if args.mode == "training":
            res = plan_training(
                model=args.model,
                num_nodes=args.nodes,
                gpus_per_node=args.gpus,
                vram_gb_per_gpu=args.vram,
                weight_precision=args.precision,
                micro_batch_size=args.batch,
                seq_len=args.seq_len,
            )
        else:
            res = plan_inference(
                model=args.model,
                num_nodes=args.nodes,
                gpus_per_node=args.gpus,
                vram_gb_per_gpu=args.vram,
                weight_precision=args.precision,
                kv_precision=args.kv_precision,
                batch_size=args.batch,
                seq_len=args.seq_len,
            )
        print(json.dumps(res, indent=2))
