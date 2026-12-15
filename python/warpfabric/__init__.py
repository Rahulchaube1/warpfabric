"""
WarpFabric — Unified Zero-Copy Rust Tensor Fabric for AI Systems.

Drop-in high-performance subsystems built in Rust (zero Python GIL, zero pickle):
  1. SafetensorsReader / write_safetensors — Parallel mmap checkpoint streamer
  2. SlabAllocator / TieredKvCache / analyze_dualpath — Zero-fragmentation VTM & RAM<->NVMe KV cache
  3. BinaryShardLoader / pack_sequences / WarpTokenizer — GIL-free DataLoader & sequence packer
  4. plan_inference / plan_training — Static pre-flight Zero-OOM 5D parallelism planner
  5. AsyncRolloutBuffer / AtomicWeightStore / compute_tis_weights — Async RL & LoRA/MoE sync
  6. inspect_host_hardware / diagnose_gpu_telemetry / detect_stragglers / FlightRecorder — Cluster doctor
  7. PrefixDualPathRouter — Sub-millisecond prefix-affinity + DualPath P/D router
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from warpfabric._native import (
    __version__,
    AsyncRolloutBuffer,
    AtomicWeightStore,
    BinaryShardLoader,
    BinaryShardStream,
    FlightRecorder,
    MmapTensorView,
    PrefixDualPathRouter,
    SafetensorsReader,
    SlabAllocator,
    TieredKvCache,
    WarpTokenizer,
    py_analyze_dualpath as analyze_dualpath,
    py_analyze_flight_recorders as _analyze_flight_recorders,
    py_compute_prefix_chain as compute_prefix_chain,
    py_compute_prefix_chain_bytes as compute_prefix_chain_bytes,
    py_compute_tis_weights as compute_tis_weights,
    py_detect_stragglers as detect_stragglers,
    py_diagnose_gpu_telemetry as diagnose_gpu_telemetry,
    py_hash_modular_segment as hash_modular_segment,
    py_hash_prefix_block as hash_prefix_block,
    py_inspect_host_hardware as inspect_host_hardware,
    py_pack_sequences as pack_sequences,
    py_pack_sequences_flat as pack_sequences_flat,
    py_plan_inference as plan_inference,
    py_plan_training as plan_training,
    py_write_safetensors as write_safetensors,
)
from warpfabric.pytorch_compat import WarpDataLoader, stream_safetensors_state_dict
from warpfabric.vllm_connector import WarpFabricKvConnector


def analyze_flight_recorders(dumps: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Analyze per-rank Collective Flight Recorder dumps to pinpoint exact deadlock culprits."""
    return _analyze_flight_recorders([json.dumps(d) for d in dumps])


__all__ = [
    "__version__",
    # Module 1: Safetensors
    "MmapTensorView",
    "SafetensorsReader",
    "write_safetensors",
    "stream_safetensors_state_dict",
    # Module 2: Virtual Tensor Memory & KV-Cache
    "SlabAllocator",
    "TieredKvCache",
    "hash_prefix_block",
    "hash_modular_segment",
    "compute_prefix_chain",
    "compute_prefix_chain_bytes",
    "analyze_dualpath",
    "WarpFabricKvConnector",
    # Module 3: DataLoader, Sequence Packer & Tokenizer
    "BinaryShardLoader",
    "BinaryShardStream",
    "WarpDataLoader",
    "pack_sequences",
    "pack_sequences_flat",
    "WarpTokenizer",
    # Module 4: Pre-Flight Zero-OOM Planner
    "plan_inference",
    "plan_training",
    # Module 5: Async RL Rollout Buffer & Atomic Weight Sync
    "AsyncRolloutBuffer",
    "AtomicWeightStore",
    "compute_tis_weights",
    # Module 6: Hardware-Truth Cluster Diagnostics
    "inspect_host_hardware",
    "diagnose_gpu_telemetry",
    "detect_stragglers",
    "FlightRecorder",
    "analyze_flight_recorders",
    # Module 7: Prefix-Aware DualPath Router
    "PrefixDualPathRouter",
]
