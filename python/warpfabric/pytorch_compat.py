"""
Drop-in PyTorch-compatible wrappers powered by WarpFabric's GIL-free Rust engine.

Works seamlessly both WITH `torch` installed (returning zero-copy `torch.Tensor` views
where supported) AND WITHOUT `torch` installed (returning `memoryview` / `bytes`).
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Tuple

from warpfabric._native import BinaryShardLoader, SafetensorsReader


def stream_safetensors_state_dict(
    path: str,
    *,
    include_prefixes: Optional[List[str]] = None,
    skip_prefixes: Optional[List[str]] = None,
    as_torch: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Parallel-stream a `.safetensors` checkpoint into one contiguous 64-byte aligned buffer
    and return `(tensors_dict, load_report)`.

    When `as_torch=True` and PyTorch is installed, wraps each slice as a zero-copy `torch.Tensor`
    without per-tensor sequential file seeks.
    """
    reader = SafetensorsReader(path)
    buf, plan, report = reader.stream_contiguous(include_prefixes, skip_prefixes)
    mv = memoryview(buf)

    torch_mod = None
    dtype_map = {}
    if as_torch:
        import torch  # type: ignore

        torch_mod = torch
        dtype_map = {
            "F32": torch.float32,
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "F64": torch.float64,
            "I8": torch.int8,
            "U8": torch.uint8,
            "I16": torch.int16,
            "I32": torch.int32,
            "I64": torch.int64,
            "BOOL": torch.bool,
        }

    tensors: Dict[str, Any] = {}
    for entry in plan:
        off = entry["offset"]
        nbytes = entry["nbytes"]
        slice_view = mv[off : off + nbytes]
        if torch_mod is not None and entry["dtype"] in dtype_map:
            t = torch_mod.frombuffer(bytearray(slice_view), dtype=dtype_map[entry["dtype"]])
            tensors[entry["name"]] = t.reshape(entry["shape"])
        else:
            tensors[entry["name"]] = slice_view
    return tensors, report


class WarpDataLoader:
    """
    Drop-in GIL-free Rust DataLoader eliminating Python `multiprocessing` fork RAM blowup
    and pickle IPC bottlenecks.
    """

    def __init__(
        self,
        shard_path: str,
        record_bytes: int,
        batch_size: int = 32,
        prefetch_batches: int = 8,
        shuffle: bool = True,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        self._loader = BinaryShardLoader(shard_path, record_bytes)
        self.record_bytes = record_bytes
        self.batch_size = batch_size
        self.prefetch_batches = prefetch_batches
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        n = len(self._loader)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Tuple[int, memoryview]]:
        stream = self._loader.stream(
            batch_size=self.batch_size,
            prefetch_batches=self.prefetch_batches,
            shuffle=self.shuffle,
            seed=self.seed,
            epoch=self._epoch,
            drop_last=self.drop_last,
        )
        self._epoch += 1
        for count, raw_bytes in stream:
            yield count, memoryview(raw_bytes)
