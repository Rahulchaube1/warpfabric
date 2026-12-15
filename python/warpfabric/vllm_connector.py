"""
Drop-in Multi-Tier KV-Cache Connector interface for vLLM / SGLang / Agentic Serving Engines.

Provides both:
  1. Prefix-chained KV block lookup & multi-tier RAM <-> NVMe spillover (`store_prefix` / `load_prefix`)
  2. Position-independent modular segment caching (`store_modular_segment` / `load_modular_segment`)
     so changing a dynamic timestamp or reordering RAG tool definitions never destroys cache hit rate.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from warpfabric._native import (
    TieredKvCache,
    py_compute_prefix_chain as compute_prefix_chain,
    py_hash_modular_segment as hash_modular_segment,
)


class WarpFabricKvConnector:
    """High-level multi-tier KV-cache connector backed by WarpFabric's Rust VTM fabric."""

    def __init__(
        self,
        ram_capacity_bytes: int,
        disk_dir: Optional[str] = None,
        disk_capacity_bytes: int = 0,
        block_tokens: int = 64,
    ) -> None:
        self.block_tokens = block_tokens
        self._cache = TieredKvCache(ram_capacity_bytes, disk_dir, disk_capacity_bytes)

    def store_prefix_blocks(self, tokens: List[int], kv_blocks: List[bytes]) -> int:
        """Store KV block payloads keyed by their chained BLAKE3 prefix hashes."""
        hashes = compute_prefix_chain(tokens, self.block_tokens)
        stored = 0
        for h, payload in zip(hashes, kv_blocks):
            self._cache.put(h, payload)
            stored += 1
        return stored

    def fetch_prefix_blocks(self, tokens: List[int]) -> Tuple[int, List[bytes]]:
        """
        Fetch the longest contiguous cached KV prefix across Tier 0 (RAM) & Tier 1 (NVMe/disk).
        Returns `(matched_tokens, list_of_kv_block_bytes)`.
        """
        hashes = compute_prefix_chain(tokens, self.block_tokens)
        out: List[bytes] = []
        for h in hashes:
            val = self._cache.get(h)
            if val is None:
                break
            out.append(val)
        matched_tokens = min(len(tokens), len(out) * self.block_tokens)
        return matched_tokens, out

    def store_modular_segment(self, namespace: str, segment_tokens: List[int], kv_payload: bytes) -> bytes:
        """Store a position-independent modular segment (system prompt, tool schema, RAG chunk)."""
        key = hash_modular_segment(namespace, segment_tokens)
        self._cache.put(key, kv_payload)
        return key

    def fetch_modular_segment(self, namespace: str, segment_tokens: List[int]) -> Optional[bytes]:
        """Retrieve a modular segment KV cache regardless of upstream prompt changes."""
        key = hash_modular_segment(namespace, segment_tokens)
        return self._cache.get(key)

    def stats(self) -> Dict[str, Any]:
        return self._cache.stats()
