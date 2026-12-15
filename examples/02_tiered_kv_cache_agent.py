"""Example 2: Multi-Tier RAM <-> NVMe Agentic KV-Cache + Modular Segment Reuse."""

import tempfile
import warpfabric as wf

with tempfile.TemporaryDirectory() as nvme_dir:
    kv = wf.WarpFabricKvConnector(
        ram_capacity_bytes=8192,
        disk_dir=nvme_dir,
        disk_capacity_bytes=1024 * 1024,
        block_tokens=16,
    )

    # Simulate a 128-token agent session (8 blocks of 16 tokens)
    session_tokens = list(range(128))
    kv_blocks = [bytes([i + 1]) * 2048 for i in range(8)]
    kv.store_prefix_blocks(session_tokens, kv_blocks)
    print("After initial store (cold blocks auto-spilled to NVMe):", kv.stats())

    # Turn 2 appends 16 new tool-output tokens -> 128/144 tokens hit KV cache across RAM + NVMe!
    turn2_tokens = session_tokens + list(range(1000, 1016))
    matched, blocks = kv.fetch_prefix_blocks(turn2_tokens)
    print(f"Turn 2 KV hit: {matched}/{len(turn2_tokens)} tokens ({len(blocks)} blocks recovered)")

    # Modular segment cache: survives system-prompt timestamp changes!
    tool_schema_tokens = [5000 + i for i in range(64)]
    kv.store_modular_segment("mcp_tools_v1", tool_schema_tokens, b"\x7f" * 1024)
    hit = kv.fetch_modular_segment("mcp_tools_v1", tool_schema_tokens)
    print(f"Modular tool schema hit bytes: {len(hit)} | Final stats: {kv.stats()}")
