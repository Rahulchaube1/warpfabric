"""Example 4: Async RL Post-Training Buffer (TIS+OPSM) & Zero-Abort Atomic LoRA/MoE Sync."""

import warpfabric as wf

# Decoupled bounded rollout ring buffer (max 2 steps policy lag)
buf = wf.AsyncRolloutBuffer(capacity=128, max_staleness=2)
weights = wf.AtomicWeightStore()

# Trainer publishes MoE expert LoRA delta v1 atomically (BLAKE3 verified)
ver, digest = weights.publish_delta(
    policy_version=1,
    tensors=[
        ("layers.0.experts.12.lora_A", b"\x01" * 4096),
        ("layers.0.experts.12.lora_B", b"\x02" * 4096),
    ],
    is_lora_only=True,
    expert_id=12,
)
print(f"Published MoE-LoRA v{ver} atomically (blake3={digest[:16]}...)")

# Rollout pool pushes a trajectory that experienced an in-flight weight swap mid-generation!
buf.push(
    trajectory_id=101,
    prompt_group_id=7,
    tokens=[42, 43, 44, 45],
    old_logprobs=[-0.8, -0.6, -0.4, -0.3],
    token_policy_versions=[0, 0, 1, 1],
    reward=0.95,
    advantage=-0.25,
)

buf.advance_policy_version(1)
batch = buf.pop_batch(batch_size=8)
tis_weights = wf.compute_tis_weights(
    old_logprobs=batch[0]["old_logprobs"],
    new_logprobs=[-0.7, -0.5, -0.35, -0.25],
    token_policy_versions=batch[0]["token_policy_versions"],
    current_policy_version=1,
    advantage=batch[0]["advantage"],
    ratio_cap=5.0,
    enable_opsm=True,
)
print("Per-token TIS+OPSM weights:", tis_weights)
print("Buffer stats:", buf.stats())
