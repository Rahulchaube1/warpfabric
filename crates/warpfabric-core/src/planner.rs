//! Module 4: Static Pre-Flight VRAM & 5D Parallelism Zero-OOM Planner.
//!
//! Solves trial-and-error CUDA Out-of-Memory crashes and misconfigured sharding by
//! analytically calculating exact VRAM budgets (weights, KV cache for GQA & MLA,
//! optimizer states, gradients, activations, checkpoint I/O) and solving optimal
//! `(DP, TP, PP, CP, EP)` topologies BEFORE launching a single GPU job.

use crate::error::{Result, WarpError};
use serde::{Deserialize, Serialize};

/// Supported numerical precisions and their byte footprints.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Precision {
    Fp32,
    Bf16,
    Fp16,
    Fp8,
    NvFp4,
    Int4,
}

impl Precision {
    pub fn bytes_per_element(self) -> f64 {
        match self {
            Precision::Fp32 => 4.0,
            Precision::Bf16 | Precision::Fp16 => 2.0,
            Precision::Fp8 => 1.0,
            Precision::NvFp4 | Precision::Int4 => 0.5625, // 4-bit + block scale overhead (~0.5625 B)
        }
    }

    pub fn from_str_loose(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fp32" | "f32" => Ok(Precision::Fp32),
            "bf16" => Ok(Precision::Bf16),
            "fp16" | "f16" => Ok(Precision::Fp16),
            "fp8" | "f8" => Ok(Precision::Fp8),
            "nvfp4" | "fp4" => Ok(Precision::NvFp4),
            "int4" | "nf4" | "awq" | "gptq" => Ok(Precision::Int4),
            other => Err(WarpError::InvalidConfig(format!(
                "unknown precision '{other}' (expected fp32|bf16|fp16|fp8|nvfp4|int4)"
            ))),
        }
    }
}

/// Attention KV architecture (standard MHA/GQA vs. DeepSeek compressed MLA).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum AttentionKind {
    /// Grouped-Query Attention (also covers MHA when `num_kv_heads == num_heads`).
    Gqa {
        num_kv_heads: usize,
        head_dim: usize,
    },
    /// Multi-Head Latent Attention (DeepSeek-V2/V3/V3.2 compressed KV latent cache).
    Mla {
        kv_lora_rank: usize,
        qk_rope_head_dim: usize,
    },
}

/// Complete architectural description of a Dense or Mixture-of-Experts Transformer model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    pub total_params_billions: f64,
    pub active_params_billions: f64,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_experts: usize,
    pub active_experts: usize,
    pub attention: AttentionKind,
}

impl ModelSpec {
    /// Look up built-in architectural specs for flagship 2025–2026 models.
    pub fn preset(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "llama-3.1-8b" | "llama3-8b" => Ok(Self {
                name: "Llama-3.1-8B".into(),
                total_params_billions: 8.03,
                active_params_billions: 8.03,
                num_layers: 32,
                hidden_size: 4096,
                num_attention_heads: 32,
                num_experts: 1,
                active_experts: 1,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 8,
                    head_dim: 128,
                },
            }),
            "qwen2.5-32b" => Ok(Self {
                name: "Qwen2.5-32B".into(),
                total_params_billions: 32.5,
                active_params_billions: 32.5,
                num_layers: 64,
                hidden_size: 5120,
                num_attention_heads: 40,
                num_experts: 1,
                active_experts: 1,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 8,
                    head_dim: 128,
                },
            }),
            "llama-3.3-70b" | "llama3-70b" => Ok(Self {
                name: "Llama-3.3-70B".into(),
                total_params_billions: 70.6,
                active_params_billions: 70.6,
                num_layers: 80,
                hidden_size: 8192,
                num_attention_heads: 64,
                num_experts: 1,
                active_experts: 1,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 8,
                    head_dim: 128,
                },
            }),
            "mixtral-8x22b" => Ok(Self {
                name: "Mixtral-8x22B".into(),
                total_params_billions: 141.0,
                active_params_billions: 39.0,
                num_layers: 56,
                hidden_size: 6144,
                num_attention_heads: 48,
                num_experts: 8,
                active_experts: 2,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 8,
                    head_dim: 128,
                },
            }),
            "qwen3-235b" | "qwen3-235b-a22b" => Ok(Self {
                name: "Qwen3-235B-A22B".into(),
                total_params_billions: 235.0,
                active_params_billions: 22.0,
                num_layers: 94,
                hidden_size: 4096,
                num_attention_heads: 64,
                num_experts: 128,
                active_experts: 8,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 4,
                    head_dim: 128,
                },
            }),
            "llama-3.1-405b" | "llama3-405b" => Ok(Self {
                name: "Llama-3.1-405B".into(),
                total_params_billions: 405.0,
                active_params_billions: 405.0,
                num_layers: 126,
                hidden_size: 16384,
                num_attention_heads: 128,
                num_experts: 1,
                active_experts: 1,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 8,
                    head_dim: 128,
                },
            }),
            "deepseek-v3" | "deepseek-v3-671b" | "deepseek-v3.2" => Ok(Self {
                name: "DeepSeek-V3-671B (MLA+MoE)".into(),
                total_params_billions: 671.0,
                active_params_billions: 37.0,
                num_layers: 61,
                hidden_size: 7168,
                num_attention_heads: 128,
                num_experts: 256,
                active_experts: 8,
                attention: AttentionKind::Mla {
                    kv_lora_rank: 512,
                    qk_rope_head_dim: 64,
                },
            }),
            "gemma-3-12b" => Ok(Self {
                name: "Gemma-3-12B".into(),
                total_params_billions: 12.2,
                active_params_billions: 12.2,
                num_layers: 48,
                hidden_size: 3840,
                num_attention_heads: 16,
                num_experts: 1,
                active_experts: 1,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 8,
                    head_dim: 256,
                },
            }),
            "gemma-3-27b" => Ok(Self {
                name: "Gemma-3-27B".into(),
                total_params_billions: 27.4,
                active_params_billions: 27.4,
                num_layers: 62,
                hidden_size: 5376,
                num_attention_heads: 32,
                num_experts: 1,
                active_experts: 1,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 16,
                    head_dim: 128,
                },
            }),
            "qwen3-8b" => Ok(Self {
                name: "Qwen3-8B".into(),
                total_params_billions: 8.2,
                active_params_billions: 8.2,
                num_layers: 36,
                hidden_size: 4096,
                num_attention_heads: 32,
                num_experts: 1,
                active_experts: 1,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 8,
                    head_dim: 128,
                },
            }),
            "qwen3-32b" => Ok(Self {
                name: "Qwen3-32B".into(),
                total_params_billions: 32.8,
                active_params_billions: 32.8,
                num_layers: 64,
                hidden_size: 5120,
                num_attention_heads: 64,
                num_experts: 1,
                active_experts: 1,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 8,
                    head_dim: 128,
                },
            }),
            "mistral-small-3-24b" => Ok(Self {
                name: "Mistral-Small-3-24B".into(),
                total_params_billions: 23.6,
                active_params_billions: 23.6,
                num_layers: 40,
                hidden_size: 5120,
                num_attention_heads: 32,
                num_experts: 1,
                active_experts: 1,
                attention: AttentionKind::Gqa {
                    num_kv_heads: 8,
                    head_dim: 128,
                },
            }),
            other => Err(WarpError::InvalidConfig(format!(
                "unknown preset '{other}'. Available: llama-3.1-8b, qwen2.5-32b, llama-3.3-70b, mixtral-8x22b, qwen3-235b-a22b, llama-3.1-405b, deepseek-v3-671b, gemma-3-12b, gemma-3-27b, qwen3-8b, qwen3-32b, mistral-small-3-24b"
            ))),
        }
    }

    /// Exact KV-cache bytes consumed per token across all layers at `kv_precision`.
    pub fn kv_bytes_per_token(&self, kv_precision: Precision) -> f64 {
        let elem = kv_precision.bytes_per_element();
        match self.attention {
            AttentionKind::Gqa {
                num_kv_heads,
                head_dim,
            } => 2.0 * (self.num_layers as f64) * (num_kv_heads as f64) * (head_dim as f64) * elem,
            AttentionKind::Mla {
                kv_lora_rank,
                qk_rope_head_dim,
            } => (self.num_layers as f64) * ((kv_lora_rank + qk_rope_head_dim) as f64) * elem,
        }
    }
}

/// Hardware cluster specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterSpec {
    pub num_nodes: usize,
    pub gpus_per_node: usize,
    pub vram_gb_per_gpu: f64,
    pub storage_write_gb_s: f64,
}

/// 5D Parallelism topology.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Parallelism5D {
    pub dp: usize,
    pub tp: usize,
    pub pp: usize,
    pub cp: usize,
    pub ep: usize,
}

/// Detailed pre-flight memory and risk report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryPlan {
    pub model_name: String,
    pub mode: String,
    pub total_gpus: usize,
    pub parallelism: Parallelism5D,
    pub weights_gb_per_gpu: f64,
    pub kv_cache_gb_per_gpu: f64,
    pub optimizer_gb_per_gpu: f64,
    pub gradients_gb_per_gpu: f64,
    pub activations_gb_per_gpu: f64,
    pub runtime_overhead_gb: f64,
    pub total_vram_gb_per_gpu: f64,
    pub vram_capacity_gb_per_gpu: f64,
    pub utilization_pct: f64,
    pub headroom_gb: f64,
    pub will_oom: bool,
    pub kv_bytes_per_token: f64,
    pub checkpoint_total_gb: f64,
    pub sync_checkpoint_stall_secs: f64,
    pub recommendation: String,
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Compute exact pre-flight VRAM budget for **Inference Serving** and auto-select optimal TP/PP/DP.
pub fn plan_inference(
    model: &ModelSpec,
    cluster: &ClusterSpec,
    weight_precision: Precision,
    kv_precision: Precision,
    batch_size: usize,
    seq_len: usize,
) -> Result<MemoryPlan> {
    let total_gpus = cluster.num_nodes * cluster.gpus_per_node;
    if total_gpus == 0 || cluster.vram_gb_per_gpu <= 0.0 {
        return Err(WarpError::InvalidConfig(
            "cluster must have >= 1 GPU".into(),
        ));
    }

    let total_weight_gb =
        (model.total_params_billions * 1e9 * weight_precision.bytes_per_element()) / GIB;
    let kv_bpt = model.kv_bytes_per_token(kv_precision);
    let total_kv_gb = (kv_bpt * (batch_size as f64) * (seq_len as f64)) / GIB;

    // Solve minimal intra-node TP then inter-node PP so model + KV fits with >= 12% headroom.
    let usable_vram = cluster.vram_gb_per_gpu * 0.88;
    let mut best_tp = 1usize;
    let mut best_pp = 1usize;
    let mut found = false;

    for pp in [1, 2, 4, 8, 16, 32] {
        if pp > cluster.num_nodes {
            continue;
        }
        for tp in [1, 2, 4, 8] {
            if tp > cluster.gpus_per_node {
                continue;
            }
            let shard = (tp * pp) as f64;
            let w = total_weight_gb / shard;
            let kv = total_kv_gb / shard;
            let act = ((batch_size as f64) * (model.hidden_size as f64) * 4.0 * 4.0) / GIB;
            let overhead = 1.5;
            if w + kv + act + overhead <= usable_vram {
                best_tp = tp;
                best_pp = pp;
                found = true;
                break;
            }
        }
        if found {
            break;
        }
    }

    if !found {
        best_tp = cluster.gpus_per_node.min(8);
        best_pp = cluster.num_nodes;
    }

    let ep = if model.num_experts > 1 {
        best_tp.min(model.num_experts)
    } else {
        1
    };
    let dp = (total_gpus / (best_tp * best_pp)).max(1);
    let shard = (best_tp * best_pp) as f64;

    let weights_gb = total_weight_gb / shard;
    let kv_gb = total_kv_gb / shard;
    let activations_gb = ((batch_size as f64) * (model.hidden_size as f64) * 16.0) / GIB;
    let overhead_gb = 1.5;
    let total_vram = weights_gb + kv_gb + activations_gb + overhead_gb;
    let headroom = cluster.vram_gb_per_gpu - total_vram;
    let will_oom = total_vram > cluster.vram_gb_per_gpu * 0.96;

    let rec = if will_oom {
        format!(
            "OOM RISK! Requires {:.1} GB/GPU vs {:.1} GB capacity. Reduce precision (e.g. FP8/NVFP4), offload KV cache to WarpFabric NVMe Tier, or scale to more nodes.",
            total_vram, cluster.vram_gb_per_gpu
        )
    } else {
        format!(
            "SAFE: Deploy with TP={}, PP={}, DP={} (EP={}). {:.1} GB headroom per GPU; enable WarpFabric VTM NVMe KV spillover for >{} concurrent agent sessions.",
            best_tp, best_pp, dp, ep, headroom, batch_size
        )
    };

    Ok(MemoryPlan {
        model_name: model.name.clone(),
        mode: "inference".into(),
        total_gpus,
        parallelism: Parallelism5D {
            dp,
            tp: best_tp,
            pp: best_pp,
            cp: 1,
            ep,
        },
        weights_gb_per_gpu: weights_gb,
        kv_cache_gb_per_gpu: kv_gb,
        optimizer_gb_per_gpu: 0.0,
        gradients_gb_per_gpu: 0.0,
        activations_gb_per_gpu: activations_gb,
        runtime_overhead_gb: overhead_gb,
        total_vram_gb_per_gpu: total_vram,
        vram_capacity_gb_per_gpu: cluster.vram_gb_per_gpu,
        utilization_pct: (total_vram / cluster.vram_gb_per_gpu) * 100.0,
        headroom_gb: headroom,
        will_oom,
        kv_bytes_per_token: kv_bpt,
        checkpoint_total_gb: total_weight_gb,
        sync_checkpoint_stall_secs: 0.0,
        recommendation: rec,
    })
}

/// Compute exact pre-flight VRAM & checkpoint stall plan for **Distributed Training / RL Post-Training**
/// (supports FSDP2/ZeRO-3 full sharding, LoRA adapter training, and selective activation checkpointing).
#[allow(clippy::too_many_arguments)]
pub fn plan_training(
    model: &ModelSpec,
    cluster: &ClusterSpec,
    weight_precision: Precision,
    micro_batch_size: usize,
    seq_len: usize,
    zero_stage: u8,
    activation_checkpointing: bool,
    lora_rank: Option<usize>,
) -> Result<MemoryPlan> {
    let total_gpus = cluster.num_nodes * cluster.gpus_per_node;
    if total_gpus == 0 || cluster.vram_gb_per_gpu <= 0.0 {
        return Err(WarpError::InvalidConfig(
            "cluster must have >= 1 GPU".into(),
        ));
    }

    let params = model.total_params_billions * 1e9;
    let trainable_fraction = match lora_rank {
        Some(r) if r > 0 => ((r as f64) * 0.0005).clamp(0.002, 0.08),
        _ => 1.0,
    };

    let tp = if model.total_params_billions >= 70.0 {
        cluster.gpus_per_node.min(8)
    } else if model.total_params_billions >= 30.0 {
        cluster.gpus_per_node.min(4)
    } else {
        1
    };
    let cp = if seq_len >= 65536 && cluster.gpus_per_node >= tp * 2 {
        2
    } else {
        1
    };
    let ep = if model.num_experts > 1 {
        (total_gpus / tp).clamp(1, model.num_experts.min(8))
    } else {
        1
    };
    let dp = (total_gpus / (tp * cp)).max(1);

    let full_weights_gb = (params * weight_precision.bytes_per_element()) / GIB;
    // AdamW mixed-precision: FP32 master weights (4B) + m (4B) + v (4B) = 12B per trainable param.
    let full_opt_gb = (params * trainable_fraction * 12.0) / GIB;
    let full_grad_gb = (params * trainable_fraction * 2.0) / GIB;

    let (w_div, g_div, o_div) = match zero_stage {
        3 => ((tp * dp) as f64, (tp * dp) as f64, (tp * dp) as f64),
        2 => (tp as f64, (tp * dp) as f64, (tp * dp) as f64),
        1 => (tp as f64, tp as f64, (tp * dp) as f64),
        _ => (tp as f64, tp as f64, tp as f64),
    };

    let weights_gb = full_weights_gb / w_div;
    let grads_gb = full_grad_gb / g_div;
    let opt_gb = full_opt_gb / o_div;

    // FlashAttention activation memory estimate (Korthikanti et al. + selective checkpointing).
    let raw_act_bytes = (model.num_layers as f64)
        * (micro_batch_size as f64)
        * (seq_len as f64)
        * (model.hidden_size as f64)
        * 16.0
        / ((tp * cp) as f64);
    let act_factor = if activation_checkpointing { 0.18 } else { 1.0 };
    let activations_gb = (raw_act_bytes * act_factor) / GIB;

    let overhead_gb = 2.5;
    let total_vram = weights_gb + grads_gb + opt_gb + activations_gb + overhead_gb;
    let headroom = cluster.vram_gb_per_gpu - total_vram;
    let will_oom = total_vram > cluster.vram_gb_per_gpu * 0.95;

    let checkpoint_total_gb = full_weights_gb + full_opt_gb;
    let sync_stall = if cluster.storage_write_gb_s > 0.0 {
        checkpoint_total_gb / cluster.storage_write_gb_s
    } else {
        0.0
    };

    let rec = if will_oom {
        format!(
            "OOM RISK ({:.1} GB > {:.1} GB)! Enable ZeRO-3/FSDP2, activation checkpointing, LoRA, or increase cluster GPUs.",
            total_vram, cluster.vram_gb_per_gpu
        )
    } else {
        format!(
            "SAFE: Use DP={}, TP={}, CP={}, EP={} (ZeRO-{}). Synchronous checkpoint ({:.0} GB) would stall all {} GPUs for {:.1}s — enable WarpFabric CoW async checkpointing for 0s GPU stall.",
            dp, tp, cp, ep, zero_stage, checkpoint_total_gb, total_gpus, sync_stall
        )
    };

    Ok(MemoryPlan {
        model_name: model.name.clone(),
        mode: if lora_rank.is_some() {
            "training-lora".into()
        } else {
            "training-full".into()
        },
        total_gpus,
        parallelism: Parallelism5D {
            dp,
            tp,
            pp: 1,
            cp,
            ep,
        },
        weights_gb_per_gpu: weights_gb,
        kv_cache_gb_per_gpu: 0.0,
        optimizer_gb_per_gpu: opt_gb,
        gradients_gb_per_gpu: grads_gb,
        activations_gb_per_gpu: activations_gb,
        runtime_overhead_gb: overhead_gb,
        total_vram_gb_per_gpu: total_vram,
        vram_capacity_gb_per_gpu: cluster.vram_gb_per_gpu,
        utilization_pct: (total_vram / cluster.vram_gb_per_gpu) * 100.0,
        headroom_gb: headroom,
        will_oom,
        kv_bytes_per_token: model.kv_bytes_per_token(weight_precision),
        checkpoint_total_gb,
        sync_checkpoint_stall_secs: sync_stall,
        recommendation: rec,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepseek_v3_mla_kv_cache_is_dramatically_smaller_than_gqa() {
        let ds = ModelSpec::preset("deepseek-v3-671b").unwrap();
        let llama405 = ModelSpec::preset("llama-3.1-405b").unwrap();
        let ds_kv = ds.kv_bytes_per_token(Precision::Fp8);
        let l_kv = llama405.kv_bytes_per_token(Precision::Fp8);
        assert!(
            ds_kv < l_kv * 0.2,
            "MLA KV ({ds_kv}) should be <20% of GQA 405B ({l_kv})"
        );
    }

    #[test]
    fn training_planner_detects_oom_and_checkpoint_stall() {
        let qwen32 = ModelSpec::preset("qwen3-32b").unwrap();
        let single_gpu = ClusterSpec {
            num_nodes: 1,
            gpus_per_node: 1,
            vram_gb_per_gpu: 80.0,
            storage_write_gb_s: 2.0,
        };
        let oom_plan = plan_training(
            &qwen32,
            &single_gpu,
            Precision::Bf16,
            4,
            8192,
            0,
            false,
            None,
        )
        .unwrap();
        assert!(oom_plan.will_oom);
        assert!(oom_plan.checkpoint_total_gb > 350.0);
        assert!(oom_plan.sync_checkpoint_stall_secs > 180.0);

        let cluster16 = ClusterSpec {
            num_nodes: 2,
            gpus_per_node: 8,
            vram_gb_per_gpu: 80.0,
            storage_write_gb_s: 2.0,
        };
        let safe_plan =
            plan_training(&qwen32, &cluster16, Precision::Bf16, 2, 8192, 3, true, None).unwrap();
        assert!(!safe_plan.will_oom);
    }

    #[test]
    fn inference_planner_covers_gemma3_qwen3_and_mistral_small3_presets() {
        let cluster = ClusterSpec {
            num_nodes: 1,
            gpus_per_node: 8,
            vram_gb_per_gpu: 80.0,
            storage_write_gb_s: 2.0,
        };

        let cases = [
            ("gemma-3-12b", 393_216.0, false),
            ("gemma-3-27b", 507_904.0, false),
            ("qwen3-8b", 147_456.0, false),
            ("qwen3-32b", 262_144.0, false),
            ("qwen3-235b-a22b", 192_512.0, true),
            ("mistral-small-3-24b", 163_840.0, false),
        ];

        for (preset, expected_kv_bpt, is_moe) in cases {
            let spec = ModelSpec::preset(preset).unwrap();
            let plan =
                plan_inference(&spec, &cluster, Precision::Bf16, Precision::Fp16, 1, 4096).unwrap();

            assert_eq!(plan.mode, "inference");
            assert!(
                plan.weights_gb_per_gpu > 0.0,
                "{preset}: weights should be > 0"
            );
            assert!(
                (plan.kv_bytes_per_token - expected_kv_bpt).abs() < 1e-6,
                "{preset}: expected {expected_kv_bpt} KV bytes/token, got {}",
                plan.kv_bytes_per_token
            );
            assert!(!plan.will_oom, "{preset}: should fit on 8x80GB");

            if is_moe {
                assert!(
                    plan.parallelism.ep > 1,
                    "{preset}: MoE preset should set EP > 1"
                );
            } else {
                assert_eq!(
                    plan.parallelism.ep, 1,
                    "{preset}: dense preset should set EP == 1"
                );
            }
        }
    }
}
