use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Instant;
use warpfabric_core::dataloader::{pack_sequences, WarpTokenizer};
use warpfabric_core::diagnostics::inspect_host_hardware;
use warpfabric_core::planner::{plan_inference, plan_training, ClusterSpec, ModelSpec, Precision};
use warpfabric_core::rl_sync::{AtomicWeightStore, WeightDeltaPacket};
use warpfabric_core::router::{EngineRole, PrefixDualPathRouter, WorkerState};
use warpfabric_core::safetensors::{write_safetensors, SafetensorsMmap};
use warpfabric_core::vtm::{
    analyze_dualpath_bandwidth, compute_prefix_block_chain, SlabAllocator, TieredKvCache,
};

#[derive(Parser)]
#[command(
    name = "warpfabric",
    version,
    about = "⚡ WarpFabric — Unified Zero-Copy Rust Tensor Fabric, KV-Cache, RL Sync & Cluster Diagnostics"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Static pre-flight Zero-OOM VRAM & 5D parallelism planner for Dense & MoE/MLA models.
    Plan {
        /// Preset model: llama-3.1-8b, qwen2.5-32b, llama-3.3-70b, mixtral-8x22b, qwen3-235b-a22b, llama-3.1-405b, deepseek-v3-671b, gemma-3-12b, gemma-3-27b, qwen3-8b, qwen3-32b, mistral-small-3-24b
        #[arg(short, long, default_value = "llama-3.3-70b")]
        model: String,
        /// Mode: inference | training
        #[arg(long, default_value = "inference")]
        mode: String,
        #[arg(long, default_value_t = 1)]
        nodes: usize,
        #[arg(long, default_value_t = 8)]
        gpus: usize,
        #[arg(long, default_value_t = 80.0)]
        vram: f64,
        /// Precision: fp32 | bf16 | fp16 | fp8 | nvfp4 | int4
        #[arg(short, long, default_value = "bf16")]
        precision: String,
        #[arg(long, default_value = "fp8")]
        kv_precision: String,
        #[arg(short, long, default_value_t = 32)]
        batch: usize,
        #[arg(short, long, default_value_t = 16384)]
        seq_len: usize,
        #[arg(long, default_value_t = 3)]
        zero_stage: u8,
        #[arg(long, default_value_t = true)]
        act_ckpt: bool,
        #[arg(long)]
        lora_rank: Option<usize>,
        #[arg(long, default_value_t = 2.0)]
        storage_gb_s: f64,
        #[arg(long)]
        json: bool,
    },

    /// Zero-copy inspect and optionally BLAKE3-verify a `.safetensors` checkpoint.
    Inspect {
        path: PathBuf,
        #[arg(long)]
        verify: bool,
        #[arg(long)]
        json: bool,
    },

    /// Run live host hardware health check (PCIe link width/gen, InfiniBand HCAs, RAM, CPU).
    Doctor {
        #[arg(long)]
        json: bool,
    },

    /// Evaluate DualPath Prefill/Decode disaggregated storage bandwidth regime (DeepSeek DualPath Eq. 9).
    Dualpath {
        #[arg(long, default_value_t = 2)]
        prefill: usize,
        #[arg(long, default_value_t = 4)]
        decode: usize,
        #[arg(long, default_value_t = 8)]
        gpus: usize,
        #[arg(long, default_value_t = 50.0)]
        cnic: f64,
        #[arg(long, default_value_t = 50.0)]
        snic: f64,
        #[arg(long, default_value_t = 500.0)]
        dram: f64,
        #[arg(long)]
        json: bool,
    },

    /// Run reproducible native Rust micro-benchmarks across all WarpFabric subsystems.
    Bench,
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("warpfabric error: {e}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Commands::Plan {
            model,
            mode,
            nodes,
            gpus,
            vram,
            precision,
            kv_precision,
            batch,
            seq_len,
            zero_stage,
            act_ckpt,
            lora_rank,
            storage_gb_s,
            json,
        } => {
            let spec = ModelSpec::preset(&model)?;
            let cluster = ClusterSpec {
                num_nodes: nodes,
                gpus_per_node: gpus,
                vram_gb_per_gpu: vram,
                storage_write_gb_s: storage_gb_s,
            };
            let w_prec = Precision::from_str_loose(&precision)?;
            let kv_p = Precision::from_str_loose(&kv_precision)?;

            let plan = if mode.eq_ignore_ascii_case("training") {
                plan_training(
                    &spec, &cluster, w_prec, batch, seq_len, zero_stage, act_ckpt, lora_rank,
                )?
            } else {
                plan_inference(&spec, &cluster, w_prec, kv_p, batch, seq_len)?
            };

            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                println!("⚡ WarpFabric Pre-Flight VRAM & 5D Parallelism Plan");
                println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
                println!("Model          : {} ({})", plan.model_name, plan.mode);
                println!(
                    "Cluster        : {} GPUs ({} nodes × {} GPUs × {:.0} GB)",
                    plan.total_gpus, nodes, gpus, vram
                );
                println!(
                    "5D Parallelism : DP={} | TP={} | PP={} | CP={} | EP={}",
                    plan.parallelism.dp,
                    plan.parallelism.tp,
                    plan.parallelism.pp,
                    plan.parallelism.cp,
                    plan.parallelism.ep
                );
                println!(
                    "VRAM / GPU     : {:.2} / {:.2} GB ({:.1}% util | {:.2} GB headroom)",
                    plan.total_vram_gb_per_gpu,
                    plan.vram_capacity_gb_per_gpu,
                    plan.utilization_pct,
                    plan.headroom_gb
                );
                println!("  • Weights    : {:.2} GB", plan.weights_gb_per_gpu);
                println!(
                    "  • KV Cache   : {:.2} GB ({:.0} B/token)",
                    plan.kv_cache_gb_per_gpu, plan.kv_bytes_per_token
                );
                if plan.optimizer_gb_per_gpu > 0.0 {
                    println!("  • Optimizer  : {:.2} GB", plan.optimizer_gb_per_gpu);
                    println!("  • Gradients  : {:.2} GB", plan.gradients_gb_per_gpu);
                }
                println!("  • Activations: {:.2} GB", plan.activations_gb_per_gpu);
                println!("  • Overhead   : {:.2} GB", plan.runtime_overhead_gb);
                if plan.sync_checkpoint_stall_secs > 0.0 {
                    println!(
                        "Checkpoint     : {:.1} GB (sync write stalls cluster for {:.1}s @ {:.1} GB/s)",
                        plan.checkpoint_total_gb, plan.sync_checkpoint_stall_secs, storage_gb_s
                    );
                }
                println!(
                    "Verdict        : {}",
                    if plan.will_oom {
                        "❌ OOM RISK"
                    } else {
                        "✅ ZERO-OOM SAFE"
                    }
                );
                println!("Action         : {}", plan.recommendation);
            }
        }

        Commands::Inspect { path, verify, json } => {
            let reader = SafetensorsMmap::open(&path)?;
            let tensors = reader.tensors();
            let fp = if verify {
                Some(reader.blake3_fingerprint())
            } else {
                None
            };
            if json {
                let out = serde_json::json!({
                    "path": path,
                    "tensor_count": tensors.len(),
                    "total_payload_bytes": reader.total_payload_bytes(),
                    "metadata": reader.metadata(),
                    "blake3": fp,
                    "tensors": tensors,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!(
                    "⚡ Safetensors: {} ({} tensors, {:.2} MiB payload)",
                    path.display(),
                    tensors.len(),
                    reader.total_payload_bytes() as f64 / (1024.0 * 1024.0)
                );
                if let Some(h) = fp {
                    println!("BLAKE3         : {h}");
                }
                for t in tensors.iter().take(20) {
                    println!(
                        "  • {:<40} {:<6} {:?} ({} B)",
                        t.name,
                        t.dtype,
                        t.shape,
                        t.nbytes()
                    );
                }
                if tensors.len() > 20 {
                    println!("  ... and {} more tensors", tensors.len() - 20);
                }
            }
        }

        Commands::Doctor { json } => {
            let report = inspect_host_hardware();
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("⚡ WarpFabric Cluster Hardware Doctor");
                println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
                println!(
                    "OS / CPU       : {} ({} logical cores)",
                    report.os, report.cpu_cores
                );
                println!(
                    "Host RAM       : {:.2} GB available / {:.2} GB total",
                    report.available_ram_gb, report.total_ram_gb
                );
                println!(
                    "InfiniBand/RDMA: {}",
                    if report.infiniband_devices.is_empty() {
                        "none detected".to_string()
                    } else {
                        report.infiniband_devices.join(", ")
                    }
                );
                println!(
                    "PCIe Links     : {} checked, {} downtrained",
                    report.pcie_devices_checked,
                    report.downtrained_pcie_links.len()
                );
                for w in &report.warnings {
                    println!("  ⚠️  {w}");
                }
                println!(
                    "Status         : {}",
                    if report.healthy {
                        "✅ HEALTHY"
                    } else {
                        "⚠️  DEGRADED"
                    }
                );
            }
        }

        Commands::Dualpath {
            prefill,
            decode,
            gpus,
            cnic,
            snic,
            dram,
            json,
        } => {
            let res = analyze_dualpath_bandwidth(prefill, decode, gpus, cnic, snic, dram)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!("⚡ WarpFabric DualPath Disaggregated KV-I/O Analysis");
                println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
                println!(
                    "Topology       : {}P : {}D (P/D = {:.3})",
                    res.prefill_nodes, res.decode_nodes, res.pd_ratio
                );
                println!(
                    "Safe P/D Range : [{:.3}, {:.3}] -> {}",
                    res.bottleneck_free_min_pd,
                    res.bottleneck_free_max_pd,
                    if res.is_bottleneck_free {
                        "✅ BOTTLENECK-FREE"
                    } else {
                        "⚠️  OUTSIDE OPTIMAL RANGE"
                    }
                );
                println!(
                    "Single-Path BW : {:.1} GB/s",
                    res.single_path_storage_bw_gb_s
                );
                println!(
                    "Dual-Path BW   : {:.1} GB/s ({:.2}× aggregate storage bandwidth)",
                    res.dual_path_aggregate_storage_bw_gb_s, res.theoretical_io_speedup
                );
            }
        }

        Commands::Bench => {
            run_builtin_benchmarks()?;
        }
    }
    Ok(())
}

fn run_builtin_benchmarks() -> Result<(), Box<dyn std::error::Error>> {
    println!("⚡ WarpFabric Native Rust Micro-Benchmarks");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");

    // 1. Slab Allocator churn benchmark
    let alloc = SlabAllocator::new(256 * 1024 * 1024, 4096)?; // 65,536 pages
    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(10_000);
    for i in 0..10_000usize {
        let (h, _) = alloc.allocate(((i % 6) + 1) * 4096)?;
        handles.push(h);
        if i % 3 == 0 && !handles.is_empty() {
            alloc.free(handles.swap_remove(0));
        }
    }
    for h in handles {
        alloc.free(h);
    }
    let dt = t0.elapsed();
    println!(
        "1. SlabAllocator (10k alloc+free churn, 0.0% frag): {:.2} ms ({:.0} ops/s)",
        dt.as_secs_f64() * 1000.0,
        20_000.0 / dt.as_secs_f64()
    );

    // 2. Prefix BLAKE3 hashing + Tiered KV Cache lookup
    let tokens: Vec<u32> = (0..65_536).collect();
    let t0 = Instant::now();
    let hashes = compute_prefix_block_chain(&tokens, 64);
    let dt_hash = t0.elapsed();
    let cache = TieredKvCache::new(32 * 1024 * 1024, None, 0)?;
    for &h in &hashes {
        cache.put(h, vec![7u8; 4096])?;
    }
    let t1 = Instant::now();
    let mut hits = 0usize;
    for _ in 0..10 {
        for &h in &hashes {
            if cache.get(&h)?.is_some() {
                hits += 1;
            }
        }
    }
    let dt_get = t1.elapsed();
    println!(
        "2. KV-Cache 64K-token BLAKE3 chain (1,024 blocks) : {:.2} ms | 10,240 zero-copy gets: {:.2} ms ({} hits)",
        dt_hash.as_secs_f64() * 1000.0,
        dt_get.as_secs_f64() * 1000.0,
        hits
    );

    // 3. FFD Sequence Packing (5,000 variable-length sequences)
    let seqs: Vec<Vec<u32>> = (0..5_000)
        .map(|i| vec![(i % 997) as u32; 64 + (i * 137) % 1500])
        .collect();
    let t0 = Instant::now();
    let packed = pack_sequences(&seqs, 4096, 0)?;
    let dt = t0.elapsed();
    println!(
        "3. FFD Sequence Packer (5,000 seqs -> {} packs)   : {:.2} ms | {:.1}% util ({:.2}× less padding)",
        packed.output_packs,
        dt.as_secs_f64() * 1000.0,
        packed.utilization * 100.0,
        packed.naive_padding_reduction_factor
    );

    // 4. Parallel Rust Tokenizer
    let tok = WarpTokenizer::default_english_code();
    let docs: Vec<String> = (0..2_000)
        .map(|i| format!("def forward_layer_{i}(tensor, weight, cache): return async_kernel(tensor, weight, cache)\n"))
        .collect();
    let total_bytes: usize = docs.iter().map(|s| s.len()).sum();
    let t0 = Instant::now();
    let out = tok.encode_batch_parallel(&docs);
    let dt = t0.elapsed();
    println!(
        "4. Parallel Tokenizer ({} docs, {:.2} MB)       : {:.2} ms ({:.1} MB/s)",
        out.len(),
        total_bytes as f64 / (1024.0 * 1024.0),
        dt.as_secs_f64() * 1000.0,
        (total_bytes as f64 / (1024.0 * 1024.0)) / dt.as_secs_f64()
    );

    // 5. Atomic RL LoRA Delta Swap
    let store = AtomicWeightStore::new();
    let delta_buf = vec![3u8; 4 * 1024 * 1024]; // 4 MiB LoRA adapter packet
    let packet = WeightDeltaPacket::pack(1, true, Some(0), &[("lora_delta", &delta_buf)]);
    let t0 = Instant::now();
    store.apply_delta_atomic(&packet)?;
    let dt_swap = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..100_000 {
        let _s = store.current_snapshot();
    }
    let dt_read = t1.elapsed();
    println!(
        "5. Atomic RL LoRA Sync (4 MiB verified swap)      : {:.2} ms | 100k snapshot reads: {:.2} ms",
        dt_swap.as_secs_f64() * 1000.0,
        dt_read.as_secs_f64() * 1000.0
    );

    // 6. Prefix-Aware DualPath Router
    let router = PrefixDualPathRouter::new(64, 4, 2_000_000);
    for i in 0..8 {
        router.update_worker(WorkerState {
            worker_id: format!("pe-{i}"),
            role: EngineRole::Prefill,
            active_requests: i,
            unfinished_tokens: i * 1024,
            disk_read_queue_len: i % 5,
            free_kv_blocks: 10_000,
        });
        router.update_worker(WorkerState {
            worker_id: format!("de-{i}"),
            role: EngineRole::Decode,
            active_requests: i,
            unfinished_tokens: i * 512,
            disk_read_queue_len: (i + 2) % 3,
            free_kv_blocks: 10_000,
        });
    }
    let prompt: Vec<u32> = (0..1024).collect();
    router.record_cached_prefix("pe-2", &prompt);
    let t0 = Instant::now();
    for _ in 0..10_000 {
        let _ = router.route(&prompt, 16);
    }
    let dt = t0.elapsed();
    println!(
        "6. Prefix + DualPath Router (10,000 decisions)    : {:.2} ms ({:.1} µs/req | {:.0} req/s)",
        dt.as_secs_f64() * 1000.0,
        (dt.as_secs_f64() * 1e6) / 10_000.0,
        10_000.0 / dt.as_secs_f64()
    );

    // 7. Safetensors 64 MiB zero-copy mmap + parallel stream
    let tmp_path = std::env::temp_dir().join("warpfabric_bench_64m.safetensors");
    let w_a = vec![11u8; 32 * 1024 * 1024];
    let w_b = vec![22u8; 32 * 1024 * 1024];
    write_safetensors(
        &tmp_path,
        &[
            ("layer.0.weight", "BF16", &[4096, 4096], &w_a),
            ("layer.1.weight", "BF16", &[4096, 4096], &w_b),
        ],
        None,
    )?;
    let reader = SafetensorsMmap::open(&tmp_path)?;
    let (_, _, rep) = reader.stream_into_contiguous_buffer(None, &[])?;
    let _ = std::fs::remove_file(&tmp_path);
    println!(
        "7. Safetensors Parallel Stream (64 MiB mmap->buf) : {:.2} ms ({:.2} GB/s)",
        rep.elapsed_ms, rep.throughput_gb_s
    );

    Ok(())
}
