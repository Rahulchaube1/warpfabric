//! # WarpFabric Core
//!
//! Unified zero-copy Rust tensor fabric solving the 7 compounding system-boundary
//! bottlenecks across modern AI training, RL post-training, and agentic LLM serving:
//!
//! 1. [`safetensors`] — Zero-copy `mmap` & parallel multi-threaded `.safetensors` streamer
//! 2. [`vtm`] — Zero-fragmentation slab-paged Virtual Tensor Memory, multi-tier RAM ↔ NVMe
//!    content-addressed KV cache (prefix + position-independent modular hashing), and DualPath math
//! 3. [`dataloader`] — GIL-free lock-free Rust prefetch DataLoader, FFD sequence packer, and
//!    parallel lossless byte/subword tokenizer
//! 4. [`planner`] — Deterministic static 5D parallelism & pre-flight Zero-OOM VRAM planner
//! 5. [`rl_sync`] — Async RL rollout ring buffer (TIS + OPSM staleness) & atomic LoRA/MoE delta swapper
//! 6. [`diagnostics`] — Hardware-truth cluster stall detector, PCIe/IB inspector & Collective Flight Recorder
//! 7. [`router`] — Sub-millisecond prefix-affinity & DualPath Prefill/Decode request router

pub mod dataloader;
pub mod diagnostics;
pub mod error;
pub mod planner;
pub mod rl_sync;
pub mod router;
pub mod safetensors;
pub mod vtm;

pub use error::{Result, WarpError};
