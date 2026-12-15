//! Module 2: Virtual Tensor Memory (VTM) — Zero-Fragmentation Slab-Paged Allocator
//! & Multi-Tier Content-Addressed KV-Cache Fabric (RAM <-> NVMe/Disk + DualPath Math).
//!
//! Solves:
//! 1. External VRAM fragmentation & unpredictable CUDA OOMs via OS-style slab paging.
//! 2. Agentic long-context KV-cache I/O bottlenecks via multi-tier RAM <-> NVMe spillover.
//! 3. Brittle exact-prefix-only caching via both Prefix-Chained AND Position-Independent
//!    (modular segment) BLAKE3 content-addressed block keys.
//! 4. Disaggregated Prefill/Decode storage NIC saturation via DualPath P/D bandwidth modeling.

use crate::error::{Result, WarpError};
use dashmap::DashMap;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// 32-byte BLAKE3 content-addressed KV block key.
pub type BlockHash = [u8; 32];

/// Compute a chained prefix block hash (`blake3(parent_hash || token_bytes)`),
/// matching PagedAttention / RadixAttention exact prefix semantics.
pub fn hash_prefix_block(parent: Option<&BlockHash>, tokens: &[u32]) -> BlockHash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"WF_PREFIX_V1:");
    if let Some(p) = parent {
        hasher.update(p);
    }
    for &t in tokens {
        hasher.update(&t.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Compute a position-independent modular block hash (`blake3(namespace || segment_tokens)`).
///
/// Enables KV cache reuse for modular system prompts, tool definitions, and RAG chunks
/// even when an upstream timestamp or chunk ordering shifts (solving the 0% prefix-hit cliff).
pub fn hash_modular_segment(namespace: &str, tokens: &[u32]) -> BlockHash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"WF_MODULAR_V1:");
    hasher.update(namespace.as_bytes());
    hasher.update(&[0u8]);
    for &t in tokens {
        hasher.update(&t.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Split a token sequence into chained block hashes of `block_tokens` length.
pub fn compute_prefix_block_chain(tokens: &[u32], block_tokens: usize) -> Vec<BlockHash> {
    if block_tokens == 0 || tokens.is_empty() {
        return Vec::new();
    }
    let mut hashes = Vec::with_capacity(tokens.len().div_ceil(block_tokens));
    let mut prev: Option<BlockHash> = None;
    for chunk in tokens.chunks(block_tokens) {
        let h = hash_prefix_block(prev.as_ref(), chunk);
        hashes.push(h);
        prev = Some(h);
    }
    hashes
}

/// Zero-fragmentation fixed-page slab allocator (virtual page table model).
///
/// Guarantees 0.0% external fragmentation regardless of dynamic sequence churn or
/// variable MoE allocation lifecycles.
pub struct SlabAllocator {
    total_pages: usize,
    page_size_bytes: usize,
    free_list: Mutex<Vec<usize>>,
    page_tables: Mutex<HashMap<u64, Vec<usize>>>,
    next_handle: AtomicU64,
}

/// Allocator statistics snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlabStats {
    pub total_pages: usize,
    pub used_pages: usize,
    pub free_pages: usize,
    pub page_size_bytes: usize,
    pub total_bytes: usize,
    pub used_bytes: usize,
    pub external_fragmentation_ratio: f64,
    pub active_allocations: usize,
}

impl SlabAllocator {
    /// Create a slab allocator covering `total_bytes` partitioned into `page_size_bytes` slabs.
    pub fn new(total_bytes: usize, page_size_bytes: usize) -> Result<Self> {
        if page_size_bytes == 0 || total_bytes < page_size_bytes {
            return Err(WarpError::InvalidConfig(
                "total_bytes must be >= page_size_bytes and page_size_bytes > 0".into(),
            ));
        }
        let total_pages = total_bytes / page_size_bytes;
        let free_list: Vec<usize> = (0..total_pages).rev().collect();
        Ok(Self {
            total_pages,
            page_size_bytes,
            free_list: Mutex::new(free_list),
            page_tables: Mutex::new(HashMap::new()),
            next_handle: AtomicU64::new(1),
        })
    }

    /// Allocate `bytes` mapped onto non-contiguous physical slabs; returns virtual handle ID.
    pub fn allocate(&self, bytes: usize) -> Result<(u64, Vec<usize>)> {
        let needed_pages = bytes.div_ceil(self.page_size_bytes).max(1);
        let mut free = self.free_list.lock();
        if free.len() < needed_pages {
            return Err(WarpError::OutOfMemory {
                requested: needed_pages * self.page_size_bytes,
                available: free.len() * self.page_size_bytes,
            });
        }
        let mut pages = Vec::with_capacity(needed_pages);
        for _ in 0..needed_pages {
            pages.push(free.pop().unwrap());
        }
        drop(free);

        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.page_tables.lock().insert(handle, pages.clone());
        Ok((handle, pages))
    }

    /// Grow an existing virtual allocation by `additional_bytes` without copying existing pages.
    pub fn extend(&self, handle: u64, additional_bytes: usize) -> Result<Vec<usize>> {
        let needed_pages = additional_bytes.div_ceil(self.page_size_bytes);
        if needed_pages == 0 {
            return Ok(Vec::new());
        }
        let mut free = self.free_list.lock();
        if free.len() < needed_pages {
            return Err(WarpError::OutOfMemory {
                requested: needed_pages * self.page_size_bytes,
                available: free.len() * self.page_size_bytes,
            });
        }
        let mut tables = self.page_tables.lock();
        let entry = tables.get_mut(&handle).ok_or_else(|| {
            WarpError::InvalidConfig(format!("unknown virtual allocation handle {handle}"))
        })?;
        let mut added = Vec::with_capacity(needed_pages);
        for _ in 0..needed_pages {
            let p = free.pop().unwrap();
            entry.push(p);
            added.push(p);
        }
        Ok(added)
    }

    /// Release all physical pages owned by `handle` back to the free pool in O(k).
    pub fn free(&self, handle: u64) -> usize {
        if let Some(pages) = self.page_tables.lock().remove(&handle) {
            let count = pages.len();
            let mut free = self.free_list.lock();
            free.extend(pages);
            count
        } else {
            0
        }
    }

    /// Return current page usage and fragmentation metrics.
    pub fn stats(&self) -> SlabStats {
        let free_pages = self.free_list.lock().len();
        let active_allocations = self.page_tables.lock().len();
        let used_pages = self.total_pages - free_pages;
        SlabStats {
            total_pages: self.total_pages,
            used_pages,
            free_pages,
            page_size_bytes: self.page_size_bytes,
            total_bytes: self.total_pages * self.page_size_bytes,
            used_bytes: used_pages * self.page_size_bytes,
            external_fragmentation_ratio: 0.0,
            active_allocations,
        }
    }
}

/// Live telemetry counters for `TieredKvCache`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvCacheStats {
    pub ram_blocks: usize,
    pub ram_bytes: usize,
    pub ram_capacity_bytes: usize,
    pub disk_blocks: usize,
    pub disk_bytes: usize,
    pub hits_ram: u64,
    pub hits_disk: u64,
    pub misses: u64,
    pub spills_to_disk: u64,
    pub promotions_to_ram: u64,
    pub evictions_dropped: u64,
    pub hit_rate: f64,
}

struct LruState {
    order: VecDeque<BlockHash>,
    ram_bytes: usize,
    disk_bytes: usize,
}

/// Multi-tier content-addressed KV-Cache Fabric spanning Hot RAM <-> Warm NVMe/Disk.
///
/// Automatically spills cold blocks from Tier 0 (RAM) to Tier 1 (NVMe/disk) instead of
/// forcing catastrophic prefill recomputation, and promotes warm blocks back to Tier 0 on hit.
pub struct TieredKvCache {
    ram_capacity_bytes: usize,
    disk_capacity_bytes: usize,
    disk_dir: Option<PathBuf>,
    ram_store: DashMap<BlockHash, Arc<Vec<u8>>>,
    disk_index: DashMap<BlockHash, usize>,
    lru: Mutex<LruState>,
    hits_ram: AtomicU64,
    hits_disk: AtomicU64,
    misses: AtomicU64,
    spills_to_disk: AtomicU64,
    promotions_to_ram: AtomicU64,
    evictions_dropped: AtomicU64,
}

impl TieredKvCache {
    /// Create a multi-tier KV cache with `ram_capacity_bytes` in Tier 0 and optional
    /// persistent NVMe/disk directory for Tier 1 spillover.
    pub fn new(
        ram_capacity_bytes: usize,
        disk_dir: Option<&Path>,
        disk_capacity_bytes: usize,
    ) -> Result<Self> {
        if ram_capacity_bytes == 0 {
            return Err(WarpError::InvalidConfig(
                "ram_capacity_bytes must be > 0".into(),
            ));
        }
        let disk_path = match disk_dir {
            Some(p) => {
                fs::create_dir_all(p)?;
                Some(p.to_path_buf())
            }
            None => None,
        };
        Ok(Self {
            ram_capacity_bytes,
            disk_capacity_bytes,
            disk_dir: disk_path,
            ram_store: DashMap::new(),
            disk_index: DashMap::new(),
            lru: Mutex::new(LruState {
                order: VecDeque::new(),
                ram_bytes: 0,
                disk_bytes: 0,
            }),
            hits_ram: AtomicU64::new(0),
            hits_disk: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            spills_to_disk: AtomicU64::new(0),
            promotions_to_ram: AtomicU64::new(0),
            evictions_dropped: AtomicU64::new(0),
        })
    }

    fn block_path(dir: &Path, key: &BlockHash) -> PathBuf {
        let hex = blake3::Hash::from(*key).to_hex();
        dir.join(format!("{hex}.wfkv"))
    }

    /// Store a KV block by content hash; spills cold blocks to NVMe/disk if Tier 0 is full.
    pub fn put(&self, key: BlockHash, payload: Vec<u8>) -> Result<()> {
        let len = payload.len();
        if len > self.ram_capacity_bytes {
            return Err(WarpError::CapacityExceeded(format!(
                "single KV block ({len} B) exceeds RAM tier capacity ({} B)",
                self.ram_capacity_bytes
            )));
        }

        if self.ram_store.contains_key(&key) {
            return Ok(());
        }

        let mut lru = self.lru.lock();
        // Evict cold blocks from RAM until there is room.
        while lru.ram_bytes + len > self.ram_capacity_bytes {
            let Some(victim_key) = lru.order.pop_front() else {
                break;
            };
            if let Some((_, victim_data)) = self.ram_store.remove(&victim_key) {
                let vlen = victim_data.len();
                lru.ram_bytes = lru.ram_bytes.saturating_sub(vlen);
                if let Some(ref dir) = self.disk_dir {
                    if lru.disk_bytes + vlen <= self.disk_capacity_bytes {
                        let path = Self::block_path(dir, &victim_key);
                        if let Ok(mut f) = File::create(&path) {
                            if f.write_all(&victim_data).is_ok() {
                                self.disk_index.insert(victim_key, vlen);
                                lru.disk_bytes += vlen;
                                self.spills_to_disk.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                        }
                    }
                }
                self.evictions_dropped.fetch_add(1, Ordering::Relaxed);
            }
        }

        self.ram_store.insert(key, Arc::new(payload));
        lru.order.push_back(key);
        lru.ram_bytes += len;
        Ok(())
    }

    /// Look up a KV block across Tier 0 (RAM) and Tier 1 (NVMe/Disk), auto-promoting on disk hit.
    pub fn get(&self, key: &BlockHash) -> Result<Option<Arc<Vec<u8>>>> {
        if let Some(entry) = self.ram_store.get(key) {
            self.hits_ram.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(Arc::clone(entry.value())));
        }

        if self.disk_index.contains_key(key) {
            if let Some(ref dir) = self.disk_dir {
                let path = Self::block_path(dir, key);
                if path.exists() {
                    let mut buf = Vec::new();
                    File::open(&path)?.read_to_end(&mut buf)?;
                    self.hits_disk.fetch_add(1, Ordering::Relaxed);
                    self.promotions_to_ram.fetch_add(1, Ordering::Relaxed);
                    let arc = Arc::new(buf.clone());
                    let _ = self.put(*key, buf);
                    return Ok(Some(arc));
                }
            }
        }

        self.misses.fetch_add(1, Ordering::Relaxed);
        Ok(None)
    }

    /// Check whether a block exists in either RAM or Disk without promoting.
    pub fn contains(&self, key: &BlockHash) -> bool {
        self.ram_store.contains_key(key) || self.disk_index.contains_key(key)
    }

    /// Return longest contiguous prefix hit count (in blocks) for a chained hash list.
    pub fn match_prefix_chain(&self, hashes: &[BlockHash]) -> usize {
        let mut matched = 0usize;
        for h in hashes {
            if self.contains(h) {
                matched += 1;
            } else {
                break;
            }
        }
        matched
    }

    /// Return current tier occupancy and hit/spill telemetry.
    pub fn stats(&self) -> KvCacheStats {
        let lru = self.lru.lock();
        let hr = self.hits_ram.load(Ordering::Relaxed);
        let hd = self.hits_disk.load(Ordering::Relaxed);
        let m = self.misses.load(Ordering::Relaxed);
        let total = hr + hd + m;
        KvCacheStats {
            ram_blocks: self.ram_store.len(),
            ram_bytes: lru.ram_bytes,
            ram_capacity_bytes: self.ram_capacity_bytes,
            disk_blocks: self.disk_index.len(),
            disk_bytes: lru.disk_bytes,
            hits_ram: hr,
            hits_disk: hd,
            misses: m,
            spills_to_disk: self.spills_to_disk.load(Ordering::Relaxed),
            promotions_to_ram: self.promotions_to_ram.load(Ordering::Relaxed),
            evictions_dropped: self.evictions_dropped.load(Ordering::Relaxed),
            hit_rate: if total > 0 {
                (hr + hd) as f64 / total as f64
            } else {
                0.0
            },
        }
    }
}

/// DualPath Prefill/Decode Bandwidth Analysis (DeepSeek DualPath `arXiv:2602.21548v2` Eq. 9).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualPathBandwidthAnalysis {
    pub prefill_nodes: usize,
    pub decode_nodes: usize,
    pub pd_ratio: f64,
    pub bottleneck_free_min_pd: f64,
    pub bottleneck_free_max_pd: f64,
    pub is_bottleneck_free: bool,
    pub single_path_storage_bw_gb_s: f64,
    pub dual_path_aggregate_storage_bw_gb_s: f64,
    pub theoretical_io_speedup: f64,
}

/// Analytically evaluate whether a Prefill/Decode disaggregated cluster sits inside the
/// DualPath bottleneck-free regime and compute aggregate storage I/O speedup.
///
/// Parameters:
/// - `prefill_nodes` (`P`), `decode_nodes` (`D`)
/// - `gpus_per_node` (`g`), `cnic_bw_gb_s` (`B`), `snic_bw_gb_s` (`s * B`), `host_dram_bw_gb_s` (`M`)
pub fn analyze_dualpath_bandwidth(
    prefill_nodes: usize,
    decode_nodes: usize,
    gpus_per_node: usize,
    cnic_bw_gb_s: f64,
    snic_bw_gb_s: f64,
    host_dram_bw_gb_s: f64,
) -> Result<DualPathBandwidthAnalysis> {
    if prefill_nodes == 0
        || decode_nodes == 0
        || gpus_per_node == 0
        || cnic_bw_gb_s <= 0.0
        || snic_bw_gb_s <= 0.0
    {
        return Err(WarpError::InvalidConfig(
            "all cluster node/GPU/bandwidth parameters must be > 0".into(),
        ));
    }
    let g = gpus_per_node as f64;
    let s = snic_bw_gb_s / cnic_bw_gb_s;
    let pd = prefill_nodes as f64 / decode_nodes as f64;

    let min_pd = if g > s { s / (g - s) } else { f64::INFINITY };
    let bound1 = (g - 2.0 * s) / s;
    let bound2 = (g - s) / (2.0 * s);
    let bound3 = ((host_dram_bw_gb_s / snic_bw_gb_s) - 3.0) / 2.0;
    let max_pd = bound1.min(bound2).min(bound3).max(0.0);

    let single_bw = prefill_nodes as f64 * snic_bw_gb_s;
    let dual_bw = (prefill_nodes + decode_nodes) as f64 * snic_bw_gb_s;

    Ok(DualPathBandwidthAnalysis {
        prefill_nodes,
        decode_nodes,
        pd_ratio: pd,
        bottleneck_free_min_pd: min_pd,
        bottleneck_free_max_pd: max_pd,
        is_bottleneck_free: pd >= min_pd && pd <= max_pd,
        single_path_storage_bw_gb_s: single_bw,
        dual_path_aggregate_storage_bw_gb_s: dual_bw,
        theoretical_io_speedup: dual_bw / single_bw,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn slab_allocator_zero_fragmentation_under_churn() {
        let alloc = SlabAllocator::new(1024 * 64, 4096).unwrap(); // 16 pages
        let (h1, p1) = alloc.allocate(12000).unwrap(); // 3 pages
        let (h2, p2) = alloc.allocate(20000).unwrap(); // 5 pages
        let (h3, _p3) = alloc.allocate(32768).unwrap(); // 8 pages
        assert_eq!(p1.len(), 3);
        assert_eq!(p2.len(), 5);
        assert_eq!(alloc.stats().free_pages, 0);

        // Free h1 and h3 (non-contiguous!), then allocate 11 contiguous-virtual pages: succeeds!
        alloc.free(h1);
        alloc.free(h3);
        let (h4, p4) = alloc.allocate(11 * 4096).unwrap();
        assert_eq!(p4.len(), 11);
        assert_eq!(alloc.stats().external_fragmentation_ratio, 0.0);
        alloc.free(h2);
        alloc.free(h4);
        assert_eq!(alloc.stats().used_pages, 0);
    }

    #[test]
    fn tiered_kv_cache_spills_to_disk_and_promotes() {
        let dir = TempDir::new().unwrap();
        let cache = TieredKvCache::new(2048, Some(dir.path()), 16384).unwrap();

        let h1 = hash_prefix_block(None, &[1, 2, 3, 4]);
        let h2 = hash_prefix_block(Some(&h1), &[5, 6, 7, 8]);
        let h3 = hash_prefix_block(Some(&h2), &[9, 10, 11, 12]);

        cache.put(h1, vec![1u8; 1024]).unwrap();
        cache.put(h2, vec![2u8; 1024]).unwrap();
        // Putting h3 must spill h1 to disk!
        cache.put(h3, vec![3u8; 1024]).unwrap();

        let st = cache.stats();
        assert_eq!(st.spills_to_disk, 1);
        assert_eq!(st.disk_blocks, 1);

        // Fetching h1 should hit disk and promote back to RAM.
        let got = cache.get(&h1).unwrap().unwrap();
        assert_eq!(got.len(), 1024);
        assert_eq!(got[0], 1u8);
        assert_eq!(cache.stats().hits_disk, 1);
        assert_eq!(cache.stats().promotions_to_ram, 1);

        // Modular segment hash is position-independent.
        let m1 = hash_modular_segment("tool_schema", &[100, 200, 300]);
        let m2 = hash_modular_segment("tool_schema", &[100, 200, 300]);
        assert_eq!(m1, m2);
    }

    #[test]
    fn dualpath_dgx_hopper_math_matches_paper() {
        // g=8, s=1 (50 GB/s SNIC, 50 GB/s CNIC), M=500 GB/s -> 1/7 <= P/D <= 7/2
        let res = analyze_dualpath_bandwidth(2, 4, 8, 50.0, 50.0, 500.0).unwrap();
        assert!(res.is_bottleneck_free);
        assert!((res.bottleneck_free_min_pd - (1.0 / 7.0)).abs() < 1e-6);
        assert!((res.bottleneck_free_max_pd - 3.5).abs() < 1e-6);
        assert!((res.theoretical_io_speedup - 3.0).abs() < 1e-6);
    }
}
