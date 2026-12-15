//! Module 3: Zero-Copy GIL-Free Parallel Rust DataLoader, Fast Parallel Tokenizer
//! & First-Fit Sequence Packer.
//!
//! Eliminates Python `multiprocessing` fork/CoW RAM blowup, pickle IPC overhead,
//! and padding waste in LLM pre-training, SFT, and multimodal pipelines.

use crate::error::{Result, WarpError};
use crossbeam_channel::{bounded, Receiver};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::thread;

/// Deterministic xorshift64* PRNG for reproducible epoch shuffling without external RNG bloat.
#[inline]
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Deterministic Fisher-Yates shuffle over indices `[0..n)` given `(seed, epoch)`.
pub fn deterministic_permutation(n: usize, seed: u64, epoch: u64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let mut state = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(epoch.wrapping_add(1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        | 1;
    for i in (1..n).rev() {
        let j = (next_u64(&mut state) as usize) % (i + 1);
        idx.swap(i, j);
    }
    idx
}

/// Zero-copy memory-mapped fixed-record binary shard reader (e.g., pre-tokenized `u32` chunks,
/// fixed-size embedding/image frames, or audio spectrograms).
pub struct BinaryShardDataset {
    mmap: Arc<Mmap>,
    record_bytes: usize,
    num_records: usize,
}

impl BinaryShardDataset {
    /// Open a binary shard file containing contiguous fixed-length `record_bytes` records.
    pub fn open<P: AsRef<Path>>(path: P, record_bytes: usize) -> Result<Self> {
        if record_bytes == 0 {
            return Err(WarpError::InvalidConfig("record_bytes must be > 0".into()));
        }
        let file = File::open(path)?;
        // SAFETY: Read-only mapping; slice accesses are strictly bounds-checked.
        let mmap = unsafe { Mmap::map(&file)? };
        let num_records = mmap.len() / record_bytes;
        Ok(Self {
            mmap: Arc::new(mmap),
            record_bytes,
            num_records,
        })
    }

    pub fn len(&self) -> usize {
        self.num_records
    }

    pub fn is_empty(&self) -> bool {
        self.num_records == 0
    }

    pub fn record_bytes(&self) -> usize {
        self.record_bytes
    }

    /// Spawn a background asynchronous prefetch iterator backed by a lock-free bounded channel
    /// and a Rayon worker pool that gathers shuffled mini-batches directly into contiguous buffers.
    pub fn stream_batches(
        &self,
        batch_size: usize,
        prefetch_batches: usize,
        shuffle: bool,
        seed: u64,
        epoch: u64,
        drop_last: bool,
    ) -> Result<PrefetchBatchStream> {
        if batch_size == 0 {
            return Err(WarpError::InvalidConfig("batch_size must be > 0".into()));
        }
        let n = self.num_records;
        let order = if shuffle {
            deterministic_permutation(n, seed, epoch)
        } else {
            (0..n).collect()
        };

        let mut batches: Vec<Vec<usize>> = order
            .chunks(batch_size)
            .filter(|c| !drop_last || c.len() == batch_size)
            .map(|c| c.to_vec())
            .collect();

        let (tx, rx) = bounded::<(usize, Vec<u8>)>(prefetch_batches.max(1));
        let mmap = Arc::clone(&self.mmap);
        let rec_bytes = self.record_bytes;

        let handle = thread::spawn(move || {
            for batch_indices in batches.drain(..) {
                let count = batch_indices.len();
                let mut out = vec![0u8; count * rec_bytes];
                // Parallel gather into contiguous batch buffer.
                out.par_chunks_exact_mut(rec_bytes)
                    .zip(batch_indices.par_iter())
                    .for_each(|(dst, &rec_idx)| {
                        let start = rec_idx * rec_bytes;
                        dst.copy_from_slice(&mmap[start..start + rec_bytes]);
                    });
                if tx.send((count, out)).is_err() {
                    break;
                }
            }
        });

        Ok(PrefetchBatchStream {
            rx,
            _worker: Some(handle),
        })
    }
}

/// Iterator yielding `(actual_batch_size, contiguous_bytes)` from the lock-free prefetch ring.
pub struct PrefetchBatchStream {
    rx: Receiver<(usize, Vec<u8>)>,
    _worker: Option<thread::JoinHandle<()>>,
}

impl Iterator for PrefetchBatchStream {
    type Item = (usize, Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        self.rx.recv().ok()
    }
}

/// Result of First-Fit Decreasing sequence packing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackedBatchResult {
    /// Packed fixed-length token sequences (padded with `pad_token_id` up to `max_seq_len`).
    pub packed_sequences: Vec<Vec<u32>>,
    /// Per-pack segment boundaries `(start, len)` for FlashAttention varlen / cu_seqlens!
    pub segment_lengths: Vec<Vec<usize>>,
    pub input_sequences: usize,
    pub output_packs: usize,
    pub total_real_tokens: usize,
    pub total_padded_slots: usize,
    /// Packing efficiency (1.0 = zero wasted padding FLOPS).
    pub utilization: f64,
    /// Equivalent FLOPS savings vs. naive pad-every-sequence-to-max-length batching.
    pub naive_padding_reduction_factor: f64,
}

/// First-Fit Decreasing (FFD) Sequence Packer for zero-waste LLM pre-training, SFT & RL batches.
///
/// Packs variable-length token sequences into `max_seq_len` bins and emits exact segment lengths
/// so FlashAttention varlen (`cu_seqlens`) computes zero cross-document attention without padding waste.
pub fn pack_sequences(
    sequences: &[Vec<u32>],
    max_seq_len: usize,
    pad_token_id: u32,
) -> Result<PackedBatchResult> {
    if max_seq_len == 0 {
        return Err(WarpError::InvalidConfig("max_seq_len must be > 0".into()));
    }
    if sequences.is_empty() {
        return Ok(PackedBatchResult {
            packed_sequences: Vec::new(),
            segment_lengths: Vec::new(),
            input_sequences: 0,
            output_packs: 0,
            total_real_tokens: 0,
            total_padded_slots: 0,
            utilization: 1.0,
            naive_padding_reduction_factor: 1.0,
        });
    }

    let mut indexed: Vec<(usize, usize)> = sequences
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s.len().min(max_seq_len)))
        .collect();
    // Sort descending by length (FFD heuristic guarantees near-optimal bin count).
    indexed.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));

    let mut bins: Vec<Vec<u32>> = Vec::new();
    let mut segs: Vec<Vec<usize>> = Vec::new();
    let mut remaining: Vec<usize> = Vec::new();
    let mut total_real = 0usize;

    for (orig_idx, eff_len) in indexed {
        if eff_len == 0 {
            continue;
        }
        total_real += eff_len;
        let slice = &sequences[orig_idx][..eff_len];

        let mut placed = false;
        for b in 0..bins.len() {
            if remaining[b] >= eff_len {
                bins[b].extend_from_slice(slice);
                segs[b].push(eff_len);
                remaining[b] -= eff_len;
                placed = true;
                break;
            }
        }
        if !placed {
            let mut v = Vec::with_capacity(max_seq_len);
            v.extend_from_slice(slice);
            bins.push(v);
            segs.push(vec![eff_len]);
            remaining.push(max_seq_len - eff_len);
        }
    }

    for bin in &mut bins {
        if bin.len() < max_seq_len {
            bin.resize(max_seq_len, pad_token_id);
        }
    }

    let output_packs = bins.len();
    let total_slots = output_packs * max_seq_len;
    let utilization = if total_slots > 0 {
        total_real as f64 / total_slots as f64
    } else {
        1.0
    };
    let naive_slots = sequences.len() * max_seq_len;
    let reduction = if total_slots > 0 {
        naive_slots as f64 / total_slots as f64
    } else {
        1.0
    };

    Ok(PackedBatchResult {
        packed_sequences: bins,
        segment_lengths: segs,
        input_sequences: sequences.len(),
        output_packs,
        total_real_tokens: total_real,
        total_padded_slots: total_slots,
        utilization,
        naive_padding_reduction_factor: reduction,
    })
}

/// Fast multi-threaded Rust Byte-Level + Vocabulary Pre-Tokenizer (zero Python GIL!).
///
/// Uses longest-match-first vocabulary lookup over UTF-8 byte streams with automatic
/// byte-level fallback (`0..255`), guaranteeing 100% lossless round-trip encoding/decoding
/// across arbitrary text, code, and Unicode at multi-core native Rust speed.
pub struct WarpTokenizer {
    vocab: HashMap<Vec<u8>, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    max_token_len: usize,
}

impl WarpTokenizer {
    /// Build a lossless byte-level tokenizer seeded with 256 base byte tokens plus optional
    /// multi-byte subword tokens (e.g., BPE merges or frequent code/English words).
    pub fn new(extra_tokens: &[String]) -> Self {
        let mut vocab = HashMap::with_capacity(256 + extra_tokens.len());
        let mut id_to_bytes = Vec::with_capacity(256 + extra_tokens.len());
        for b in 0u8..=255 {
            let v = vec![b];
            vocab.insert(v.clone(), b as u32);
            id_to_bytes.push(v);
        }
        let mut max_token_len = 1usize;
        for tok in extra_tokens {
            let bytes = tok.as_bytes().to_vec();
            if bytes.len() > 1 && !vocab.contains_key(&bytes) {
                let id = id_to_bytes.len() as u32;
                max_token_len = max_token_len.max(bytes.len());
                vocab.insert(bytes.clone(), id);
                id_to_bytes.push(bytes);
            }
        }
        Self {
            vocab,
            id_to_bytes,
            max_token_len,
        }
    }

    /// Create a default tokenizer pre-seeded with common English + code subwords for immediate use.
    pub fn default_english_code() -> Self {
        let common: Vec<String> = [
            " the", " and", " to", " of", " in", " is", " for", " that", " with", " on", "fn ",
            "def ", "class ", "return ", "import ", "async ", "await ", "pub ", "let ", "struct ",
            "impl ", "self", "true", "false", "None", "null", "->", "::", "==", "!=", "  ", "    ",
            "\n\n", "ing", "tion", "ment", "able", "http://", "https://", "tensor", "model",
            "cache", "token", "batch", "layer", "weight", "kernel", "memory", "async",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        Self::new(&common)
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    /// Encode a single string losslessly into token IDs.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 2 + 1);
        let mut i = 0usize;
        while i < bytes.len() {
            let max_end = (i + self.max_token_len).min(bytes.len());
            let mut matched = false;
            for end in (i + 2..=max_end).rev() {
                if let Some(&id) = self.vocab.get(&bytes[i..end]) {
                    out.push(id);
                    i = end;
                    matched = true;
                    break;
                }
            }
            if !matched {
                out.push(bytes[i] as u32);
                i += 1;
            }
        }
        out
    }

    /// Parallel multi-core batch encoding across all CPU cores (zero GIL!).
    pub fn encode_batch_parallel(&self, texts: &[String]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode(t)).collect()
    }

    /// Losslessly decode token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            if let Some(tok) = self.id_to_bytes.get(id as usize) {
                bytes.extend_from_slice(tok);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn binary_shard_prefetch_dataloader_works() {
        let mut tmp = NamedTempFile::new().unwrap();
        let rec_bytes = 64usize;
        for r in 0u8..100 {
            tmp.write_all(&vec![r; rec_bytes]).unwrap();
        }
        tmp.flush().unwrap();

        let ds = BinaryShardDataset::open(tmp.path(), rec_bytes).unwrap();
        assert_eq!(ds.len(), 100);

        let stream = ds.stream_batches(16, 4, true, 42, 0, false).unwrap();
        let mut total_recs = 0usize;
        let mut seen = [false; 100];
        for (cnt, buf) in stream {
            assert_eq!(buf.len(), cnt * rec_bytes);
            for i in 0..cnt {
                let id = buf[i * rec_bytes] as usize;
                assert!(!seen[id], "duplicate record {id}");
                seen[id] = true;
            }
            total_recs += cnt;
        }
        assert_eq!(total_recs, 100);
    }

    #[test]
    fn ffd_sequence_packing_eliminates_padding_waste() {
        let seqs = vec![
            vec![1; 500],
            vec![2; 450],
            vec![3; 300],
            vec![4; 524],
            vec![5; 270],
        ];
        let packed = pack_sequences(&seqs, 1024, 0).unwrap();
        assert_eq!(packed.output_packs, 2);
        assert!(packed.utilization > 0.99);
        assert!(packed.naive_padding_reduction_factor >= 2.5);
    }

    #[test]
    fn tokenizer_lossless_roundtrip_parallel() {
        let tok = WarpTokenizer::default_english_code();
        let inputs = vec![
            "fn main() -> Result<()> { return true; }".to_string(),
            "The model cache tensor kernel runs async in memory! 🚀".to_string(),
        ];
        let encoded = tok.encode_batch_parallel(&inputs);
        for (orig, ids) in inputs.iter().zip(encoded.iter()) {
            assert_eq!(&tok.decode(ids), orig);
            assert!(ids.len() < orig.len());
        }
    }
}
