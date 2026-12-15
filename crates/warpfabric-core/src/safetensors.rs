//! Module 1: Zero-Copy Parallel Safetensors Streamer & Validator.
//!
//! Solves cold-start model loading bottlenecks by parsing the official Hugging Face
//! `.safetensors` binary format directly via memory-mapped I/O (`mmap`) and streaming
//! selected tensors in parallel across CPU cores with optional prefix filtering
//! (skipping unused weights) and BLAKE3 integrity verification.

use crate::error::{Result, WarpError};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

/// Maximum allowed JSON header size (100 MiB) to guard against malformed/DoS files.
const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;

/// Metadata for a single tensor entry inside a `.safetensors` file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

impl TensorInfo {
    /// Exact byte length of this tensor payload.
    pub fn nbytes(&self) -> usize {
        self.data_offsets[1].saturating_sub(self.data_offsets[0])
    }

    /// Number of elements in the tensor.
    pub fn numel(&self) -> usize {
        if self.shape.is_empty() {
            1
        } else {
            self.shape.iter().product()
        }
    }

    /// Bytes per scalar element for standard Safetensors dtype codes.
    pub fn dtype_itemsize(dtype: &str) -> Option<usize> {
        match dtype {
            "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Some(1),
            "F16" | "BF16" | "I16" | "U16" => Some(2),
            "F32" | "I32" | "U32" => Some(4),
            "F64" | "I64" | "U64" => Some(8),
            _ => None,
        }
    }
}

/// Summary statistics returned from a parallel streaming load.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamLoadReport {
    pub tensors_loaded: usize,
    pub tensors_skipped: usize,
    pub bytes_loaded: usize,
    pub elapsed_ms: f64,
    pub throughput_gb_s: f64,
}

/// Zero-copy memory-mapped Safetensors reader.
pub struct SafetensorsMmap {
    mmap: Mmap,
    data_start: usize,
    tensors: BTreeMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
}

/// Ordered list of `(TensorInfo, aligned_byte_offset)` describing a contiguous tensor slab.
pub type TensorLayoutPlan = Vec<(TensorInfo, usize)>;

impl SafetensorsMmap {
    /// Open and strictly validate a `.safetensors` file with zero payload copying.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len() as usize;
        if file_len < 8 {
            return Err(WarpError::InvalidSafetensors(
                "file smaller than 8-byte header length prefix".into(),
            ));
        }

        // SAFETY: The file is opened read-only and all accesses are strictly bounds-checked.
        let mmap = unsafe { Mmap::map(&file)? };
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        if header_len == 0 || header_len > MAX_HEADER_BYTES || 8 + header_len > file_len {
            return Err(WarpError::InvalidSafetensors(format!(
                "invalid header length {header_len} for file of {file_len} bytes"
            )));
        }

        let header_bytes = &mmap[8..8 + header_len];
        let raw: BTreeMap<String, Value> = serde_json::from_slice(header_bytes)?;
        let data_start = 8 + header_len;
        let payload_len = file_len - data_start;

        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();

        for (key, val) in raw {
            if key == "__metadata__" {
                if let Some(obj) = val.as_object() {
                    for (mk, mv) in obj {
                        metadata.insert(
                            mk.clone(),
                            mv.as_str().unwrap_or(&mv.to_string()).to_string(),
                        );
                    }
                }
                continue;
            }

            let dtype = val
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| WarpError::InvalidSafetensors(format!("missing dtype for {key}")))?
                .to_string();

            let shape_val = val
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| WarpError::InvalidSafetensors(format!("missing shape for {key}")))?;
            let mut shape = Vec::with_capacity(shape_val.len());
            for dim in shape_val {
                let d = dim.as_u64().ok_or_else(|| {
                    WarpError::InvalidSafetensors(format!("non-integer shape dim in {key}"))
                })? as usize;
                shape.push(d);
            }

            let offsets_val = val
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    WarpError::InvalidSafetensors(format!("missing data_offsets for {key}"))
                })?;
            if offsets_val.len() != 2 {
                return Err(WarpError::InvalidSafetensors(format!(
                    "data_offsets must have length 2 for {key}"
                )));
            }
            let start = offsets_val[0].as_u64().ok_or_else(|| {
                WarpError::InvalidSafetensors(format!("invalid start offset for {key}"))
            })? as usize;
            let end = offsets_val[1].as_u64().ok_or_else(|| {
                WarpError::InvalidSafetensors(format!("invalid end offset for {key}"))
            })? as usize;

            if start > end || end > payload_len {
                return Err(WarpError::InvalidSafetensors(format!(
                    "out-of-bounds data_offsets [{start}, {end}] for {key} (payload={payload_len})"
                )));
            }

            let info = TensorInfo {
                name: key.clone(),
                dtype,
                shape,
                data_offsets: [start, end],
            };

            if let Some(itemsize) = TensorInfo::dtype_itemsize(&info.dtype) {
                let expected = info.numel().saturating_mul(itemsize);
                if expected != info.nbytes() {
                    return Err(WarpError::InvalidSafetensors(format!(
                        "size mismatch for {key}: shape*dtype={expected}, offsets={}",
                        info.nbytes()
                    )));
                }
            }

            tensors.insert(key, info);
        }

        Ok(Self {
            mmap,
            data_start,
            tensors,
            metadata,
        })
    }

    /// Return all tensor descriptors in deterministic key order.
    pub fn tensors(&self) -> Vec<TensorInfo> {
        self.tensors.values().cloned().collect()
    }

    /// Return file-level `__metadata__` map.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Total payload bytes across all tensors.
    pub fn total_payload_bytes(&self) -> usize {
        self.mmap.len().saturating_sub(self.data_start)
    }

    /// Zero-copy slice directly into the mapped tensor bytes.
    pub fn tensor_slice(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| WarpError::TensorNotFound(name.to_string()))?;
        let abs_start = self.data_start + info.data_offsets[0];
        let abs_end = self.data_start + info.data_offsets[1];
        Ok(&self.mmap[abs_start..abs_end])
    }

    /// Compute 64-byte aligned layout plan for streaming selected tensors into a destination buffer.
    pub fn plan_contiguous_layout(
        &self,
        include_prefixes: Option<&[String]>,
        skip_prefixes: &[String],
    ) -> (usize, usize, usize, TensorLayoutPlan) {
        let mut selected = Vec::new();
        let mut skipped = 0usize;

        for info in self.tensors.values() {
            let skip = skip_prefixes.iter().any(|p| info.name.starts_with(p));
            let include = match include_prefixes {
                Some(inc) if !inc.is_empty() => inc.iter().any(|p| info.name.starts_with(p)),
                _ => true,
            };
            if skip || !include {
                skipped += 1;
                continue;
            }
            selected.push(info.clone());
        }

        let mut plan: TensorLayoutPlan = Vec::with_capacity(selected.len());
        let mut cursor = 0usize;
        let mut bytes_loaded = 0usize;
        for info in selected {
            let aligned = (cursor + 63) & !63;
            let len = info.nbytes();
            bytes_loaded += len;
            plan.push((info, aligned));
            cursor = aligned + len;
        }
        (cursor, bytes_loaded, skipped, plan)
    }

    /// Copy planned tensors directly from `mmap` into a caller-provided destination slice in parallel
    /// (zero intermediate heap allocation, zero redundant copy!).
    pub fn stream_into_slice(
        &self,
        dst_buf: &mut [u8],
        plan: &[(TensorInfo, usize)],
        bytes_loaded: usize,
        tensors_skipped: usize,
    ) -> Result<StreamLoadReport> {
        let start = Instant::now();
        if !plan.is_empty() {
            let mut slices: Vec<(&TensorInfo, &mut [u8])> = Vec::with_capacity(plan.len());
            let mut rem = dst_buf;
            let mut prev_end = 0usize;
            for (info, dst_off) in plan {
                let pad = dst_off - prev_end;
                let (_, after_pad) = rem.split_at_mut(pad);
                let len = info.nbytes();
                let (dst, rest) = after_pad.split_at_mut(len);
                slices.push((info, dst));
                rem = rest;
                prev_end = dst_off + len;
            }

            let data_start = self.data_start;
            let mmap_ref = &self.mmap;
            slices.into_par_iter().for_each(|(info, dst)| {
                let src_start = data_start + info.data_offsets[0];
                let src_end = data_start + info.data_offsets[1];
                dst.copy_from_slice(&mmap_ref[src_start..src_end]);
            });
        }

        let elapsed_secs = start.elapsed().as_secs_f64();
        let gb = bytes_loaded as f64 / (1024.0 * 1024.0 * 1024.0);
        let throughput = if elapsed_secs > 0.0 {
            gb / elapsed_secs
        } else {
            0.0
        };

        Ok(StreamLoadReport {
            tensors_loaded: plan.len(),
            tensors_skipped,
            bytes_loaded,
            elapsed_ms: elapsed_secs * 1000.0,
            throughput_gb_s: throughput,
        })
    }

    /// Parallel multi-threaded streaming load into a single contiguous destination slab.
    ///
    /// Tensors matching `skip_prefixes` are skipped before any page faults occur—ideal
    /// for loading only active layers, skipping optimizer states, or sharded TP/PP slices.
    pub fn stream_into_contiguous_buffer(
        &self,
        include_prefixes: Option<&[String]>,
        skip_prefixes: &[String],
    ) -> Result<(Vec<u8>, TensorLayoutPlan, StreamLoadReport)> {
        let (total_len, bytes_loaded, skipped, plan) =
            self.plan_contiguous_layout(include_prefixes, skip_prefixes);
        let mut buffer = vec![0u8; total_len];
        let report = self.stream_into_slice(&mut buffer, &plan, bytes_loaded, skipped)?;
        Ok((buffer, plan, report))
    }

    /// Parallel BLAKE3 content fingerprint of the full tensor payload.
    pub fn blake3_fingerprint(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update_rayon(&self.mmap[self.data_start..]);
        hasher.finalize().to_hex().to_string()
    }
}

/// Write a standards-compliant Hugging Face `.safetensors` file.
pub fn write_safetensors<P: AsRef<Path>>(
    path: P,
    tensors: &[(&str, &str, &[usize], &[u8])],
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<usize> {
    let mut header_map = serde_json::Map::new();
    if let Some(meta) = metadata {
        let mut m = serde_json::Map::new();
        for (k, v) in meta {
            m.insert(k.clone(), Value::String(v.clone()));
        }
        header_map.insert("__metadata__".to_string(), Value::Object(m));
    }

    let mut offset = 0usize;
    for (name, dtype, shape, data) in tensors {
        let end = offset + data.len();
        let entry = serde_json::json!({
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, end],
        });
        header_map.insert((*name).to_string(), entry);
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    // Pad header with ASCII spaces to 8-byte alignment (matches HF safetensors spec).
    let rem = header_bytes.len() % 8;
    if rem != 0 {
        header_bytes.resize(header_bytes.len() + (8 - rem), b' ');
    }

    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
    let header_len = header_bytes.len() as u64;
    writer.write_all(&header_len.to_le_bytes())?;
    writer.write_all(&header_bytes)?;
    for (_, _, _, data) in tensors {
        writer.write_all(data)?;
    }
    writer.flush()?;
    Ok(8 + header_bytes.len() + offset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[test]
    fn roundtrip_write_mmap_and_parallel_stream() {
        let tmp = NamedTempFile::new().unwrap();
        let w1: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
        let w2: Vec<u8> = (0..8192).map(|i| ((i * 7) % 251) as u8).collect();
        let opt: Vec<u8> = vec![42u8; 2048];

        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());

        let total = write_safetensors(
            tmp.path(),
            &[
                ("layers.0.attn.q_proj", "BF16", &[32, 64], &w1),
                ("layers.1.mlp.down_proj", "F16", &[64, 64], &w2),
                ("optimizer.state.m", "F32", &[512], &opt),
            ],
            Some(&meta),
        )
        .unwrap();
        assert!(total > w1.len() + w2.len() + opt.len());

        let reader = SafetensorsMmap::open(tmp.path()).unwrap();
        assert_eq!(reader.tensors().len(), 3);
        assert_eq!(reader.metadata().get("format").unwrap(), "pt");
        assert_eq!(reader.tensor_slice("layers.0.attn.q_proj").unwrap(), &w1);

        let (buf, plan, report) = reader
            .stream_into_contiguous_buffer(None, &["optimizer.".to_string()])
            .unwrap();
        assert_eq!(report.tensors_loaded, 2);
        assert_eq!(report.tensors_skipped, 1);
        assert_eq!(report.bytes_loaded, w1.len() + w2.len());
        assert_eq!(plan.len(), 2);

        let (_, off0) = &plan[0];
        let (_, off1) = &plan[1];
        assert_eq!(&buf[*off0..*off0 + w1.len()], &w1);
        assert_eq!(&buf[*off1..*off1 + w2.len()], &w2);
        assert_eq!(reader.blake3_fingerprint().len(), 64);
    }
}
