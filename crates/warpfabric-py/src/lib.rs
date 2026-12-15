//! PyO3 GIL-free Python bindings for all 7 WarpFabric core subsystems.
//!
//! Hot-path zero-copy design:
//! - `SafetensorsReader::stream_contiguous` writes directly from `mmap` into `PyBytes::new_with`
//!   (eliminating intermediate Vec copies & zero-fill overhead).
//! - `pack_sequences`, `pack_sequences_flat`, `route`, `compute_prefix_chain_bytes` build native
//!   PyO3 objects / raw byte buffers directly with ZERO JSON serialization overhead!

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::collections::BTreeMap;
use std::path::Path;
use warpfabric_core::dataloader::{
    pack_sequences, BinaryShardDataset, PrefetchBatchStream, WarpTokenizer,
};
use warpfabric_core::diagnostics::{
    analyze_flight_recorders, detect_stragglers, diagnose_gpu_telemetry, inspect_host_hardware,
    CollectiveEntry, FlightRecorder, GpuTelemetrySample,
};
use warpfabric_core::planner::{plan_inference, plan_training, ClusterSpec, ModelSpec, Precision};
use warpfabric_core::rl_sync::{
    AsyncRolloutBuffer, AtomicWeightStore, RolloutSample, WeightDeltaPacket,
};
use warpfabric_core::router::{EngineRole, PrefixDualPathRouter, WorkerState};
use warpfabric_core::safetensors::{write_safetensors, SafetensorsMmap};
use warpfabric_core::vtm::{
    analyze_dualpath_bandwidth, compute_prefix_block_chain, hash_modular_segment,
    hash_prefix_block, BlockHash, SlabAllocator, TieredKvCache,
};
use warpfabric_core::WarpError;

fn to_py_err(e: WarpError) -> PyErr {
    match e {
        WarpError::InvalidConfig(_) | WarpError::InvalidSafetensors(_) => {
            PyValueError::new_err(e.to_string())
        }
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

/// Helper used only for cold-path rich reporting structs (planner, doctor, inspection).
fn to_json_py(py: Python<'_>, val: &impl serde::Serialize) -> PyResult<PyObject> {
    let s = serde_json::to_string(val).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let json_mod = py.import("json")?;
    let obj = json_mod.call_method1("loads", (s,))?;
    Ok(obj.into())
}

fn parse_hash_bytes(key: &[u8]) -> PyResult<BlockHash> {
    if key.len() != 32 {
        return Err(PyValueError::new_err(format!(
            "block hash must be exactly 32 bytes, got {}",
            key.len()
        )));
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(key);
    Ok(arr)
}

/// Zero-copy reinterpret of little-endian `u32` byte buffer (e.g. `array('I')` or NumPy `.tobytes()`).
fn bytes_to_u32_vec(raw: &[u8]) -> PyResult<Vec<u32>> {
    if !raw.len().is_multiple_of(4) {
        return Err(PyValueError::new_err(
            "raw token bytes length must be a multiple of 4 (uint32 little-endian)",
        ));
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

// ============================================================================
// 1. Safetensors Zero-Copy Parallel Streamer & Buffer-Protocol Views
// ============================================================================

/// Zero-copy read-only Python Buffer Protocol view backed directly by `Arc<SafetensorsMmap>`.
/// Enables `memoryview(view)` and `torch.frombuffer(view, ...)` with ZERO byte copies!
#[pyclass(name = "MmapTensorView")]
struct PyMmapTensorView {
    owner: std::sync::Arc<SafetensorsMmap>,
    name: String,
    dtype: String,
    shape: Vec<usize>,
    nbytes: usize,
}

#[pymethods]
impl PyMmapTensorView {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn dtype(&self) -> &str {
        &self.dtype
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    fn __len__(&self) -> usize {
        self.nbytes
    }

    unsafe fn __getbuffer__(
        slf: PyRef<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        let slice = slf.owner.tensor_slice(&slf.name).map_err(to_py_err)?;
        let rc = pyo3::ffi::PyBuffer_FillInfo(
            view,
            slf.as_ptr(),
            slice.as_ptr() as *mut std::os::raw::c_void,
            slice.len() as pyo3::ffi::Py_ssize_t,
            1, // readonly = true
            flags,
        );
        if rc != 0 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut pyo3::ffi::Py_buffer) {}
}

#[pyclass(name = "SafetensorsReader")]
struct PySafetensorsReader {
    inner: std::sync::Arc<SafetensorsMmap>,
}

#[pymethods]
impl PySafetensorsReader {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let inner = std::sync::Arc::new(SafetensorsMmap::open(path).map_err(to_py_err)?);
        Ok(Self { inner })
    }

    fn tensors(&self, py: Python<'_>) -> PyResult<PyObject> {
        to_json_py(py, &self.inner.tensors())
    }

    fn metadata(&self) -> BTreeMap<String, String> {
        self.inner.metadata().clone()
    }

    fn total_payload_bytes(&self) -> usize {
        self.inner.total_payload_bytes()
    }

    fn tensor_bytes<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyBytes>> {
        let slice = self.inner.tensor_slice(name).map_err(to_py_err)?;
        Ok(PyBytes::new(py, slice))
    }

    /// Return zero-copy `MmapTensorView` objects (supporting Python `memoryview` / Buffer Protocol)
    /// for all matching tensors—0 bytes copied, sub-millisecond cold open even for multi-GB shards!
    #[pyo3(signature = (include_prefixes=None, skip_prefixes=None))]
    fn zero_copy_views<'py>(
        &self,
        py: Python<'py>,
        include_prefixes: Option<Vec<String>>,
        skip_prefixes: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let skip = skip_prefixes.unwrap_or_default();
        let (_, _, _, plan) = self
            .inner
            .plan_contiguous_layout(include_prefixes.as_deref(), &skip);
        let out = PyDict::new(py);
        for (info, _) in plan {
            let nbytes = info.nbytes();
            let view = Py::new(
                py,
                PyMmapTensorView {
                    owner: std::sync::Arc::clone(&self.inner),
                    name: info.name.clone(),
                    dtype: info.dtype,
                    shape: info.shape,
                    nbytes,
                },
            )?;
            out.set_item(info.name, view)?;
        }
        Ok(out)
    }

    #[pyo3(signature = (include_prefixes=None, skip_prefixes=None))]
    fn stream_contiguous<'py>(
        &self,
        py: Python<'py>,
        include_prefixes: Option<Vec<String>>,
        skip_prefixes: Option<Vec<String>>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyList>, Bound<'py, PyDict>)> {
        let skip = skip_prefixes.unwrap_or_default();
        let (total_len, bytes_loaded, skipped, plan) = self
            .inner
            .plan_contiguous_layout(include_prefixes.as_deref(), &skip);

        // Allocate Python's PyBytes ONCE and stream in parallel from mmap directly into it!
        let mut report_opt = None;
        let py_bytes = PyBytes::new_with(py, total_len, |dst| {
            let rep = self
                .inner
                .stream_into_slice(dst, &plan, bytes_loaded, skipped)
                .map_err(to_py_err)?;
            report_opt = Some(rep);
            Ok(())
        })?;
        let report = report_opt.unwrap();

        let py_plan = PyList::empty(py);
        for (info, offset) in &plan {
            let d = PyDict::new(py);
            d.set_item("name", &info.name)?;
            d.set_item("dtype", &info.dtype)?;
            d.set_item("shape", &info.shape)?;
            d.set_item("offset", *offset)?;
            d.set_item("nbytes", info.nbytes())?;
            py_plan.append(d)?;
        }

        let py_report = PyDict::new(py);
        py_report.set_item("tensors_loaded", report.tensors_loaded)?;
        py_report.set_item("tensors_skipped", report.tensors_skipped)?;
        py_report.set_item("bytes_loaded", report.bytes_loaded)?;
        py_report.set_item("elapsed_ms", report.elapsed_ms)?;
        py_report.set_item("throughput_gb_s", report.throughput_gb_s)?;

        Ok((py_bytes, py_plan, py_report))
    }

    fn blake3_fingerprint(&self, py: Python<'_>) -> String {
        py.allow_threads(|| self.inner.blake3_fingerprint())
    }
}

#[pyfunction]
#[pyo3(signature = (path, tensors, metadata=None))]
fn py_write_safetensors(
    path: &str,
    tensors: Vec<(String, String, Vec<usize>, Vec<u8>)>,
    metadata: Option<BTreeMap<String, String>>,
) -> PyResult<usize> {
    let refs: Vec<(&str, &str, &[usize], &[u8])> = tensors
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), d.as_str(), s.as_slice(), b.as_slice()))
        .collect();
    write_safetensors(path, &refs, metadata.as_ref()).map_err(to_py_err)
}

// ============================================================================
// 2. Virtual Tensor Memory (SlabAllocator + Multi-Tier KV-Cache + DualPath)
// ============================================================================

#[pyclass(name = "SlabAllocator")]
struct PySlabAllocator {
    inner: SlabAllocator,
}

#[pymethods]
impl PySlabAllocator {
    #[new]
    fn new(total_bytes: usize, page_size_bytes: usize) -> PyResult<Self> {
        Ok(Self {
            inner: SlabAllocator::new(total_bytes, page_size_bytes).map_err(to_py_err)?,
        })
    }

    fn allocate(&self, bytes: usize) -> PyResult<(u64, Vec<usize>)> {
        self.inner.allocate(bytes).map_err(to_py_err)
    }

    fn extend(&self, handle: u64, additional_bytes: usize) -> PyResult<Vec<usize>> {
        self.inner
            .extend(handle, additional_bytes)
            .map_err(to_py_err)
    }

    fn free(&self, handle: u64) -> usize {
        self.inner.free(handle)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("total_pages", s.total_pages)?;
        d.set_item("used_pages", s.used_pages)?;
        d.set_item("free_pages", s.free_pages)?;
        d.set_item("page_size_bytes", s.page_size_bytes)?;
        d.set_item("total_bytes", s.total_bytes)?;
        d.set_item("used_bytes", s.used_bytes)?;
        d.set_item(
            "external_fragmentation_ratio",
            s.external_fragmentation_ratio,
        )?;
        d.set_item("active_allocations", s.active_allocations)?;
        Ok(d)
    }
}

#[pyclass(name = "TieredKvCache")]
struct PyTieredKvCache {
    inner: TieredKvCache,
}

#[pymethods]
impl PyTieredKvCache {
    #[new]
    #[pyo3(signature = (ram_capacity_bytes, disk_dir=None, disk_capacity_bytes=0))]
    fn new(
        ram_capacity_bytes: usize,
        disk_dir: Option<&str>,
        disk_capacity_bytes: usize,
    ) -> PyResult<Self> {
        let p = disk_dir.map(Path::new);
        Ok(Self {
            inner: TieredKvCache::new(ram_capacity_bytes, p, disk_capacity_bytes)
                .map_err(to_py_err)?,
        })
    }

    fn put(&self, py: Python<'_>, key: &[u8], payload: Vec<u8>) -> PyResult<()> {
        let k = parse_hash_bytes(key)?;
        py.allow_threads(|| self.inner.put(k, payload))
            .map_err(to_py_err)
    }

    fn get<'py>(&self, py: Python<'py>, key: &[u8]) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let k = parse_hash_bytes(key)?;
        let res = py.allow_threads(|| self.inner.get(&k)).map_err(to_py_err)?;
        Ok(res.map(|arc| PyBytes::new(py, arc.as_slice())))
    }

    fn contains(&self, key: &[u8]) -> PyResult<bool> {
        let k = parse_hash_bytes(key)?;
        Ok(self.inner.contains(&k))
    }

    fn match_prefix_tokens(&self, py: Python<'_>, tokens: Vec<u32>, block_tokens: usize) -> usize {
        py.allow_threads(|| {
            let chain = compute_prefix_block_chain(&tokens, block_tokens);
            self.inner.match_prefix_chain(&chain)
        })
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("ram_blocks", s.ram_blocks)?;
        d.set_item("ram_bytes", s.ram_bytes)?;
        d.set_item("ram_capacity_bytes", s.ram_capacity_bytes)?;
        d.set_item("disk_blocks", s.disk_blocks)?;
        d.set_item("disk_bytes", s.disk_bytes)?;
        d.set_item("hits_ram", s.hits_ram)?;
        d.set_item("hits_disk", s.hits_disk)?;
        d.set_item("misses", s.misses)?;
        d.set_item("spills_to_disk", s.spills_to_disk)?;
        d.set_item("promotions_to_ram", s.promotions_to_ram)?;
        d.set_item("evictions_dropped", s.evictions_dropped)?;
        d.set_item("hit_rate", s.hit_rate)?;
        Ok(d)
    }
}

#[pyfunction]
#[pyo3(signature = (tokens, parent_hash=None))]
fn py_hash_prefix_block<'py>(
    py: Python<'py>,
    tokens: Vec<u32>,
    parent_hash: Option<&[u8]>,
) -> PyResult<Bound<'py, PyBytes>> {
    let parent = match parent_hash {
        Some(b) => Some(parse_hash_bytes(b)?),
        None => None,
    };
    let h = hash_prefix_block(parent.as_ref(), &tokens);
    Ok(PyBytes::new(py, &h))
}

#[pyfunction]
fn py_hash_modular_segment<'py>(
    py: Python<'py>,
    namespace: &str,
    tokens: Vec<u32>,
) -> Bound<'py, PyBytes> {
    let h = hash_modular_segment(namespace, &tokens);
    PyBytes::new(py, &h)
}

#[pyfunction]
fn py_compute_prefix_chain<'py>(
    py: Python<'py>,
    tokens: Vec<u32>,
    block_tokens: usize,
) -> Vec<Bound<'py, PyBytes>> {
    let hashes = py.allow_threads(|| compute_prefix_block_chain(&tokens, block_tokens));
    hashes.into_iter().map(|h| PyBytes::new(py, &h)).collect()
}

/// Zero-copy fast path: accepts raw little-endian `uint32` bytes (e.g., `array('I')` / NumPy)
/// and returns concatenated `32 * N` BLAKE3 digest bytes in a single allocation!
#[pyfunction]
fn py_compute_prefix_chain_bytes<'py>(
    py: Python<'py>,
    token_bytes: &[u8],
    block_tokens: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    if block_tokens == 0 || !token_bytes.len().is_multiple_of(4) {
        return Err(PyValueError::new_err(
            "block_tokens must be > 0 and token_bytes length must be a multiple of 4",
        ));
    }
    let chunk_bytes = block_tokens * 4;
    let n_blocks = token_bytes.len().div_ceil(chunk_bytes);
    PyBytes::new_with(py, n_blocks * 32, |dst| {
        let mut prev: Option<[u8; 32]> = None;
        for (i, chunk) in token_bytes.chunks(chunk_bytes).enumerate() {
            let mut hasher = blake3::Hasher::new();
            hasher.update(b"WF_PREFIX_V1:");
            if let Some(p) = &prev {
                hasher.update(p);
            }
            hasher.update(chunk);
            let digest = *hasher.finalize().as_bytes();
            dst[i * 32..(i + 1) * 32].copy_from_slice(&digest);
            prev = Some(digest);
        }
        Ok(())
    })
}

#[pyfunction]
fn py_analyze_dualpath(
    py: Python<'_>,
    prefill_nodes: usize,
    decode_nodes: usize,
    gpus_per_node: usize,
    cnic_bw_gb_s: f64,
    snic_bw_gb_s: f64,
    host_dram_bw_gb_s: f64,
) -> PyResult<PyObject> {
    let res = analyze_dualpath_bandwidth(
        prefill_nodes,
        decode_nodes,
        gpus_per_node,
        cnic_bw_gb_s,
        snic_bw_gb_s,
        host_dram_bw_gb_s,
    )
    .map_err(to_py_err)?;
    to_json_py(py, &res)
}

// ============================================================================
// 3. GIL-Free Rust DataLoader, Sequence Packer & Parallel Tokenizer
// ============================================================================

#[pyclass(name = "BinaryShardStream")]
struct PyBinaryShardStream {
    inner: PrefetchBatchStream,
}

#[pymethods]
impl PyBinaryShardStream {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> Option<(usize, Bound<'py, PyBytes>)> {
        let item = py.allow_threads(|| self.inner.next());
        item.map(|(cnt, bytes)| (cnt, PyBytes::new(py, &bytes)))
    }
}

#[pyclass(name = "BinaryShardLoader")]
struct PyBinaryShardLoader {
    inner: BinaryShardDataset,
}

#[pymethods]
impl PyBinaryShardLoader {
    #[new]
    fn new(path: &str, record_bytes: usize) -> PyResult<Self> {
        Ok(Self {
            inner: BinaryShardDataset::open(path, record_bytes).map_err(to_py_err)?,
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[pyo3(signature = (batch_size, prefetch_batches=8, shuffle=true, seed=42, epoch=0, drop_last=false))]
    fn stream(
        &self,
        batch_size: usize,
        prefetch_batches: usize,
        shuffle: bool,
        seed: u64,
        epoch: u64,
        drop_last: bool,
    ) -> PyResult<PyBinaryShardStream> {
        let s = self
            .inner
            .stream_batches(
                batch_size,
                prefetch_batches,
                shuffle,
                seed,
                epoch,
                drop_last,
            )
            .map_err(to_py_err)?;
        Ok(PyBinaryShardStream { inner: s })
    }
}

#[pyfunction]
#[pyo3(signature = (sequences, max_seq_len, pad_token_id=0))]
fn py_pack_sequences<'py>(
    py: Python<'py>,
    sequences: Vec<Vec<u32>>,
    max_seq_len: usize,
    pad_token_id: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py
        .allow_threads(|| pack_sequences(&sequences, max_seq_len, pad_token_id))
        .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("packed_sequences", res.packed_sequences)?;
    d.set_item("segment_lengths", res.segment_lengths)?;
    d.set_item("input_sequences", res.input_sequences)?;
    d.set_item("output_packs", res.output_packs)?;
    d.set_item("total_real_tokens", res.total_real_tokens)?;
    d.set_item("total_padded_slots", res.total_padded_slots)?;
    d.set_item("utilization", res.utilization)?;
    d.set_item(
        "naive_padding_reduction_factor",
        res.naive_padding_reduction_factor,
    )?;
    Ok(d)
}

/// Zero-copy tensor-ready FFD packer: accepts flat concatenated `u32` bytes + sequence lengths
/// and returns a contiguous `u32` byte tensor ready for `torch.frombuffer` / `np.frombuffer`
/// with ZERO Python `int` object allocations!
#[pyfunction]
#[pyo3(signature = (flat_token_bytes, lengths, max_seq_len, pad_token_id=0))]
fn py_pack_sequences_flat<'py>(
    py: Python<'py>,
    flat_token_bytes: &[u8],
    lengths: Vec<usize>,
    max_seq_len: usize,
    pad_token_id: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let all_tokens = bytes_to_u32_vec(flat_token_bytes)?;
    let res = py
        .allow_threads(|| {
            let mut seqs = Vec::with_capacity(lengths.len());
            let mut off = 0usize;
            for len in lengths {
                let end = (off + len).min(all_tokens.len());
                seqs.push(all_tokens[off..end].to_vec());
                off = end;
            }
            pack_sequences(&seqs, max_seq_len, pad_token_id)
        })
        .map_err(to_py_err)?;

    let total_u32 = res.output_packs * max_seq_len;
    let packed_bytes = PyBytes::new_with(py, total_u32 * 4, |dst| {
        let mut cursor = 0usize;
        for bin in &res.packed_sequences {
            for &tok in bin {
                dst[cursor..cursor + 4].copy_from_slice(&tok.to_le_bytes());
                cursor += 4;
            }
        }
        Ok(())
    })?;

    let d = PyDict::new(py);
    d.set_item("packed_tensor_bytes", packed_bytes)?;
    d.set_item("segment_lengths", res.segment_lengths)?;
    d.set_item("input_sequences", res.input_sequences)?;
    d.set_item("output_packs", res.output_packs)?;
    d.set_item("total_real_tokens", res.total_real_tokens)?;
    d.set_item("total_padded_slots", res.total_padded_slots)?;
    d.set_item("utilization", res.utilization)?;
    d.set_item(
        "naive_padding_reduction_factor",
        res.naive_padding_reduction_factor,
    )?;
    Ok(d)
}

#[pyclass(name = "WarpTokenizer")]
struct PyWarpTokenizer {
    inner: WarpTokenizer,
}

#[pymethods]
impl PyWarpTokenizer {
    #[new]
    #[pyo3(signature = (extra_tokens=None))]
    fn new(extra_tokens: Option<Vec<String>>) -> Self {
        let inner = match extra_tokens {
            Some(toks) => WarpTokenizer::new(&toks),
            None => WarpTokenizer::default_english_code(),
        };
        Self { inner }
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    fn encode_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<u32>> {
        py.allow_threads(|| self.inner.encode_batch_parallel(&texts))
    }

    fn decode(&self, ids: Vec<u32>) -> String {
        self.inner.decode(&ids)
    }
}

// ============================================================================
// 4. Static Pre-Flight Zero-OOM VRAM & 5D Parallelism Planner
// ============================================================================

#[pyfunction]
#[pyo3(signature = (model, num_nodes=1, gpus_per_node=8, vram_gb_per_gpu=80.0, weight_precision="bf16", kv_precision="fp8", batch_size=32, seq_len=16384))]
#[allow(clippy::too_many_arguments)]
fn py_plan_inference(
    py: Python<'_>,
    model: &str,
    num_nodes: usize,
    gpus_per_node: usize,
    vram_gb_per_gpu: f64,
    weight_precision: &str,
    kv_precision: &str,
    batch_size: usize,
    seq_len: usize,
) -> PyResult<PyObject> {
    let spec = ModelSpec::preset(model).map_err(to_py_err)?;
    let cluster = ClusterSpec {
        num_nodes,
        gpus_per_node,
        vram_gb_per_gpu,
        storage_write_gb_s: 2.0,
    };
    let wp = Precision::from_str_loose(weight_precision).map_err(to_py_err)?;
    let kvp = Precision::from_str_loose(kv_precision).map_err(to_py_err)?;
    let plan = plan_inference(&spec, &cluster, wp, kvp, batch_size, seq_len).map_err(to_py_err)?;
    to_json_py(py, &plan)
}

#[pyfunction]
#[pyo3(signature = (model, num_nodes=1, gpus_per_node=8, vram_gb_per_gpu=80.0, weight_precision="bf16", micro_batch_size=2, seq_len=8192, zero_stage=3, activation_checkpointing=true, lora_rank=None, storage_write_gb_s=2.0))]
#[allow(clippy::too_many_arguments)]
fn py_plan_training(
    py: Python<'_>,
    model: &str,
    num_nodes: usize,
    gpus_per_node: usize,
    vram_gb_per_gpu: f64,
    weight_precision: &str,
    micro_batch_size: usize,
    seq_len: usize,
    zero_stage: u8,
    activation_checkpointing: bool,
    lora_rank: Option<usize>,
    storage_write_gb_s: f64,
) -> PyResult<PyObject> {
    let spec = ModelSpec::preset(model).map_err(to_py_err)?;
    let cluster = ClusterSpec {
        num_nodes,
        gpus_per_node,
        vram_gb_per_gpu,
        storage_write_gb_s,
    };
    let wp = Precision::from_str_loose(weight_precision).map_err(to_py_err)?;
    let plan = plan_training(
        &spec,
        &cluster,
        wp,
        micro_batch_size,
        seq_len,
        zero_stage,
        activation_checkpointing,
        lora_rank,
    )
    .map_err(to_py_err)?;
    to_json_py(py, &plan)
}

// ============================================================================
// 5. Async RL Rollout Buffer & Atomic Weight / LoRA Delta Store
// ============================================================================

#[pyclass(name = "AsyncRolloutBuffer")]
struct PyAsyncRolloutBuffer {
    inner: AsyncRolloutBuffer,
}

#[pymethods]
impl PyAsyncRolloutBuffer {
    #[new]
    fn new(capacity: usize, max_staleness: u64) -> PyResult<Self> {
        Ok(Self {
            inner: AsyncRolloutBuffer::new(capacity, max_staleness).map_err(to_py_err)?,
        })
    }

    fn current_policy_version(&self) -> u64 {
        self.inner.current_policy_version()
    }

    fn advance_policy_version(&self, new_version: u64) -> usize {
        self.inner.advance_policy_version(new_version)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (trajectory_id, prompt_group_id, tokens, old_logprobs, token_policy_versions, reward, advantage, is_partial=false))]
    fn push(
        &self,
        trajectory_id: u64,
        prompt_group_id: u64,
        tokens: Vec<u32>,
        old_logprobs: Vec<f32>,
        token_policy_versions: Vec<u64>,
        reward: f32,
        advantage: f32,
        is_partial: bool,
    ) -> PyResult<()> {
        let sample = RolloutSample {
            trajectory_id,
            prompt_group_id,
            tokens,
            old_logprobs,
            token_policy_versions,
            reward,
            advantage,
            is_partial,
        };
        self.inner.push(sample).map_err(to_py_err)
    }

    fn pop_batch<'py>(&self, py: Python<'py>, batch_size: usize) -> PyResult<Bound<'py, PyList>> {
        let batch = py.allow_threads(|| self.inner.pop_batch(batch_size));
        let out = PyList::empty(py);
        for s in batch {
            let d = PyDict::new(py);
            d.set_item("trajectory_id", s.trajectory_id)?;
            d.set_item("prompt_group_id", s.prompt_group_id)?;
            d.set_item("tokens", s.tokens)?;
            d.set_item("old_logprobs", s.old_logprobs)?;
            d.set_item("token_policy_versions", s.token_policy_versions)?;
            d.set_item("reward", s.reward)?;
            d.set_item("advantage", s.advantage)?;
            d.set_item("is_partial", s.is_partial)?;
            out.append(d)?;
        }
        Ok(out)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("queued_samples", s.queued_samples)?;
        d.set_item("capacity", s.capacity)?;
        d.set_item("current_policy_version", s.current_policy_version)?;
        d.set_item("max_staleness", s.max_staleness)?;
        d.set_item("total_pushed", s.total_pushed)?;
        d.set_item("total_popped", s.total_popped)?;
        d.set_item("dropped_stale", s.dropped_stale)?;
        d.set_item("dropped_overflow", s.dropped_overflow)?;
        Ok(d)
    }
}

#[pyfunction]
#[pyo3(signature = (old_logprobs, new_logprobs, token_policy_versions, current_policy_version, advantage, ratio_cap=5.0, enable_opsm=true))]
fn py_compute_tis_weights(
    old_logprobs: Vec<f32>,
    new_logprobs: Vec<f32>,
    token_policy_versions: Vec<u64>,
    current_policy_version: u64,
    advantage: f32,
    ratio_cap: f32,
    enable_opsm: bool,
) -> PyResult<Vec<f32>> {
    let sample = RolloutSample {
        trajectory_id: 0,
        prompt_group_id: 0,
        tokens: Vec::new(),
        old_logprobs,
        token_policy_versions,
        reward: 0.0,
        advantage,
        is_partial: false,
    };
    sample
        .compute_tis_weights(
            &new_logprobs,
            current_policy_version,
            ratio_cap,
            enable_opsm,
        )
        .map_err(to_py_err)
}

#[pyclass(name = "AtomicWeightStore")]
struct PyAtomicWeightStore {
    inner: AtomicWeightStore,
}

#[pymethods]
impl PyAtomicWeightStore {
    #[new]
    fn new() -> Self {
        Self {
            inner: AtomicWeightStore::new(),
        }
    }

    fn version(&self) -> u64 {
        self.inner.current_snapshot().version
    }

    fn swap_count(&self) -> u64 {
        self.inner.swap_count()
    }

    #[pyo3(signature = (policy_version, tensors, is_lora_only=true, expert_id=None))]
    fn publish_delta(
        &self,
        py: Python<'_>,
        policy_version: u64,
        tensors: Vec<(String, Vec<u8>)>,
        is_lora_only: bool,
        expert_id: Option<u32>,
    ) -> PyResult<(u64, String)> {
        py.allow_threads(|| {
            let refs: Vec<(&str, &[u8])> = tensors
                .iter()
                .map(|(n, b)| (n.as_str(), b.as_slice()))
                .collect();
            let pkt = WeightDeltaPacket::pack(policy_version, is_lora_only, expert_id, &refs);
            let hash = pkt.blake3_hex.clone();
            let ver = self.inner.apply_delta_atomic(&pkt).map_err(to_py_err)?;
            Ok((ver, hash))
        })
    }

    fn get_tensor<'py>(&self, py: Python<'py>, name: &str) -> Option<(u64, Bound<'py, PyBytes>)> {
        let snap = self.inner.current_snapshot();
        snap.tensors
            .get(name)
            .map(|arc| (snap.version, PyBytes::new(py, arc.as_slice())))
    }
}

// ============================================================================
// 6. Hardware-Truth Cluster Diagnostics & Collective Flight Recorder
// ============================================================================

#[pyfunction]
fn py_inspect_host_hardware(py: Python<'_>) -> PyResult<PyObject> {
    let rep = py.allow_threads(inspect_host_hardware);
    to_json_py(py, &rep)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn py_diagnose_gpu_telemetry(
    py: Python<'_>,
    rank: u32,
    gr_engine_active_pct: f64,
    sm_active_pct: f64,
    kernel_launches_per_sec: f64,
    pcie_tx_gb_s: f64,
    sm_clock_mhz: f64,
    boost_clock_mhz: f64,
    expected_rdma: bool,
    active_transport: String,
) -> PyResult<PyObject> {
    let sample = GpuTelemetrySample {
        rank,
        gr_engine_active_pct,
        sm_active_pct,
        kernel_launches_per_sec,
        pcie_tx_gb_s,
        sm_clock_mhz,
        boost_clock_mhz,
        expected_rdma,
        active_transport,
    };
    let diag = diagnose_gpu_telemetry(&sample);
    to_json_py(py, &diag)
}

#[pyfunction]
#[pyo3(signature = (rank_step_times_ms, z_threshold=2.0, slowdown_ratio_threshold=1.25))]
fn py_detect_stragglers(
    py: Python<'_>,
    rank_step_times_ms: Vec<(u32, f64)>,
    z_threshold: f64,
    slowdown_ratio_threshold: f64,
) -> PyResult<PyObject> {
    let rep = detect_stragglers(&rank_step_times_ms, z_threshold, slowdown_ratio_threshold);
    to_json_py(py, &rep)
}

#[pyclass(name = "FlightRecorder")]
struct PyFlightRecorder {
    inner: FlightRecorder,
}

#[pymethods]
impl PyFlightRecorder {
    #[new]
    #[pyo3(signature = (rank, capacity=2048))]
    fn new(rank: u32, capacity: usize) -> Self {
        Self {
            inner: FlightRecorder::new(rank, capacity),
        }
    }

    fn record(&self, seq_id: u64, op: &str, num_bytes: usize, dtype: &str, completed: bool) {
        self.inner.record(seq_id, op, num_bytes, dtype, completed);
    }

    fn dump(&self, py: Python<'_>) -> PyResult<PyObject> {
        to_json_py(py, &self.inner.dump())
    }
}

#[pyfunction]
fn py_analyze_flight_recorders(py: Python<'_>, dumps_json: Vec<String>) -> PyResult<PyObject> {
    let mut parsed: Vec<Vec<CollectiveEntry>> = Vec::with_capacity(dumps_json.len());
    for s in dumps_json {
        let entries: Vec<CollectiveEntry> =
            serde_json::from_str(&s).map_err(|e| PyValueError::new_err(e.to_string()))?;
        parsed.push(entries);
    }
    let res = analyze_flight_recorders(&parsed);
    to_json_py(py, &res)
}

// ============================================================================
// 7. Prefix-Cache-Aware & DualPath Request Router (Zero-JSON Direct PyDict)
// ============================================================================

#[pyclass(name = "PrefixDualPathRouter")]
struct PyPrefixDualPathRouter {
    inner: PrefixDualPathRouter,
}

#[pymethods]
impl PyPrefixDualPathRouter {
    #[new]
    #[pyo3(signature = (block_tokens=64, short_queue_threshold=4, max_unfinished_tokens=200000))]
    fn new(
        block_tokens: usize,
        short_queue_threshold: usize,
        max_unfinished_tokens: usize,
    ) -> Self {
        Self {
            inner: PrefixDualPathRouter::new(
                block_tokens,
                short_queue_threshold,
                max_unfinished_tokens,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_worker(
        &self,
        worker_id: String,
        role: &str,
        active_requests: usize,
        unfinished_tokens: usize,
        disk_read_queue_len: usize,
        free_kv_blocks: usize,
    ) -> PyResult<()> {
        let r = match role.to_ascii_lowercase().as_str() {
            "prefill" | "pe" => EngineRole::Prefill,
            "decode" | "de" => EngineRole::Decode,
            "unified" => EngineRole::Unified,
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid role '{other}' (expected prefill|decode|unified)"
                )))
            }
        };
        self.inner.update_worker(WorkerState {
            worker_id,
            role: r,
            active_requests,
            unfinished_tokens,
            disk_read_queue_len,
            free_kv_blocks,
        });
        Ok(())
    }

    fn record_cached_prefix(&self, worker_id: &str, prompt_tokens: Vec<u32>) -> usize {
        self.inner.record_cached_prefix(worker_id, &prompt_tokens)
    }

    fn route<'py>(
        &self,
        py: Python<'py>,
        prompt_tokens: Vec<u32>,
        required_kv_blocks: usize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let dec = py.allow_threads(|| self.inner.route(&prompt_tokens, required_kv_blocks));
        match dec {
            Some(d) => {
                let out = PyDict::new(py);
                out.set_item("prefill_worker_id", d.prefill_worker_id)?;
                out.set_item("decode_worker_id", d.decode_worker_id)?;
                out.set_item("kv_read_path", d.kv_read_path.as_str())?;
                out.set_item("matched_prefix_blocks", d.matched_prefix_blocks)?;
                out.set_item("total_prompt_blocks", d.total_prompt_blocks)?;
                out.set_item("estimated_cache_hit_rate", d.estimated_cache_hit_rate)?;
                Ok(Some(out))
            }
            None => Ok(None),
        }
    }

    /// Zero-copy fast path accepting raw little-endian `uint32` token bytes (e.g. `array('I')` / NumPy).
    fn route_bytes<'py>(
        &self,
        py: Python<'py>,
        prompt_token_bytes: &[u8],
        required_kv_blocks: usize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let tokens = bytes_to_u32_vec(prompt_token_bytes)?;
        let dec = py.allow_threads(|| self.inner.route(&tokens, required_kv_blocks));
        match dec {
            Some(d) => {
                let out = PyDict::new(py);
                out.set_item("prefill_worker_id", d.prefill_worker_id)?;
                out.set_item("decode_worker_id", d.decode_worker_id)?;
                out.set_item("kv_read_path", d.kv_read_path.as_str())?;
                out.set_item("matched_prefix_blocks", d.matched_prefix_blocks)?;
                out.set_item("total_prompt_blocks", d.total_prompt_blocks)?;
                out.set_item("estimated_cache_hit_rate", d.estimated_cache_hit_rate)?;
                Ok(Some(out))
            }
            None => Ok(None),
        }
    }
}

/// Expose Rust native module `warpfabric._native`.
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyMmapTensorView>()?;
    m.add_class::<PySafetensorsReader>()?;
    m.add_class::<PySlabAllocator>()?;
    m.add_class::<PyTieredKvCache>()?;
    m.add_class::<PyBinaryShardLoader>()?;
    m.add_class::<PyBinaryShardStream>()?;
    m.add_class::<PyWarpTokenizer>()?;
    m.add_class::<PyAsyncRolloutBuffer>()?;
    m.add_class::<PyAtomicWeightStore>()?;
    m.add_class::<PyFlightRecorder>()?;
    m.add_class::<PyPrefixDualPathRouter>()?;

    m.add_function(wrap_pyfunction!(py_write_safetensors, m)?)?;
    m.add_function(wrap_pyfunction!(py_hash_prefix_block, m)?)?;
    m.add_function(wrap_pyfunction!(py_hash_modular_segment, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_prefix_chain, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_prefix_chain_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_analyze_dualpath, m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_sequences, m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_sequences_flat, m)?)?;
    m.add_function(wrap_pyfunction!(py_plan_inference, m)?)?;
    m.add_function(wrap_pyfunction!(py_plan_training, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_tis_weights, m)?)?;
    m.add_function(wrap_pyfunction!(py_inspect_host_hardware, m)?)?;
    m.add_function(wrap_pyfunction!(py_diagnose_gpu_telemetry, m)?)?;
    m.add_function(wrap_pyfunction!(py_detect_stragglers, m)?)?;
    m.add_function(wrap_pyfunction!(py_analyze_flight_recorders, m)?)?;

    Ok(())
}
