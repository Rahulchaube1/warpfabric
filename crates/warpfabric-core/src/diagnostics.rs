//! Module 6: Hardware-Truth Cluster Health, Silent-Stall Watchdog & Collective Flight Recorder.
//!
//! Directly targets the invisible failures that silently waste 25–35% of GPU cluster spend:
//! 1. Real Linux sysfs inspection for PCIe link downtrains (`x16 -> x4`) & InfiniBand/RoCE HCAs.
//! 2. Hardware-truth telemetry diagnosis distinguishing lying `GPU-Util 100%` from real
//!    `SM_ACTIVE` (detects Frozen Collectives, Checkpoint Stalls, Clock Throttling, TCP Fallbacks).
//! 3. Comparative per-rank Fail-Slow Straggler Detector (Coefficient of Variation + Z-Score).
//! 4. Circular Collective Flight Recorder pinpointing the exact culprit rank & mismatched op on hang.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;

/// Single PCIe device link health record from Linux `/sys/bus/pci/devices`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PcieLinkStatus {
    pub device_addr: String,
    pub current_width: u32,
    pub max_width: u32,
    pub current_speed: String,
    pub max_speed: String,
    pub is_downtrained: bool,
}

/// Host-level hardware & fabric pre-flight health report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostHardwareReport {
    pub os: String,
    pub cpu_cores: usize,
    pub total_ram_gb: f64,
    pub available_ram_gb: f64,
    pub infiniband_devices: Vec<String>,
    pub pcie_devices_checked: usize,
    pub downtrained_pcie_links: Vec<PcieLinkStatus>,
    pub warnings: Vec<String>,
    pub healthy: bool,
}

/// Inspect real host hardware health via OS sysfs/procfs interfaces (zero external daemon required).
pub fn inspect_host_hardware() -> HostHardwareReport {
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let (total_ram_gb, available_ram_gb) = read_linux_meminfo().unwrap_or((0.0, 0.0));
    let mut infiniband_devices = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/class/infiniband") {
        for e in entries.flatten() {
            infiniband_devices.push(e.file_name().to_string_lossy().into_owned());
        }
    }

    let mut pcie_checked = 0usize;
    let mut downtrained = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") {
        for e in entries.flatten() {
            let p = e.path();
            if let Some(status) = read_pcie_link(&p) {
                pcie_checked += 1;
                if status.is_downtrained {
                    downtrained.push(status);
                }
            }
        }
    }

    let mut warnings = Vec::new();
    if !downtrained.is_empty() {
        warnings.push(format!(
            "{} PCIe device(s) running below rated max link width (potential straggler/bandwidth bottleneck)",
            downtrained.len()
        ));
    }
    if available_ram_gb > 0.0 && total_ram_gb > 0.0 && (available_ram_gb / total_ram_gb) < 0.10 {
        warnings.push(
            "Host available RAM below 10% — risk of OOM-kill during checkpoint/KV offload".into(),
        );
    }

    HostHardwareReport {
        os: std::env::consts::OS.to_string(),
        cpu_cores,
        total_ram_gb,
        available_ram_gb,
        infiniband_devices,
        pcie_devices_checked: pcie_checked,
        downtrained_pcie_links: downtrained.clone(),
        healthy: downtrained.is_empty(),
        warnings,
    }
}

fn read_linux_meminfo() -> Option<(f64, f64)> {
    let txt = fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb = 0.0;
    let mut avail_kb = 0.0;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next()?.parse::<f64>().ok()?;
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next()?.parse::<f64>().ok()?;
        }
    }
    Some((total_kb / (1024.0 * 1024.0), avail_kb / (1024.0 * 1024.0)))
}

fn read_pcie_link(dev_dir: &Path) -> Option<PcieLinkStatus> {
    let cur_w: u32 = fs::read_to_string(dev_dir.join("current_link_width"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let max_w: u32 = fs::read_to_string(dev_dir.join("max_link_width"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let cur_s = fs::read_to_string(dev_dir.join("current_link_speed"))
        .unwrap_or_default()
        .trim()
        .to_string();
    let max_s = fs::read_to_string(dev_dir.join("max_link_speed"))
        .unwrap_or_default()
        .trim()
        .to_string();
    let addr = dev_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Some(PcieLinkStatus {
        device_addr: addr,
        current_width: cur_w,
        max_width: max_w,
        current_speed: cur_s,
        max_speed: max_s,
        is_downtrained: max_w >= 8 && cur_w < max_w,
    })
}

/// Hardware telemetry sample for one GPU rank (from DCGM / ROCm-SMI / eBPF probes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuTelemetrySample {
    pub rank: u32,
    pub gr_engine_active_pct: f64,
    pub sm_active_pct: f64,
    pub kernel_launches_per_sec: f64,
    pub pcie_tx_gb_s: f64,
    pub sm_clock_mhz: f64,
    pub boost_clock_mhz: f64,
    pub expected_rdma: bool,
    pub active_transport: String,
}

/// Classified silent GPU failure state.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum StallVerdict {
    HealthyCompute,
    FrozenCollectiveBusyWait,
    CheckpointWriteStall,
    HostIdleHang,
    SilentTcpFallback,
    ThermalOrPowerThrottled,
}

/// Diagnostic finding for a GPU telemetry sample.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryDiagnosis {
    pub rank: u32,
    pub verdict: StallVerdict,
    pub severity: String,
    pub explanation: String,
}

/// Correlate multi-layer telemetry signals to catch failures invisible to `nvidia-smi GPU-Util`.
pub fn diagnose_gpu_telemetry(sample: &GpuTelemetrySample) -> TelemetryDiagnosis {
    if sample.expected_rdma && sample.active_transport.eq_ignore_ascii_case("tcp") {
        return TelemetryDiagnosis {
            rank: sample.rank,
            verdict: StallVerdict::SilentTcpFallback,
            severity: "CRITICAL".into(),
            explanation: format!(
                "Rank {} silently downgraded from RDMA/InfiniBand to TCP sockets — collective bandwidth collapsed.",
                sample.rank
            ),
        };
    }

    if sample.sm_active_pct <= 5.0
        && sample.pcie_tx_gb_s >= 1.0
        && sample.kernel_launches_per_sec < 5.0
    {
        return TelemetryDiagnosis {
            rank: sample.rank,
            verdict: StallVerdict::CheckpointWriteStall,
            severity: "WARNING".into(),
            explanation: format!(
                "Rank {} compute is cold (SM {:.1}%) while PCIe TX is hot ({:.2} GB/s) — synchronous checkpoint blocking cluster.",
                sample.rank, sample.sm_active_pct, sample.pcie_tx_gb_s
            ),
        };
    }

    if sample.gr_engine_active_pct >= 85.0
        && sample.sm_active_pct <= 10.0
        && sample.kernel_launches_per_sec < 2.0
    {
        return TelemetryDiagnosis {
            rank: sample.rank,
            verdict: StallVerdict::FrozenCollectiveBusyWait,
            severity: "CRITICAL".into(),
            explanation: format!(
                "Rank {} is busy-waiting inside a frozen NCCL/RDMA collective (GR_ENGINE {:.1}% vs SM_ACTIVE {:.1}%, 0 launches).",
                sample.rank, sample.gr_engine_active_pct, sample.sm_active_pct
            ),
        };
    }

    if sample.gr_engine_active_pct <= 5.0
        && sample.sm_active_pct <= 5.0
        && sample.kernel_launches_per_sec < 1.0
    {
        return TelemetryDiagnosis {
            rank: sample.rank,
            verdict: StallVerdict::HostIdleHang,
            severity: "CRITICAL".into(),
            explanation: format!(
                "Rank {} GPU is completely idle (GR {:.1}%, SM {:.1}%) — host blocked on DataLoader futex, storage I/O, or dead peer.",
                sample.rank, sample.gr_engine_active_pct, sample.sm_active_pct
            ),
        };
    }

    if sample.boost_clock_mhz > 0.0 && (sample.sm_clock_mhz / sample.boost_clock_mhz) < 0.78 {
        return TelemetryDiagnosis {
            rank: sample.rank,
            verdict: StallVerdict::ThermalOrPowerThrottled,
            severity: "WARNING".into(),
            explanation: format!(
                "Rank {} clock throttled ({:.0} MHz vs {:.0} MHz boost = {:.0}%) while utilization looks normal.",
                sample.rank,
                sample.sm_clock_mhz,
                sample.boost_clock_mhz,
                (sample.sm_clock_mhz / sample.boost_clock_mhz) * 100.0
            ),
        };
    }

    TelemetryDiagnosis {
        rank: sample.rank,
        verdict: StallVerdict::HealthyCompute,
        severity: "OK".into(),
        explanation: format!(
            "Rank {} healthy (SM_ACTIVE {:.1}%, {:.0} MHz).",
            sample.rank, sample.sm_active_pct, sample.sm_clock_mhz
        ),
    }
}

/// Output of comparative per-rank straggler detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StragglerReport {
    pub mean_ms: f64,
    pub median_ms: f64,
    pub std_dev_ms: f64,
    pub coefficient_of_variation: f64,
    pub straggler_ranks: Vec<u32>,
    pub estimated_cluster_waste_pct: f64,
}

/// Detect fail-slow straggler ranks within an identical parallelism group using robust median ratio & Z-score.
pub fn detect_stragglers(
    rank_step_times_ms: &[(u32, f64)],
    z_threshold: f64,
    slowdown_ratio_threshold: f64,
) -> StragglerReport {
    if rank_step_times_ms.is_empty() {
        return StragglerReport {
            mean_ms: 0.0,
            median_ms: 0.0,
            std_dev_ms: 0.0,
            coefficient_of_variation: 0.0,
            straggler_ranks: Vec::new(),
            estimated_cluster_waste_pct: 0.0,
        };
    }

    let n = rank_step_times_ms.len() as f64;
    let mean = rank_step_times_ms.iter().map(|(_, t)| *t).sum::<f64>() / n;
    let var = rank_step_times_ms
        .iter()
        .map(|(_, t)| {
            let d = *t - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std_dev = var.sqrt();
    let cv = if mean > 0.0 { std_dev / mean } else { 0.0 };

    let mut sorted: Vec<f64> = rank_step_times_ms.iter().map(|(_, t)| *t).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = sorted[sorted.len() / 2];
    let max_t = *sorted.last().unwrap_or(&0.0);

    let mut stragglers = Vec::new();
    for &(rank, t) in rank_step_times_ms {
        let z = if std_dev > 1e-9 {
            (t - mean) / std_dev
        } else {
            0.0
        };
        let ratio = if median > 1e-9 { t / median } else { 1.0 };
        if z >= z_threshold && ratio >= slowdown_ratio_threshold {
            stragglers.push(rank);
        }
    }

    let waste_pct = if max_t > 0.0 {
        ((max_t - median) / max_t) * 100.0
    } else {
        0.0
    };

    StragglerReport {
        mean_ms: mean,
        median_ms: median,
        std_dev_ms: std_dev,
        coefficient_of_variation: cv,
        straggler_ranks: stragglers,
        estimated_cluster_waste_pct: waste_pct,
    }
}

/// Single fingerprinted collective record in the circular Flight Recorder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollectiveEntry {
    pub seq_id: u64,
    pub rank: u32,
    pub op: String,
    pub num_bytes: usize,
    pub dtype: String,
    pub completed: bool,
}

/// Lock-free-style bounded circular Collective Flight Recorder for instant deadlock root-causing.
pub struct FlightRecorder {
    capacity: usize,
    rank: u32,
    ring: Mutex<VecDeque<CollectiveEntry>>,
}

impl FlightRecorder {
    pub fn new(rank: u32, capacity: usize) -> Self {
        Self {
            capacity: capacity.max(16),
            rank,
            ring: Mutex::new(VecDeque::with_capacity(capacity.max(16))),
        }
    }

    pub fn record(&self, seq_id: u64, op: &str, num_bytes: usize, dtype: &str, completed: bool) {
        let mut r = self.ring.lock();
        if r.len() >= self.capacity {
            r.pop_front();
        }
        r.push_back(CollectiveEntry {
            seq_id,
            rank: self.rank,
            op: op.to_string(),
            num_bytes,
            dtype: dtype.to_string(),
            completed,
        });
    }

    pub fn dump(&self) -> Vec<CollectiveEntry> {
        self.ring.lock().iter().cloned().collect()
    }
}

/// Cluster-wide hang root-cause verdict produced from per-rank Flight Recorder dumps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HangRootCause {
    pub has_desync: bool,
    pub lagging_ranks: Vec<u32>,
    pub mismatched_signature_ranks: Vec<u32>,
    pub summary: String,
}

/// Analyze Flight Recorder dumps from multiple ranks to pinpoint exact culprit rank & collective mismatch.
pub fn analyze_flight_recorders(rank_dumps: &[Vec<CollectiveEntry>]) -> HangRootCause {
    if rank_dumps.is_empty() {
        return HangRootCause {
            has_desync: false,
            lagging_ranks: Vec::new(),
            mismatched_signature_ranks: Vec::new(),
            summary: "No flight recorder dumps provided.".into(),
        };
    }

    let mut latest_by_rank: HashMap<u32, &CollectiveEntry> = HashMap::new();
    let mut max_seq = 0u64;
    for dump in rank_dumps {
        if let Some(last) = dump.last() {
            max_seq = max_seq.max(last.seq_id);
            latest_by_rank.insert(last.rank, last);
        }
    }

    let mut lagging = Vec::new();
    let mut sig_counts: HashMap<(String, usize, String), usize> = HashMap::new();
    for (&rank, entry) in &latest_by_rank {
        if entry.seq_id < max_seq {
            lagging.push(rank);
        } else {
            let sig = (entry.op.clone(), entry.num_bytes, entry.dtype.clone());
            *sig_counts.entry(sig).or_insert(0) += 1;
        }
    }
    lagging.sort_unstable();

    let majority_sig = sig_counts
        .into_iter()
        .max_by_key(|(_, cnt)| *cnt)
        .map(|(sig, _)| sig);

    let mut mismatched = Vec::new();
    if let Some(ref maj) = majority_sig {
        for (&rank, entry) in &latest_by_rank {
            if entry.seq_id == max_seq {
                let sig = (entry.op.clone(), entry.num_bytes, entry.dtype.clone());
                if &sig != maj {
                    mismatched.push(rank);
                }
            }
        }
    }
    mismatched.sort_unstable();

    let has_desync = !lagging.is_empty() || !mismatched.is_empty();
    let summary = if !lagging.is_empty() {
        format!(
            "DESYNC DETECTED: Rank(s) {:?} never reached collective seq_id={} (host stall, OOM, or dead worker blocking peers).",
            lagging, max_seq
        )
    } else if !mismatched.is_empty() {
        format!(
            "SIGNATURE MISMATCH at seq_id={}: Rank(s) {:?} issued different op/size/dtype than majority {:?}.",
            max_seq, mismatched, majority_sig
        )
    } else {
        format!(
            "All {} ranks aligned at collective seq_id={}.",
            latest_by_rank.len(),
            max_seq
        )
    };

    HangRootCause {
        has_desync,
        lagging_ranks: lagging,
        mismatched_signature_ranks: mismatched,
        summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnoses_hidden_frozen_collective_and_checkpoint_stall() {
        let frozen = GpuTelemetrySample {
            rank: 3,
            gr_engine_active_pct: 99.5,
            sm_active_pct: 2.1,
            kernel_launches_per_sec: 0.0,
            pcie_tx_gb_s: 0.0,
            sm_clock_mhz: 1980.0,
            boost_clock_mhz: 1980.0,
            expected_rdma: true,
            active_transport: "IB".into(),
        };
        assert_eq!(
            diagnose_gpu_telemetry(&frozen).verdict,
            StallVerdict::FrozenCollectiveBusyWait
        );

        let ckpt = GpuTelemetrySample {
            rank: 0,
            gr_engine_active_pct: 12.0,
            sm_active_pct: 0.5,
            kernel_launches_per_sec: 0.0,
            pcie_tx_gb_s: 14.2,
            sm_clock_mhz: 1980.0,
            boost_clock_mhz: 1980.0,
            expected_rdma: true,
            active_transport: "IB".into(),
        };
        assert_eq!(
            diagnose_gpu_telemetry(&ckpt).verdict,
            StallVerdict::CheckpointWriteStall
        );
    }

    #[test]
    fn detects_fail_slow_straggler_and_flight_recorder_culprit() {
        let times = vec![
            (0, 100.0),
            (1, 101.0),
            (2, 99.5),
            (3, 100.2),
            (4, 100.8),
            (5, 99.9),
            (6, 100.1),
            (7, 178.0),
        ];
        let rep = detect_stragglers(&times, 2.0, 1.25);
        assert_eq!(rep.straggler_ranks, vec![7]);
        assert!(rep.estimated_cluster_waste_pct > 40.0);

        let r0 = FlightRecorder::new(0, 32);
        let r1 = FlightRecorder::new(1, 32);
        let r2 = FlightRecorder::new(2, 32);
        r0.record(42, "AllReduce", 65536, "BF16", false);
        r1.record(42, "AllReduce", 65536, "BF16", false);
        r2.record(41, "AllReduce", 65536, "BF16", true);

        let cause = analyze_flight_recorders(&[r0.dump(), r1.dump(), r2.dump()]);
        assert!(cause.has_desync);
        assert_eq!(cause.lagging_ranks, vec![2]);
    }
}
