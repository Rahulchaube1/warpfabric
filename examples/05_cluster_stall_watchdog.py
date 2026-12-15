"""Example 5: Hardware-Truth Silent-Stall Watchdog, Straggler Detector & Collective Flight Recorder."""

import warpfabric as wf

print("1. Live host PCIe/InfiniBand/RAM inspection:")
print(wf.inspect_host_hardware())

print("\n2. Catching a silent frozen NCCL collective (GPU-Util 99.8% but SM_ACTIVE 1.5%):")
print(
    wf.diagnose_gpu_telemetry(
        rank=3,
        gr_engine_active_pct=99.8,
        sm_active_pct=1.5,
        kernel_launches_per_sec=0.0,
        pcie_tx_gb_s=0.0,
        sm_clock_mhz=1980.0,
        boost_clock_mhz=1980.0,
        expected_rdma=True,
        active_transport="IB",
    )
)

print("\n3. Detecting fail-slow straggler rank in an 8-GPU DP group:")
print(
    wf.detect_stragglers(
        [(0, 100.1), (1, 100.8), (2, 99.4), (3, 100.5), (4, 99.9), (5, 101.0), (6, 100.2), (7, 178.4)],
        z_threshold=2.0,
        slowdown_ratio_threshold=1.25,
    )
)

print("\n4. Pinpointing the exact culprit rank from Collective Flight Recorder dumps:")
r0, r1, r2, r3 = wf.FlightRecorder(0), wf.FlightRecorder(1), wf.FlightRecorder(2), wf.FlightRecorder(3)
for r in (r0, r1, r3):
    r.record(512, "AllReduce", 16 * 1024 * 1024, "BF16", False)
r2.record(511, "AllReduce", 16 * 1024 * 1024, "BF16", True)
print(wf.analyze_flight_recorders([r0.dump(), r1.dump(), r2.dump(), r3.dump()]))
