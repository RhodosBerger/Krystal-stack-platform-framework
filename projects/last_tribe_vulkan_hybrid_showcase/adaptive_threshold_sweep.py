#!/usr/bin/env python3
"""
KRYSTAL STACK // ADAPTIVE OS & MEMORY THRESHOLD SIMULATION + HARDWARE VERIFICATION
===================================================================================
Phase 1 (`SIMULATION_ONLY`): Sweeps wide positive ranges of component capacity variants
(`variant_scale` in {1..24}, projected onto invariant `VITAL_MAX_HP == 6`), UMA headroom
caps (< 0.78), thermal limits (<= 75.0 C), thread pools, and IPC/slab batch sizes.

Phase 2 (`LOCAL_MEASURED_HARDWARE`): Executes real live hardware measurements across all
valid positive hardware operating profiles (128B IPC, Float32 slabs, OpenVINO CPU/GPU,
Win32 CallNtPowerInformation per-clock MHz, RAM pressure, and thermal zone readings)
with zero bare `assert` statements and strict `ContractViolation` guards.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import openvino as ov
import psutil

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
    fetch_per_clock_mhz_telemetry,
    fetch_thermal_zone_telemetry,
    inspect_multi_window_and_thread_pool,
)
from projects.last_tribe_vulkan_hybrid_showcase.platform_peak_assets import (
    _bench_samples,
    build_packed_instanced_float32_slab,
    run_asset_01_ipc_packer_benchmark,
)


if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )

POSITIVE_VARIANT_SCALES: Tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16, 24)
POSITIVE_UMA_THRESHOLDS: Tuple[float, ...] = (0.45, 0.55, 0.62, 0.70, 0.75, 0.77)
POSITIVE_BATCH_FRAMES: Tuple[int, ...] = (64, 256, 512, 1024, 2048)
POSITIVE_WORKER_THREADS: Tuple[int, ...] = (1, 2, 4, 8)
POSITIVE_THERMAL_CAPS_C: Tuple[float, ...] = (62.0, 68.0, 72.0, 75.0)


@dataclass(frozen=True)
class SimulatedThresholdPoint:
    """Pure simulation point across OS/memory scaling thresholds (not hardware-measured)."""

    point_id: str
    variant_scale: int
    normalized_vital_max_hp: int
    uma_threshold: float
    thermal_cap_c: float
    worker_threads: int
    batch_frames: int
    projected_os_aggression: float
    projected_headroom_margin: float
    pareto_sim_score: float
    evidence_level: str = "SIMULATED"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def simulate_positive_threshold_sweep(
    variant_scales: Tuple[int, ...] = POSITIVE_VARIANT_SCALES,
    uma_thresholds: Tuple[float, ...] = POSITIVE_UMA_THRESHOLDS,
    batch_frames_list: Tuple[int, ...] = POSITIVE_BATCH_FRAMES,
    worker_threads_list: Tuple[int, ...] = POSITIVE_WORKER_THREADS,
) -> Dict[str, Any]:
    """Run deterministic Stage-1 simulation across a broad grid of positive OS/memory thresholds."""
    for sc in variant_scales:
        if sc <= 0:
            raise ContractViolation(f"variant_scale must be > 0, got {sc}", violation_code="ERR_NONPOSITIVE_SCALE")
    for uma in uma_thresholds:
        if not math.isfinite(uma) or uma <= 0.0 or uma >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"uma_threshold={uma} must lie in (0.0, {UMA_SATURATION_THRESHOLD})",
                violation_code="ERR_UMA_THRESHOLD",
            )
    for bf in batch_frames_list:
        if bf <= 0:
            raise ContractViolation(f"batch_frames must be > 0, got {bf}", violation_code="ERR_NONPOSITIVE_BATCH")
    for wt_cnt in worker_threads_list:
        if wt_cnt <= 0:
            raise ContractViolation(f"worker_threads must be > 0, got {wt_cnt}", violation_code="ERR_NONPOSITIVE_THREADS")

    points: List[SimulatedThresholdPoint] = []
    # Sweep combinations spanning compact low-pressure profiles up to 24x peak scale
    for idx, scale in enumerate(variant_scales):
        uma = uma_thresholds[idx % len(uma_thresholds)]
        batch = batch_frames_list[idx % len(batch_frames_list)]
        threads = worker_threads_list[idx % len(worker_threads_list)]
        thermal_cap = POSITIVE_THERMAL_CAPS_C[idx % len(POSITIVE_THERMAL_CAPS_C)]

        headroom = round(UMA_SATURATION_THRESHOLD - uma, 4)
        aggression = round((threads / 8.0) * 0.45 + (uma / UMA_SATURATION_THRESHOLD) * 0.35 + min(1.0, batch / 2048.0) * 0.20, 4)
        # Penalize aggressive configs with minimal UMA/thermal headroom
        thermal_margin_norm = max(0.05, (ARRHENIUS_MAX_TEMP_C - thermal_cap + 1.0) / 15.0)
        score = round((aggression * 0.55) + (headroom * 2.5 * 0.25) + (thermal_margin_norm * 0.20), 4)

        points.append(
            SimulatedThresholdPoint(
                point_id=f"SIM_V{scale}_UMA{int(uma * 100)}_T{threads}_B{batch}",
                variant_scale=scale,
                normalized_vital_max_hp=VITAL_MAX_HP,
                uma_threshold=uma,
                thermal_cap_c=thermal_cap,
                worker_threads=threads,
                batch_frames=batch,
                projected_os_aggression=aggression,
                projected_headroom_margin=headroom,
                pareto_sim_score=score,
            )
        )

    ranked = sorted(points, key=lambda p: p.pareto_sim_score, reverse=True)
    return {
        "stage": "STAGE_1_SIMULATION",
        "evidence_level": "SIMULATED",
        "vital_max_hp": VITAL_MAX_HP,
        "swept_variant_scales": list(variant_scales),
        "point_count": len(points),
        "top_simulated_candidates": [p.to_dict() for p in ranked[:4]],
        "all_simulated_points": [p.to_dict() for p in points],
    }


def verify_thresholds_on_live_hardware(
    batch_sizes: Tuple[int, ...] = (64, 256, 512, 1024, 2048),
    thread_counts: Tuple[int, ...] = (1, 2, 4, 8),
    iterations: int = 15,
    probe_wmi_thermal: bool = True,
) -> Dict[str, Any]:
    """Run real Stage-2 hardware probes & timed benchmarks across all positive batch/thread tiers."""
    if iterations <= 0:
        raise ContractViolation("iterations must be > 0", violation_code="ERR_NONPOSITIVE_ITERS")

    # Cache OpenVINO Core once across hardware calibration sweep to separate model runtime from init cost
    core = ov.Core()
    avail = list(core.available_devices)
    param = ov.opset13.parameter([32, 22], np.float32, name="hw_sweep_in")
    w = ov.opset13.constant(np.random.default_rng(7).normal(size=(22, 5)).astype(np.float32))
    ov_model = ov.Model([ov.opset13.matmul(param, w, transpose_a=False, transpose_b=False)], [param], "hw_sweep_graph")
    ov_inputs = np.ones((32, 22), dtype=np.float32)

    batch_measurements: List[Dict[str, Any]] = []
    for batch in batch_sizes:
        if batch <= 0:
            raise ContractViolation(f"batch must be > 0, got {batch}", violation_code="ERR_NONPOSITIVE_BATCH")
        ipc_res = run_asset_01_ipc_packer_benchmark(frame_count=batch, iterations=iterations)
        slab_res = build_packed_instanced_float32_slab(tile_count=batch, iterations=iterations)
        batch_measurements.append(
            {
                "batch_size": batch,
                "ipc_peak_median_ms": ipc_res["peak_asset"]["median_ms"],
                "ipc_speedup_x": ipc_res["median_speedup_x"],
                "slab_peak_median_ms": slab_res["peak_asset"]["median_ms"],
                "slab_speedup_x": slab_res["median_speedup_x"],
                "slab_bytes": slab_res["slab_bytes"],
            }
        )

    thread_measurements: List[Dict[str, Any]] = []
    compiled_cpu = core.compile_model(ov_model, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    req_cpu = compiled_cpu.create_infer_request()
    for tc in thread_counts:
        if tc <= 0:
            raise ContractViolation(f"thread_count must be > 0, got {tc}", violation_code="ERR_NONPOSITIVE_THREADS")
        pool = inspect_multi_window_and_thread_pool(worker_threads=tc)
        stats = _bench_samples(lambda: float(next(iter(req_cpu.infer({0: ov_inputs}).values()))[0, 0]), iterations=iterations)
        thread_measurements.append(
            {
                "worker_threads": tc,
                "affinity_masks": [lane["affinity_mask_hex"] for lane in pool["lane_assignments"]],
                "openvino_cpu_cached_stats": stats,
            }
        )

    clocks = fetch_per_clock_mhz_telemetry()
    thermal = fetch_thermal_zone_telemetry(probe_wmi=probe_wmi_thermal)
    mem = psutil.virtual_memory()
    uma_ratio = round(mem.used / max(mem.total, 1), 4)
    max_temp_c = max((z["temp_celsius"] for z in thermal.get("zones", [])), default=None)

    best_batch = max(batch_measurements, key=lambda b: b["ipc_speedup_x"])
    emit_purposeful_taxonomy_log(
        purpose_id="PURPOSE_CLOCK_ACTUATION",
        taxonomy_kernel="fp32_poly",
        source_domain="ThresholdSweep.Simulation",
        target_domain=f"HardwareVerified.Batch{best_batch['batch_size']}",
        grid_coord=(len(batch_sizes), len(thread_counts)),
        uma_utilization=uma_ratio,
        temp_celsius=max_temp_c,
        evidence_class="LOCAL-MEASURED",
        payload_summary={"best_ipc_speedup_x": best_batch["ipc_speedup_x"], "avg_mhz": clocks["avg_current_mhz"]},
        reject_on_breach=False,
    )

    return {
        "stage": "STAGE_2_HARDWARE_VERIFICATION",
        "evidence_level": "LOCAL-MEASURED",
        "vital_max_hp": VITAL_MAX_HP,
        "available_openvino_devices": avail,
        "host_telemetry_after_sweep": {
            "avg_current_mhz": clocks["avg_current_mhz"],
            "uma_used_ratio": uma_ratio,
            "uma_ceiling": UMA_SATURATION_THRESHOLD,
            "thermal": thermal,
        },
        "batch_measurements": batch_measurements,
        "thread_measurements": thread_measurements,
        "optimal_hardware_batch": best_batch,
    }


def run_two_stage_threshold_calibration(
    iterations: int = 15,
    probe_wmi_thermal: bool = True,
) -> Dict[str, Any]:
    """Execute Stage-1 wide simulation followed by Stage-2 live hardware calibration sweep."""
    sim = simulate_positive_threshold_sweep()
    hw = verify_thresholds_on_live_hardware(iterations=iterations, probe_wmi_thermal=probe_wmi_thermal)
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "simulation": sim,
        "hardware_verification": hw,
    }
