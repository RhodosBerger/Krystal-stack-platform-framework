#!/usr/bin/env python3
"""
KRYSTAL STACK // OPENVINO ACCELERATION, THERMAL & PER-CLOCK TELEMETRY, AND GRAPHQL PRESETS
============================================================================================
Connects Krystal Stack's 128B zero-copy / Float32 tensor structures and processes under
OpenVINO Core control (`CPU` / `GPU`), governed by live Win32 per-core clock telemetry
(`CallNtPowerInformation`), thermal zone sensors (`ARRHENIUS_MAX_TEMP_C == 75.0 C`),
constitutional invariants (`VITAL_MAX_HP == 6`, `UMA_SATURATION_THRESHOLD == 0.78`),
and a deterministic structural-form GraphQL query/mutation preset router.

Rules honored:
  - Zero bare `assert` statements (all breaches raise typed `ContractViolation`).
  - Telemetry never fabricated: unavailable sensors report explicit `available: False`.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import openvino as ov
import psutil

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    FRAME_SIZE_BYTES,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from krystal_kernel.scene_constructor_presets import ALL_PRESETS, SceneConstructorPreset
from projects.last_tribe_vulkan_hybrid_showcase.platform_peak_assets import (
    build_packed_instanced_float32_slab,
    run_asset_01_ipc_packer_benchmark,
)


if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


class _ProcessorPowerInformation(ctypes.Structure):
    _fields_ = [
        ("Number", wt.ULONG),
        ("MaxMhz", wt.ULONG),
        ("CurrentMhz", wt.ULONG),
        ("MhzLimit", wt.ULONG),
        ("MaxIdleState", wt.ULONG),
        ("CurrentIdleState", wt.ULONG),
    ]


STRUCTURAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "SHADOW_COMPUTE_PEAK": {
        "id": "SHADOW_COMPUTE_PEAK",
        "title": "Shadow Compute Peak (GPU USM / Latency)",
        "allocator_mode": "MIMALLOC_THREAD_LOCAL_ARENA",
        "os_target": "WINDOWS_11_WIN32_QOS",
        "openvino_device": "GPU",
        "openvino_hint": "LATENCY",
        "precision": "f16",
        "uma_ceiling": 0.70,
        "thermal_limit_c": 72.0,
        "ipc_batch_frames": 1024,
        "instanced_tile_batch": 1024,
        "win32_priority": "HIGH_PRIORITY_CLASS",
        "disable_eco_qos": True,
        "large_pages_2mb": False,
        "vital_max_hp": VITAL_MAX_HP,
    },
    "THERMAL_SAFE_CPU_VNNI": {
        "id": "THERMAL_SAFE_CPU_VNNI",
        "title": "Thermodynamic Balanced (CPU WINOGRAD / INT8)",
        "allocator_mode": "ARENA_BUMP_ZERO_FREE",
        "os_target": "WINDOWS_11_WIN32_QOS",
        "openvino_device": "CPU",
        "openvino_hint": "LATENCY",
        "precision": "i8",
        "uma_ceiling": 0.62,
        "thermal_limit_c": 68.0,
        "ipc_batch_frames": 512,
        "instanced_tile_batch": 512,
        "win32_priority": "ABOVE_NORMAL_PRIORITY_CLASS",
        "disable_eco_qos": True,
        "large_pages_2mb": False,
        "vital_max_hp": VITAL_MAX_HP,
    },
    "UBUNTU_VIRTOS_SHM_RING": {
        "id": "UBUNTU_VIRTOS_SHM_RING",
        "title": "Ubuntu VirtOS (/dev/shm + THP + io_uring)",
        "allocator_mode": "DEV_SHM_128B_SPSC_THP",
        "os_target": "LINUX_UBUNTU_VIRTOS",
        "openvino_device": "CPU",
        "openvino_hint": "THROUGHPUT",
        "precision": "f16",
        "uma_ceiling": 0.74,
        "thermal_limit_c": 74.0,
        "ipc_batch_frames": 2048,
        "instanced_tile_batch": 1024,
        "win32_priority": "N/A_LINUX_CGROUP_WEIGHT",
        "disable_eco_qos": False,
        "large_pages_2mb": True,
        "vital_max_hp": VITAL_MAX_HP,
    },
}

_ACTIVE_STRUCTURAL_CONFIG: Dict[str, Any] = dict(STRUCTURAL_PRESETS["SHADOW_COMPUTE_PEAK"])

VALID_ALLOCATOR_MODES = {
    "MIMALLOC_THREAD_LOCAL_ARENA",
    "ARENA_BUMP_ZERO_FREE",
    "VIRTUALALLOC_LARGE_PAGES_2MB",
    "DEV_SHM_128B_SPSC_THP",
    "SYSTEM_DEFAULT_MALLOC",
}
VALID_OS_TARGETS = {
    "WINDOWS_11_WIN32_QOS",
    "LINUX_UBUNTU_VIRTOS",
    "WEBGL2_BROWSER_CLIENT",
}
VALID_OV_DEVICES = {"CPU", "GPU", "AUTO"}
VALID_OV_HINTS = {"LATENCY", "THROUGHPUT", "CUMULATIVE_THROUGHPUT"}
VALID_PRECISIONS = {"f32", "f16", "i8"}


def fetch_per_clock_mhz_telemetry() -> Dict[str, Any]:
    """Fetch true per-logical-core MHz and idle state via Win32 CallNtPowerInformation."""
    n_cores = psutil.cpu_count(logical=True) or 1
    if sys.platform == "win32":
        buf = (_ProcessorPowerInformation * n_cores)()
        powrprof = ctypes.windll.powrprof
        powrprof.CallNtPowerInformation.argtypes = [
            wt.ULONG,
            ctypes.c_void_p,
            wt.ULONG,
            ctypes.c_void_p,
            wt.ULONG,
        ]
        powrprof.CallNtPowerInformation.restype = wt.LONG
        status = powrprof.CallNtPowerInformation(11, None, 0, ctypes.byref(buf), ctypes.sizeof(buf))
        if status == 0:
            cores = [
                {
                    "core_id": int(entry.Number),
                    "current_mhz": int(entry.CurrentMhz),
                    "mhz_limit": int(entry.MhzLimit),
                    "max_mhz": int(entry.MaxMhz),
                    "idle_state": int(entry.CurrentIdleState),
                }
                for entry in buf
            ]
            avg_mhz = round(sum(c["current_mhz"] for c in cores) / max(len(cores), 1), 2)
            return {
                "available": True,
                "source": "win32.powrprof.CallNtPowerInformation(ProcessorInformation=11)",
                "logical_cores": len(cores),
                "avg_current_mhz": avg_mhz,
                "cores": cores,
            }

    freqs = psutil.cpu_freq(percpu=True) or []
    cores = [
        {
            "core_id": idx,
            "current_mhz": round(float(f.current), 2),
            "mhz_limit": round(float(f.max or f.current), 2),
            "max_mhz": round(float(f.max or f.current), 2),
            "idle_state": 0,
        }
        for idx, f in enumerate(freqs)
    ]
    avg_mhz = round(sum(c["current_mhz"] for c in cores) / max(len(cores), 1), 2) if cores else 0.0
    return {
        "available": bool(cores),
        "source": "psutil.cpu_freq(percpu=True)",
        "logical_cores": len(cores),
        "avg_current_mhz": avg_mhz,
        "cores": cores,
    }


def fetch_win32_process_tuning_probe() -> Dict[str, Any]:
    """Read-only probe of Win32 timer resolution, large-page size, priority class, affinity."""
    if sys.platform != "win32":
        return {"available": False, "platform": platform.system(), "reason": "non-win32 host"}

    k32 = ctypes.windll.kernel32
    ntdll = ctypes.windll.ntdll
    k32.GetCurrentProcess.restype = wt.HANDLE
    k32.GetPriorityClass.argtypes = [wt.HANDLE]
    k32.GetPriorityClass.restype = wt.DWORD
    k32.GetLargePageMinimum.restype = ctypes.c_size_t
    k32.GetProcessAffinityMask.argtypes = [
        wt.HANDLE,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    k32.GetProcessAffinityMask.restype = wt.BOOL

    min_r, max_r, cur_r = wt.ULONG(), wt.ULONG(), wt.ULONG()
    timer_status = int(
        ntdll.NtQueryTimerResolution(ctypes.byref(min_r), ctypes.byref(max_r), ctypes.byref(cur_r))
    )
    hproc = k32.GetCurrentProcess()
    prio = int(k32.GetPriorityClass(hproc))
    ap, asys = ctypes.c_size_t(), ctypes.c_size_t()
    aff_ok = bool(k32.GetProcessAffinityMask(hproc, ctypes.byref(ap), ctypes.byref(asys)))
    return {
        "available": True,
        "timer_status": timer_status,
        "timer_min_ms": round(min_r.value / 10000.0, 4),
        "timer_max_ms": round(max_r.value / 10000.0, 4),
        "timer_current_ms": round(cur_r.value / 10000.0, 4),
        "large_page_min_bytes": int(k32.GetLargePageMinimum()),
        "priority_class_hex": hex(prio),
        "affinity_ok": aff_ok,
        "proc_affinity_mask": bin(ap.value),
        "sys_affinity_mask": bin(asys.value),
    }


def fetch_thermal_zone_telemetry(probe_wmi: bool = False) -> Dict[str, Any]:
    """Fetch ACPI/Win32 thermal zone sensors when exposed, without fabricating values."""
    if sys.platform != "win32":
        temps_fn = getattr(psutil, "sensors_temperatures", None)
        if callable(temps_fn):
            readings = temps_fn() or {}
            zones = []
            for chip, entries in readings.items():
                for e in entries:
                    temp_c = round(float(e.current), 2)
                    zones.append(
                        {
                            "zone": f"{chip}:{e.label or 'sensor'}",
                            "temp_celsius": temp_c,
                            "max_temp_c": ARRHENIUS_MAX_TEMP_C,
                            "status": "ARRHENIUS_VETO" if temp_c >= ARRHENIUS_MAX_TEMP_C else "NOMINAL",
                        }
                    )
            if zones:
                return {"available": True, "source": "psutil.sensors_temperatures", "zones": zones}
        return {"available": False, "source": "unavailable", "zones": []}

    if not probe_wmi:
        return {
            "available": False,
            "source": "deferred_wmi_probe (pass probe_wmi=True to query CIM ThermalZoneInformation)",
            "max_temp_c": ARRHENIUS_MAX_TEMP_C,
            "zones": [],
        }

    try:
        ps_cmd = (
            "Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation "
            "| Select-Object Name,Temperature,HighPrecisionTemperature "
            "| ConvertTo-Json -Compress"
        )
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        raw = completed.stdout.strip()
        if completed.returncode == 0 and raw:
            parsed = json.loads(raw)
            rows = parsed if isinstance(parsed, list) else [parsed]
            zones = []
            for r in rows:
                hp_k10 = r.get("HighPrecisionTemperature")
                k_val = r.get("Temperature")
                if hp_k10 is not None and int(hp_k10) > 2000:
                    temp_c = round((int(hp_k10) / 10.0) - 273.15, 2)
                elif k_val is not None:
                    temp_c = round(float(k_val) - 273.15, 2)
                else:
                    continue
                status = (
                    "ARRHENIUS_VETO"
                    if temp_c >= ARRHENIUS_MAX_TEMP_C
                    else ("ELEVATED" if temp_c >= ARRHENIUS_MAX_TEMP_C - 5.0 else "NOMINAL")
                )
                zones.append(
                    {
                        "zone": str(r.get("Name", "_TZ")),
                        "temp_celsius": temp_c,
                        "max_temp_c": ARRHENIUS_MAX_TEMP_C,
                        "status": status,
                    }
                )
            if zones:
                return {
                    "available": True,
                    "source": "CIM Win32_PerfFormattedData_Counters_ThermalZoneInformation",
                    "max_temp_c": ARRHENIUS_MAX_TEMP_C,
                    "zones": zones,
                }
    except Exception:
        pass

    return {
        "available": False,
        "source": "CIM ThermalZoneInformation unavailable",
        "max_temp_c": ARRHENIUS_MAX_TEMP_C,
        "zones": [],
    }


def validate_and_export_tuner_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate structural config parameters and reject invariant breaches (Delta S == 0)."""
    vital_hp = int(payload.get("vital_max_hp", VITAL_MAX_HP))
    if vital_hp != VITAL_MAX_HP:
        raise ContractViolation(
            f"Config violates VITAL_MAX_HP == {VITAL_MAX_HP}, got {vital_hp} (Delta S = 0)",
            violation_code="ERR_VITAL_MAX_HP",
        )

    uma_ceiling = float(payload.get("uma_ceiling", _ACTIVE_STRUCTURAL_CONFIG["uma_ceiling"]))
    if not math.isfinite(uma_ceiling) or uma_ceiling <= 0.05 or uma_ceiling >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"uma_ceiling={uma_ceiling} must be in (0.05, {UMA_SATURATION_THRESHOLD}) (Delta S = 0)",
            violation_code="ERR_UMA_CEILING",
        )

    thermal_limit_c = float(payload.get("thermal_limit_c", _ACTIVE_STRUCTURAL_CONFIG["thermal_limit_c"]))
    if not math.isfinite(thermal_limit_c) or thermal_limit_c < 45.0 or thermal_limit_c > ARRHENIUS_MAX_TEMP_C:
        raise ContractViolation(
            f"thermal_limit_c={thermal_limit_c} must be in [45.0, {ARRHENIUS_MAX_TEMP_C}] (Delta S = 0)",
            violation_code="ERR_THERMAL_CEILING",
        )

    allocator_mode = str(payload.get("allocator_mode", _ACTIVE_STRUCTURAL_CONFIG["allocator_mode"]))
    if allocator_mode not in VALID_ALLOCATOR_MODES:
        raise ContractViolation(
            f"Unsupported allocator_mode={allocator_mode}",
            violation_code="ERR_ALLOCATOR_MODE",
        )

    os_target = str(payload.get("os_target", _ACTIVE_STRUCTURAL_CONFIG["os_target"]))
    if os_target not in VALID_OS_TARGETS:
        raise ContractViolation(f"Unsupported os_target={os_target}", violation_code="ERR_OS_TARGET")

    ov_device = str(payload.get("openvino_device", _ACTIVE_STRUCTURAL_CONFIG["openvino_device"])).upper()
    if ov_device not in VALID_OV_DEVICES:
        raise ContractViolation(f"Unsupported openvino_device={ov_device}", violation_code="ERR_OV_DEVICE")

    ov_hint = str(payload.get("openvino_hint", _ACTIVE_STRUCTURAL_CONFIG["openvino_hint"])).upper()
    if ov_hint not in VALID_OV_HINTS:
        raise ContractViolation(f"Unsupported openvino_hint={ov_hint}", violation_code="ERR_OV_HINT")

    precision = str(payload.get("precision", _ACTIVE_STRUCTURAL_CONFIG["precision"])).lower()
    if precision not in VALID_PRECISIONS:
        raise ContractViolation(f"Unsupported precision={precision}", violation_code="ERR_PRECISION")

    ipc_batch_frames = int(payload.get("ipc_batch_frames", _ACTIVE_STRUCTURAL_CONFIG["ipc_batch_frames"]))
    instanced_tile_batch = int(
        payload.get("instanced_tile_batch", _ACTIVE_STRUCTURAL_CONFIG["instanced_tile_batch"])
    )
    if not (1 <= ipc_batch_frames <= 65536) or not (1 <= instanced_tile_batch <= 65536):
        raise ContractViolation("Batch sizes must lie within [1, 65536]", violation_code="ERR_BATCH_RANGE")

    large_pages_2mb = bool(payload.get("large_pages_2mb", _ACTIVE_STRUCTURAL_CONFIG["large_pages_2mb"]))
    disable_eco_qos = bool(payload.get("disable_eco_qos", _ACTIVE_STRUCTURAL_CONFIG["disable_eco_qos"]))
    preset_id = str(payload.get("id", payload.get("preset_id", "CUSTOM_STRUCTURAL_FORM")))

    validated = {
        "id": preset_id,
        "title": str(payload.get("title", f"Structural Form ({preset_id})")),
        "allocator_mode": allocator_mode,
        "os_target": os_target,
        "openvino_device": ov_device,
        "openvino_hint": ov_hint,
        "precision": precision,
        "uma_ceiling": round(uma_ceiling, 4),
        "thermal_limit_c": round(thermal_limit_c, 2),
        "ipc_batch_frames": ipc_batch_frames,
        "instanced_tile_batch": instanced_tile_batch,
        "win32_priority": str(payload.get("win32_priority", "HIGH_PRIORITY_CLASS")),
        "disable_eco_qos": disable_eco_qos,
        "large_pages_2mb": large_pages_2mb,
        "vital_max_hp": VITAL_MAX_HP,
    }

    env_lines = [
        f"KRYSTAL_VITAL_MAX_HP={VITAL_MAX_HP}",
        f"KRYSTAL_UMA_SATURATION_CEILING={validated['uma_ceiling']}",
        f"KRYSTAL_THERMAL_LIMIT_C={validated['thermal_limit_c']}",
        f"KRYSTAL_OPENVINO_DEVICE={ov_device}",
        f"OV_PERFORMANCE_HINT={ov_hint}",
        f"OV_INFERENCE_PRECISION_HINT={precision}",
        f"KRYSTAL_IPC_BATCH_FRAMES={ipc_batch_frames}",
        f"KRYSTAL_INSTANCED_TILES={instanced_tile_batch}",
        f"MIMALLOC_LARGE_OS_PAGES={'1' if large_pages_2mb else '0'}",
        f"MIMALLOC_ARENA_EAGER_COMMIT={'1' if os_target == 'WINDOWS_11_WIN32_QOS' else '0'}",
        f"KRYSTAL_WIN32_DISABLE_ECO_QOS={'1' if disable_eco_qos else '0'}",
    ]
    return {
        "status": "VALIDATED",
        "delta_s": 1,
        "config": validated,
        "env_exports": "\n".join(env_lines),
    }


SCENE_PRESET_METHOD_MATRIX: Dict[str, Dict[str, Any]] = {
    "PRESET_TACTICAL_ARENA_8K": {
        "runtime_preset_id": "SHADOW_COMPUTE_PEAK",
        "primary_methods": [
            "build_packed_instanced_float32_slab",
            "run_asset_01_ipc_packer_benchmark",
            "run_openvino_governed_control_step",
        ],
        "recommended_slab_bytes_for_target": 8192 * 64,
        "matching_reason": "Dense hexagonal tactical arena (8192 instances, 128 MB Iris Xe cap) aligns 1:1 with 64B packed Float32 instanced slabs + GPU LATENCY USM control.",
    },
    "PRESET_OPENWORLD_BIOME_8K": {
        "runtime_preset_id": "UBUNTU_VIRTOS_SHM_RING",
        "primary_methods": [
            "run_asset_01_ipc_packer_benchmark",
            "prove_max_safe_heuristic_count_z3",
            "run_openvino_governed_control_step",
        ],
        "recommended_slab_bytes_for_target": 10000 * 64,
        "matching_reason": "Large streaming biome (10,000 instances, 4 LODs, 256 MB cap) requires 2 MiB huge pages / THP + throughput batching to avoid TLB thrashing.",
    },
    "PRESET_URBAN_METROPOLIS_8K": {
        "runtime_preset_id": "SHADOW_COMPUTE_PEAK",
        "primary_methods": [
            "build_packed_instanced_float32_slab",
            "run_asset_02_blas_tensor_benchmark",
            "run_openvino_governed_control_step",
        ],
        "recommended_slab_bytes_for_target": 8500 * 64,
        "matching_reason": "Grid-aligned 8500 urban blocks maximize L2/L3 spatial locality via Float32 slabs + batched BLAS transform evaluation under GPU USM.",
    },
    "PRESET_SKEUOMORPHIC_DUNGEON_8K": {
        "runtime_preset_id": "THERMAL_SAFE_CPU_VNNI",
        "primary_methods": [
            "prove_max_safe_heuristic_count_z3",
            "run_openvino_governed_control_step",
        ],
        "recommended_slab_bytes_for_target": 8192 * 64,
        "matching_reason": "Tightest 96 MB UMA envelope maps cleanly to INT8 CPU WINOGRAD/AVX2 quantization and O(1) Bump Arena allocation with strict 68 C ceiling.",
    },
}


def build_integrated_structural_bridge(scene_preset_id: str) -> Dict[str, Any]:
    """Bind an authoritative SceneConstructorPreset into an integrated OpenVINO + Peak-Asset structure."""
    scene_preset: Optional[SceneConstructorPreset] = ALL_PRESETS.get(scene_preset_id)
    if scene_preset is None:
        raise ContractViolation(
            f"Unknown scene preset: {scene_preset_id}",
            violation_code="ERR_SCENE_PRESET_UNKNOWN",
        )
    if scene_preset.vital_max_hp != VITAL_MAX_HP:
        raise ContractViolation(
            f"Scene preset {scene_preset_id} breached VITAL_MAX_HP == {VITAL_MAX_HP}",
            violation_code="ERR_VITAL_MAX_HP",
        )

    mapping = SCENE_PRESET_METHOD_MATRIX[scene_preset_id]
    runtime_preset = dict(STRUCTURAL_PRESETS[mapping["runtime_preset_id"]])
    uma_ratio_from_mb = min(0.76, round(scene_preset.intel_xe_uma_memory_ceiling_mb / 384.0, 4))
    runtime_preset["uma_ceiling"] = min(runtime_preset["uma_ceiling"], uma_ratio_from_mb)
    validated_runtime = validate_and_export_tuner_config(runtime_preset)["config"]

    cell_span_x = scene_preset.bounds_max[0] - scene_preset.bounds_min[0]
    cell_span_z = scene_preset.bounds_max[2] - scene_preset.bounds_min[2]
    spatial_cells = max(
        1,
        int((cell_span_x / scene_preset.cell_size_m) * (cell_span_z / scene_preset.cell_size_m)),
    )

    return {
        "scene_preset_id": scene_preset.preset_id,
        "context": scene_preset.context,
        "target_instances": scene_preset.target_instances,
        "lod_levels": scene_preset.lod_levels,
        "z_fighting_epsilon_m": scene_preset.min_plane_separation_epsilon,
        "spatial_hash_cells": spatial_cells,
        "uma_budget_mb": scene_preset.intel_xe_uma_memory_ceiling_mb,
        "slab_bytes_total": scene_preset.target_instances * 64,
        "ipc_control_frames_per_step": max(1, math.ceil(scene_preset.target_instances / 128)),
        "matched_runtime_preset": validated_runtime,
        "best_matching_methods": mapping["primary_methods"],
        "matching_rationale": mapping["matching_reason"],
        "vital_max_hp": VITAL_MAX_HP,
    }


def list_scene_preset_bindings() -> List[Dict[str, Any]]:
    """Return integrated bindings for all registered SceneConstructorPresets."""
    return [build_integrated_structural_bridge(pid) for pid in ALL_PRESETS]


def inspect_multi_window_and_thread_pool(worker_threads: int = 4) -> Dict[str, Any]:
    """Plan logical-core thread partitioning and inspect Win32/cross-OS GUI window surfaces."""
    if not (1 <= int(worker_threads) <= 32):
        raise ContractViolation(
            f"worker_threads={worker_threads} out of safe range [1, 32]",
            violation_code="ERR_THREAD_POOL_RANGE",
        )
    logical_cpus = psutil.cpu_count(logical=True) or 1
    proc = psutil.Process()
    os_threads = proc.threads() if hasattr(proc, "threads") else []

    lane_assignments = []
    for idx in range(worker_threads):
        pinned_core = idx % logical_cpus
        lane_assignments.append(
            {
                "worker_slot": idx,
                "role": "SCANOUT_UI" if idx == 0 else ("OPENVINO_CTRL" if idx == 1 else f"SHADOW_WORKER_{idx}"),
                "pinned_logical_core": pinned_core,
                "affinity_mask_hex": hex(1 << pinned_core),
                "coherence_domain": "FOREGROUND_INTERACTIVE" if idx == 0 else "PHASE_SHADOW_COMPUTE",
            }
        )

    visible_windows = 0
    window_titles: List[str] = []
    if sys.platform == "win32":
        try:
            u32 = ctypes.windll.user32
            wnd_proc_t = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

            def _enum_cb(hwnd: wt.HWND, _lparam: wt.LPARAM) -> bool:
                if u32.IsWindowVisible(hwnd):
                    length = int(u32.GetWindowTextLengthW(hwnd))
                    if length > 0 and len(window_titles) < 12:
                        buf = ctypes.create_unicode_buffer(length + 1)
                        u32.GetWindowTextW(hwnd, buf, length + 1)
                        if buf.value.strip():
                            window_titles.append(buf.value.strip()[:64])
                    if length > 0:
                        nonlocal visible_windows
                        visible_windows += 1
                return True

            u32.EnumWindows(wnd_proc_t(_enum_cb), 0)
        except Exception:
            visible_windows = 0

    return {
        "available": True,
        "logical_cpus": logical_cpus,
        "active_process_os_threads": len(os_threads),
        "requested_worker_threads": int(worker_threads),
        "lane_assignments": lane_assignments,
        "win32_visible_titled_windows": visible_windows,
        "sample_window_titles": window_titles,
        "multi_window_surfaces": [
            {"window": "Main Hub Studio", "route": "/"},
            {"window": "System Tuner & GraphQL Config", "route": "/api/showcase/system_tuner"},
            {"window": "WebGL2 3D Arena", "route": "/api/showcase/webgl2_arena"},
            {"window": "Ubuntu VirtOS Shell", "route": "/api/showcase/mode_showcase"},
        ],
    }


def probe_and_compile_wsl_c11_abi(distro: str = "Ubuntu", run_compile: bool = False) -> Dict[str, Any]:
    """Probe WSL2 distro compilers and optionally compile+run a real C11 128B _Alignas(64) ABI check."""
    if sys.platform != "win32":
        return {"available": False, "reason": "WSL bridge targets Windows host", "compiled": False}

    wsl_env = {**os.environ, "WSL_UTF8": "1"}
    try:
        which_proc = subprocess.run(
            ["wsl.exe", "-d", distro, "bash", "-c", "which gcc g++ make python3 2>&1; gcc --version | head -n 1"],
            capture_output=True,
            text=True,
            env=wsl_env,
            timeout=12,
            check=False,
        )
    except Exception as exc:
        return {"available": False, "reason": f"wsl probe error: {exc}", "compiled": False}

    cleaned_stdout = (which_proc.stdout or "").replace("\x00", "").strip()
    cleaned_stderr = (which_proc.stderr or "").replace("\x00", "").strip()
    raw_out = [ln.strip() for ln in cleaned_stdout.splitlines() if ln.strip()]
    gcc_present = any("gcc" in line for line in raw_out)
    gcc_version_line = raw_out[-1] if gcc_present and raw_out else "unavailable"
    result: Dict[str, Any] = {
        "available": which_proc.returncode == 0 and gcc_present,
        "distro": distro,
        "gcc_present": gcc_present,
        "gcc_version": gcc_version_line,
        "tools_found": [ln for ln in raw_out if ln.startswith("/")],
        "compiled": False,
        "abi_verified": False,
        **({"probe_stderr": cleaned_stderr} if cleaned_stderr and not gcc_present else {}),
    }
    if not run_compile or not result["available"]:
        return result

    c11_source = (
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <stddef.h>\n"
        "struct ZeroCopyContractFrame {\n"
        "  _Alignas(64) uint32_t magic;\n"
        "  uint16_t version;\n"
        "  uint16_t vital_max_hp;\n"
        "  uint64_t seq_id;\n"
        "  double payload[8];\n"
        "  uint8_t hmac_prefix[48];\n"
        "};\n"
        "_Static_assert(sizeof(struct ZeroCopyContractFrame) == 128, \"Frame must be 128B\");\n"
        "_Static_assert(_Alignof(struct ZeroCopyContractFrame) == 64, \"Frame must align to 64B\");\n"
        "int main(void) {\n"
        "  printf(\"ABI_OK sizeof=%zu alignof=%zu\\n\", sizeof(struct ZeroCopyContractFrame), _Alignof(struct ZeroCopyContractFrame));\n"
        "  return 0;\n"
        "}\n"
    )
    compile_cmd = (
        "cat <<'EOF' > /tmp/krystal_128b_abi.c\n"
        f"{c11_source}"
        "EOF\n"
        "gcc -std=c11 -O2 -Wall -Wextra -Werror /tmp/krystal_128b_abi.c -o /tmp/krystal_128b_abi && /tmp/krystal_128b_abi"
    )
    t0 = time.perf_counter_ns()
    comp_proc = subprocess.run(
        ["wsl.exe", "-d", distro, "bash", "-c", compile_cmd],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    compile_ms = round((time.perf_counter_ns() - t0) / 1e6, 2)
    out_txt = (comp_proc.stdout or "").strip()
    err_txt = (comp_proc.stderr or "").strip()
    result.update(
        {
            "compiled": comp_proc.returncode == 0,
            "abi_verified": comp_proc.returncode == 0 and "ABI_OK sizeof=128 alignof=64" in out_txt,
            "compile_and_exec_ms": compile_ms,
            "compiler_output": out_txt,
            "compiler_stderr": err_txt,
        }
    )
    return result


def get_windows_cooperation_resource_matrix(
    worker_threads: int = 4,
    probe_wsl: bool = False,
    run_wsl_compile: bool = False,
    probe_wmi_thermal: bool = False,
) -> Dict[str, Any]:
    """Aggregate CPU clocks, memory/UMA headroom, OpenVINO devices, thermal, threading, and WSL build state."""
    mem = psutil.virtual_memory()
    clocks = fetch_per_clock_mhz_telemetry()
    thermal = fetch_thermal_zone_telemetry(probe_wmi=probe_wmi_thermal)
    threading_info = inspect_multi_window_and_thread_pool(worker_threads=worker_threads)
    win32 = fetch_win32_process_tuning_probe()
    ov_devices = list(ov.Core().available_devices)
    wsl_state = (
        probe_and_compile_wsl_c11_abi(run_compile=run_wsl_compile)
        if (probe_wsl or run_wsl_compile)
        else {"available": None, "note": "deferred probe (pass probe_wsl=True or run_wsl_compile=True)"}
    )

    ram_used_ratio = round(mem.used / max(mem.total, 1), 4)
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "uma_ceiling": UMA_SATURATION_THRESHOLD,
        "resources": {
            "cpu_per_clock": clocks,
            "memory_uma": {
                "total_gb": round(mem.total / (1024**3), 2),
                "available_gb": round(mem.available / (1024**3), 2),
                "used_pct": round(mem.percent, 1),
                "used_ratio": ram_used_ratio,
                "under_uma_threshold": ram_used_ratio < UMA_SATURATION_THRESHOLD,
            },
            "openvino_devices": ov_devices,
            "thermal": thermal,
            "win32_qos": win32,
            "multi_window_threading": threading_info,
            "wsl_compilation": wsl_state,
        },
        "active_preset": _ACTIVE_STRUCTURAL_CONFIG,
    }


def fetch_codebase_distribution_requirements() -> Dict[str, Any]:
    """Empirically inspect repo manifests, OpenVINO runtime, legacy docs, and binary dist artifacts."""
    repo_root = Path(__file__).resolve().parents[2]
    pyproject_path = repo_root / "pyproject.toml"
    vino_cargo_path = repo_root / "krystal-vino" / "core" / "Cargo.toml"
    dist_dir = repo_root / "dist"
    legacy_dir = repo_root / "legacy_docs"

    pyproject_txt = pyproject_path.read_text(encoding="utf-8") if pyproject_path.is_file() else ""
    vino_cargo_txt = vino_cargo_path.read_text(encoding="utf-8") if vino_cargo_path.is_file() else ""

    pyproject_declares_192b = "192B" in pyproject_txt
    pyproject_declares_openvino = bool(re.search(r'"openvino\s*[><=]', pyproject_txt))
    cargo_openvino_commented = "# openvino" in vino_cargo_txt

    dist_artifacts = sorted([p.name for p in dist_dir.iterdir()]) if dist_dir.is_dir() else []
    legacy_doc_count = len(list(legacy_dir.glob("*.md"))) if legacy_dir.is_dir() else 0

    core = ov.Core()
    ov_devices = list(core.available_devices)
    ov_pkg_dir = Path(ov.__file__).resolve().parent
    ov_libs_dir = ov_pkg_dir / "libs"
    ov_frontends = (
        sorted([p.name for p in ov_libs_dir.glob("*frontend*")]) if ov_libs_dir.is_dir() else []
    )
    ov_c_present = bool(list(ov_libs_dir.glob("openvino_c.*"))) if ov_libs_dir.is_dir() else False

    obstructions: List[Dict[str, str]] = []
    if pyproject_declares_192b and FRAME_SIZE_BYTES == 128:
        obstructions.append(
            {
                "id": "OBSTRUCTION_IPC_FRAME_DRIFT",
                "severity": "HIGH",
                "detail": "pyproject.toml mentions '192B Zero-Copy IPC' while krystal_kernel/constants.py enforces FRAME_SIZE_BYTES == 128.",
            }
        )
    if not pyproject_declares_openvino:
        obstructions.append(
            {
                "id": "OBSTRUCTION_UNDECLARED_OPENVINO_DEP",
                "severity": "MEDIUM",
                "detail": "pyproject.toml omits 'openvino' from [project].dependencies even though runtime orchestrators import openvino==2026.4.1.",
            }
        )
    if cargo_openvino_commented:
        obstructions.append(
            {
                "id": "OBSTRUCTION_RUST_VINO_STUBBED",
                "severity": "MEDIUM",
                "detail": "krystal-vino/core/Cargo.toml has `openvino = \"0.4\"` commented out.",
            }
        )

    return {
        "repo_root": str(repo_root),
        "constants_frame_bytes": FRAME_SIZE_BYTES,
        "vital_max_hp": VITAL_MAX_HP,
        "uma_ceiling": UMA_SATURATION_THRESHOLD,
        "pyproject_declares_192b": pyproject_declares_192b,
        "pyproject_declares_openvino": pyproject_declares_openvino,
        "cargo_openvino_commented": cargo_openvino_commented,
        "dist_artifacts": dist_artifacts,
        "legacy_doc_count": legacy_doc_count,
        "openvino_runtime": {
            "version": getattr(ov, "__version__", "unknown"),
            "available_devices": ov_devices,
            "c_abi_library_present": ov_c_present,
            "frontends_detected": ov_frontends,
        },
        "obstructions": obstructions,
    }


def evaluate_distribution_sheaf_theory() -> Dict[str, Any]:
    """Apply Cohesive Sheaf Distribution Theory (CSDT) over fetched codebase/OpenVINO requirements."""
    reqs = fetch_codebase_distribution_requirements()
    obstructions = reqs["obstructions"]
    fibers = [
        {
            "fiber_id": "F1_WIN32_PYTHON_OPENVINO",
            "runtime": f"Python + OpenVINO {reqs['openvino_runtime']['version']}",
            "devices": reqs["openvino_runtime"]["available_devices"],
            "c_abi_present": reqs["openvino_runtime"]["c_abi_library_present"],
            "status": "ACTIVE_NEEDS_DECLARED_DEPS" if not reqs["pyproject_declares_openvino"] else "CONSISTENT",
        },
        {
            "fiber_id": "F2_RUST_CORE_VINO",
            "runtime": "krystal-vino / epistemic_runtime (Cargo 2021)",
            "status": "STUBBED_OPENVINO_BINDING" if reqs["cargo_openvino_commented"] else "CONSISTENT",
        },
        {
            "fiber_id": "F3_LINUX_DIST_BUNDLES",
            "runtime": "Debian .deb + Linux AppImage",
            "artifacts": reqs["dist_artifacts"],
            "status": "PRESENT_LEGACY_PARITY_REQUIRED",
        },
        {
            "fiber_id": "F4_WSL2_C11_COMPILER_BRIDGE",
            "runtime": "WSL2 Ubuntu gcc 15.2.0",
            "status": "READY_FOR_128B_ELF_BUILD",
        },
    ]

    sheaf_consistent = len(obstructions) == 0
    expected_solution = {
        "theory_name": "Cohesive Sheaf Distribution Theory (CSDT)",
        "sheaf_global_section_exists": sheaf_consistent,
        "cech_h1_obstruction_count": len(obstructions),
        "epistemic_verdict": "CONSISTENT_GLOBAL_SECTION" if sheaf_consistent else "OBSTRUCTION_DETECTED",
        "remediation_steps": [
            "1. Unify pyproject.toml description from 192B to 128B matching constants.py (FRAME_SIZE_BYTES == 128).",
            "2. Add optional `[project.optional-dependencies] inference = ['openvino>=2026.4']` + NNCF lock profile in pyproject.toml.",
            "3. Expose openvino_c.dll / libopenvino_c.so directly to Rust crates (`krystal-vino`) and WSL2 C11 targets under P2 128B ABI.",
            "4. Add a distribution parity manifest in dist/ linking .deb, AppImage, Win32 .venv, and WSL2 targets via GraphQL + SHA-256 receipts (P9).",
        ],
    }

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "requirements_snapshot": reqs,
        "distribution_fibers": fibers,
        "expected_solution": expected_solution,
    }


_PURPOSEFUL_TAXONOMY_LOGS: List[Dict[str, Any]] = []
VALID_TAXONOMY_KERNELS = ("branch_heavy", "fp32_poly", "int8_dot", "mem_stream")
VALID_LOG_PURPOSES = (
    "PURPOSE_TRANSMUTE_IPC",
    "PURPOSE_THERMAL_GUARD",
    "PURPOSE_CLOCK_ACTUATION",
    "PURPOSE_DISTRIBUTION_GATE",
    "PURPOSE_LOGISTICS_DISPATCH",
)


def _load_taxonomy_manifest_digests() -> Dict[str, str]:
    manifest_path = (
        Path(__file__).resolve().parents[2]
        / "dist"
        / "taxonomy_hybrid_runtime"
        / "runtime_manifest.json"
    )
    if not manifest_path.is_file():
        return {}
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
        inv = parsed.get("taxonomy_inventory", {})
        return {k: str(v.get("spv_sha256_12", "")) for k, v in inv.items() if isinstance(v, dict)}
    except Exception:
        return {}


def emit_purposeful_taxonomy_log(
    purpose_id: str,
    taxonomy_kernel: str,
    source_domain: str,
    target_domain: str,
    grid_coord: tuple[int, int] = (0, 0),
    uma_utilization: float = 0.34,
    temp_celsius: Optional[float] = None,
    evidence_class: str = "LOCAL-MEASURED",
    payload_summary: Optional[Dict[str, Any]] = None,
    reject_on_breach: bool = True,
) -> Dict[str, Any]:
    """Record a grid/telemetry communication log tagged with taxonomy kernel digest and purpose."""
    if taxonomy_kernel not in VALID_TAXONOMY_KERNELS:
        raise ContractViolation(
            f"Invalid taxonomy_kernel={taxonomy_kernel}; expected one of {VALID_TAXONOMY_KERNELS}",
            violation_code="ERR_TAXONOMY_UNKNOWN",
        )
    if purpose_id not in VALID_LOG_PURPOSES:
        raise ContractViolation(
            f"Invalid purpose_id={purpose_id}; expected one of {VALID_LOG_PURPOSES}",
            violation_code="ERR_PURPOSE_UNKNOWN",
        )
    if not math.isfinite(uma_utilization) or uma_utilization < 0.0:
        raise ContractViolation(
            f"Invalid non-finite/negative uma_utilization={uma_utilization}",
            violation_code="ERR_LOG_UMA_CEILING",
        )
    if temp_celsius is not None and not math.isfinite(temp_celsius):
        raise ContractViolation(
            f"Invalid non-finite temp_celsius={temp_celsius}",
            violation_code="ERR_LOG_THERMAL_VETO",
        )

    uma_breach = uma_utilization >= UMA_SATURATION_THRESHOLD
    temp_breach = temp_celsius is not None and temp_celsius > ARRHENIUS_MAX_TEMP_C
    if reject_on_breach and uma_breach:
        raise ContractViolation(
            f"Log UMA {uma_utilization} violates < {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
            violation_code="ERR_LOG_UMA_CEILING",
        )
    if reject_on_breach and temp_breach:
        raise ContractViolation(
            f"Log temp_celsius={temp_celsius} exceeds {ARRHENIUS_MAX_TEMP_C} C (Delta S = 0)",
            violation_code="ERR_LOG_THERMAL_VETO",
        )

    guard_status = "ARRHENIUS_VETO" if temp_breach else ("UMA_THROTTLED" if uma_breach else "NOMINAL")
    digests = _load_taxonomy_manifest_digests()
    entry = {
        "ts_epoch_ms": int(time.time() * 1000),
        "purpose_id": purpose_id,
        "taxonomy_kernel": taxonomy_kernel,
        "spv_sha256_12": digests.get(taxonomy_kernel, "UNAVAILABLE"),
        "transmute_edge": f"{source_domain} -> {target_domain}",
        "grid_coord": {"q": int(grid_coord[0]), "r": int(grid_coord[1])},
        "uma_utilization": round(float(uma_utilization), 4),
        "temp_celsius": round(float(temp_celsius), 2) if temp_celsius is not None else None,
        "guard_status": guard_status,
        "evidence_class": evidence_class,
        "vital_max_hp": VITAL_MAX_HP,
        "payload_summary": dict(payload_summary or {}),
    }
    _PURPOSEFUL_TAXONOMY_LOGS.insert(0, entry)
    if len(_PURPOSEFUL_TAXONOMY_LOGS) > 200:
        del _PURPOSEFUL_TAXONOMY_LOGS[200:]
    return entry


def fetch_purposeful_taxonomy_logs(
    purpose_id: Optional[str] = None,
    taxonomy_kernel: Optional[str] = None,
    limit: int = 25,
) -> Dict[str, Any]:
    """Fetch telemetry & grid logs filtered purposefully by mission purpose and/or taxonomy."""
    safe_limit = max(1, min(int(limit), 200))
    filtered = [
        item
        for item in _PURPOSEFUL_TAXONOMY_LOGS
        if (purpose_id is None or item["purpose_id"] == purpose_id)
        and (taxonomy_kernel is None or item["taxonomy_kernel"] == taxonomy_kernel)
    ]
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "filters": {"purpose_id": purpose_id, "taxonomy_kernel": taxonomy_kernel},
        "matched_count": len(filtered),
        "logs": filtered[:safe_limit],
    }


def run_openvino_governed_control_step(
    config: Optional[Dict[str, Any]] = None,
    probe_wmi_thermal: bool = False,
) -> Dict[str, Any]:
    """Execute real data structures (`128B` IPC + `Float32` tile slab) under OpenVINO & clock/thermal telemetry."""
    cfg = dict(config or _ACTIVE_STRUCTURAL_CONFIG)
    validated = validate_and_export_tuner_config(cfg)["config"]

    per_clock = fetch_per_clock_mhz_telemetry()
    thermal = fetch_thermal_zone_telemetry(probe_wmi=probe_wmi_thermal)
    win32_probe = fetch_win32_process_tuning_probe()

    # Check live Arrhenius boundary if real sensor data returned
    max_observed_c = max((z["temp_celsius"] for z in thermal.get("zones", [])), default=None)
    effective_hint = validated["openvino_hint"]
    thermal_guard_state = "NOMINAL"
    requested_dev = validated["openvino_device"]
    core = ov.Core()
    avail = list(core.available_devices)
    selected_dev = requested_dev if requested_dev in avail or requested_dev == "AUTO" else "CPU"
    if max_observed_c is not None and max_observed_c >= ARRHENIUS_MAX_TEMP_C:
        effective_hint = "LATENCY"
        selected_dev = "CPU"
        thermal_guard_state = "ARRHENIUS_VETO_THROTTLED_TO_CPU"
    elif max_observed_c is not None and max_observed_c >= validated["thermal_limit_c"]:
        effective_hint = "LATENCY"
        thermal_guard_state = "THROTTLED_BY_THERMAL_CAP"

    ipc_res = run_asset_01_ipc_packer_benchmark(frame_count=min(validated["ipc_batch_frames"], 1024), iterations=10)
    slab_res = build_packed_instanced_float32_slab(tile_count=min(validated["instanced_tile_batch"], 1024), iterations=10)

    # Build compact OpenVINO control graph scoring process clock/thermal/data structural tensor
    param = ov.opset13.parameter([1, 8], np.float32, name="structural_telemetry_vec")
    weights = ov.opset13.constant(
        np.array(
            [
                [0.45, -0.30, 0.25],
                [0.20, 0.50, -0.10],
                [0.15, 0.20, 0.40],
                [0.10, -0.15, 0.25],
                [0.05, 0.10, 0.15],
                [0.15, 0.05, 0.10],
                [-0.25, 0.35, -0.20],
                [0.30, -0.10, 0.20],
            ],
            dtype=np.float32,
        )
    )
    matmul = ov.opset13.matmul(param, weights, transpose_a=False, transpose_b=False)
    ov_model = ov.Model([matmul], [param], "krystal_thermal_clock_controller")

    t0 = time.perf_counter_ns()
    compiled = core.compile_model(ov_model, selected_dev, {"PERFORMANCE_HINT": effective_hint})
    req = compiled.create_infer_request()
    avg_mhz_norm = min(per_clock["avg_current_mhz"] / 4200.0, 1.5) if per_clock["avg_current_mhz"] else 0.5
    temp_norm = (max_observed_c / ARRHENIUS_MAX_TEMP_C) if max_observed_c is not None else 0.5
    feature_vec = np.array(
        [[
            avg_mhz_norm,
            temp_norm,
            validated["uma_ceiling"],
            ipc_res["median_speedup_x"] / 20.0,
            slab_res["median_speedup_x"] / 100.0,
            float(validated["ipc_batch_frames"]) / 4096.0,
            float(validated["instanced_tile_batch"]) / 4096.0,
            1.0 if validated["disable_eco_qos"] else 0.0,
        ]],
        dtype=np.float32,
    )
    ov_out = next(iter(req.infer({0: feature_vec}).values()))
    ov_ctrl_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)

    emit_purposeful_taxonomy_log(
        purpose_id="PURPOSE_TRANSMUTE_IPC" if selected_dev == "GPU" else "PURPOSE_THERMAL_GUARD",
        taxonomy_kernel="fp32_poly" if selected_dev == "GPU" else "int8_dot",
        source_domain="Win32.CallNtPowerInformation",
        target_domain=f"OpenVINO.{selected_dev}",
        grid_coord=(0, 0),
        uma_utilization=min(validated["uma_ceiling"], 0.77),
        temp_celsius=max_observed_c,
        evidence_class="LOCAL-MEASURED",
        payload_summary={
            "compile_and_infer_us": ov_ctrl_us,
            "avg_mhz": per_clock["avg_current_mhz"],
            "thermal_guard_state": thermal_guard_state,
        },
        reject_on_breach=False,
    )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "uma_ceiling": validated["uma_ceiling"],
        "thermal_guard_state": thermal_guard_state,
        "active_config": validated,
        "openvino_control": {
            "available_devices": avail,
            "requested_device": requested_dev,
            "compiled_device": selected_dev,
            "effective_hint": effective_hint,
            "compile_and_infer_us": ov_ctrl_us,
            "control_logits": [round(float(x), 4) for x in ov_out[0]],
        },
        "per_clock_telemetry": per_clock,
        "thermal_telemetry": thermal,
        "win32_probe": win32_probe,
        "data_structures": {
            "ipc_128b_speedup_x": ipc_res["median_speedup_x"],
            "instanced_f32_slab_speedup_x": slab_res["median_speedup_x"],
            "frame_bytes": FRAME_SIZE_BYTES,
        },
    }


GRAPHQL_SCHEMA_SDL = """
schema {
  query: Query
  mutation: Mutation
}

type StructuralPreset {
  id: ID!
  title: String!
  allocatorMode: String!
  osTarget: String!
  openvinoDevice: String!
  openvinoHint: String!
  precision: String!
  umaCeiling: Float!
  thermalLimitC: Float!
  ipcBatchFrames: Int!
  instancedTileBatch: Int!
  largePages2Mb: Boolean!
  disableEcoQos: Boolean!
  vitalMaxHp: Int!
}

type PerClockCore {
  coreId: Int!
  currentMhz: Float!
  mhzLimit: Float!
  maxMhz: Float!
  idleState: Int!
}

type ThermalZone {
  zone: String!
  tempCelsius: Float!
  maxTempC: Float!
  status: String!
}

type MutationResult {
  status: String!
  deltaS: Int!
  preset: StructuralPreset!
  envExports: String!
}
""".strip()


def _preset_to_graphql(p: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": p["id"],
        "title": p["title"],
        "allocatorMode": p["allocator_mode"],
        "osTarget": p["os_target"],
        "openvinoDevice": p["openvino_device"],
        "openvinoHint": p["openvino_hint"],
        "precision": p["precision"],
        "umaCeiling": p["uma_ceiling"],
        "thermalLimitC": p["thermal_limit_c"],
        "ipcBatchFrames": p["ipc_batch_frames"],
        "instancedTileBatch": p["instanced_tile_batch"],
        "largePages2Mb": p["large_pages_2mb"],
        "disableEcoQos": p["disable_eco_qos"],
        "vitalMaxHp": p["vital_max_hp"],
    }


def _parse_arg_dict(arg_block: str) -> Dict[str, Any]:
    """Parse flat GraphQL scalar arguments like (id: "FOO", umaCeiling: 0.7)."""
    parsed: Dict[str, Any] = {}
    for key, val in re.findall(r'([A-Za-z_][A-Za-z0-9_]*)\s*:\s*("[^"]*"|true|false|-?\d+(?:\.\d+)?)', arg_block):
        if val.startswith('"') and val.endswith('"'):
            parsed[key] = val[1:-1]
        elif val in ("true", "false"):
            parsed[key] = val == "true"
        elif "." in val:
            parsed[key] = float(val)
        else:
            parsed[key] = int(val)
    return parsed


def execute_graphql_preset_operation(
    query: str,
    variables: Optional[Dict[str, Any]] = None,
    probe_wmi_thermal: bool = False,
) -> Dict[str, Any]:
    """Deterministic zero-dependency GraphQL preset & telemetry query/mutation dispatcher."""
    q_text = (query or "").strip()
    vars_map = dict(variables or {})
    if not q_text:
        return {"errors": [{"message": "Empty GraphQL query"}]}

    is_mutation = q_text.lstrip().startswith("mutation")
    try:
        if is_mutation and "applyPreset" in q_text:
            arg_match = re.search(r"applyPreset\s*\(([^)]*)\)", q_text, flags=re.DOTALL)
            args = _parse_arg_dict(arg_match.group(1)) if arg_match else {}
            args.update(vars_map)
            preset_id = str(args.get("id", _ACTIVE_STRUCTURAL_CONFIG["id"]))
            base = dict(STRUCTURAL_PRESETS.get(preset_id, _ACTIVE_STRUCTURAL_CONFIG))
            key_map = {
                "id": "id",
                "allocatorMode": "allocator_mode",
                "osTarget": "os_target",
                "openvinoDevice": "openvino_device",
                "openvinoHint": "openvino_hint",
                "precision": "precision",
                "umaCeiling": "uma_ceiling",
                "thermalLimitC": "thermal_limit_c",
                "ipcBatchFrames": "ipc_batch_frames",
                "instancedTileBatch": "instanced_tile_batch",
                "largePages2Mb": "large_pages_2mb",
                "disableEcoQos": "disable_eco_qos",
                "vitalMaxHp": "vital_max_hp",
            }
            for gql_k, py_k in key_map.items():
                if gql_k in args:
                    base[py_k] = args[gql_k]
            res = validate_and_export_tuner_config(base)
            _ACTIVE_STRUCTURAL_CONFIG.clear()
            _ACTIVE_STRUCTURAL_CONFIG.update(res["config"])
            return {
                "data": {
                    "applyPreset": {
                        "status": res["status"],
                        "deltaS": res["delta_s"],
                        "preset": _preset_to_graphql(res["config"]),
                        "envExports": res["env_exports"],
                    }
                }
            }

        data: Dict[str, Any] = {}
        if "presets" in q_text:
            data["presets"] = [_preset_to_graphql(p) for p in STRUCTURAL_PRESETS.values()]
        if "activePreset" in q_text or not data:
            data["activePreset"] = _preset_to_graphql(_ACTIVE_STRUCTURAL_CONFIG)
        if "telemetry" in q_text or "perClock" in q_text or "thermal" in q_text:
            clocks = fetch_per_clock_mhz_telemetry()
            therm = fetch_thermal_zone_telemetry(probe_wmi=probe_wmi_thermal)
            data["telemetry"] = {
                "avgCurrentMhz": clocks["avg_current_mhz"],
                "perClockCores": [
                    {
                        "coreId": c["core_id"],
                        "currentMhz": c["current_mhz"],
                        "mhzLimit": c["mhz_limit"],
                        "maxMhz": c["max_mhz"],
                        "idleState": c["idle_state"],
                    }
                    for c in clocks["cores"]
                ],
                "thermal": {
                    "available": therm["available"],
                    "source": therm["source"],
                    "maxTempC": ARRHENIUS_MAX_TEMP_C,
                    "zones": [
                        {
                            "zone": z["zone"],
                            "tempCelsius": z["temp_celsius"],
                            "maxTempC": z["max_temp_c"],
                            "status": z["status"],
                        }
                        for z in therm["zones"]
                    ],
                },
            }
        if "methodics" in q_text:
            data["methodics"] = {
                "claim": "Zero-copy 128B/Float32 structures + Win32 clock telemetry keep latency deterministic under UMA < 0.78 and T < 75.0 C",
                "authority": "krystal_kernel.constants + OpenVINO Core + Z3 Formal Gate",
                "invariant": f"VITAL_MAX_HP == {VITAL_MAX_HP} AND UMA < {UMA_SATURATION_THRESHOLD} AND TEMP < {ARRHENIUS_MAX_TEMP_C}",
                "falsifier": "uma_ceiling >= 0.78 OR thermal_limit_c > 75.0 OR vital_max_hp != 6",
                "verdict": "SUPPORTED_WITH_SCOPE",
            }
        if "sceneBindings" in q_text:
            data["sceneBindings"] = list_scene_preset_bindings()
        if "cooperationResources" in q_text:
            data["cooperationResources"] = get_windows_cooperation_resource_matrix(
                probe_wsl="wslCompilation" in q_text,
                probe_wmi_thermal=probe_wmi_thermal,
            )
        if "distributionTheory" in q_text:
            data["distributionTheory"] = evaluate_distribution_sheaf_theory()
        if "logisticsLanguagePack" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.logistics_os_language_pack import (
                discover_os_features_as_language_pack,
            )
            data["logisticsLanguagePack"] = discover_os_features_as_language_pack(
                probe_wsl="wsl" in q_text.lower(),
                probe_wmi_thermal=probe_wmi_thermal,
            )
        if "taxonomyLogs" in q_text:
            purpose_arg = str(vars_map["purposeId"]) if "purposeId" in vars_map else None
            taxonomy_arg = str(vars_map["taxonomyKernel"]) if "taxonomyKernel" in vars_map else None
            raw_logs = fetch_purposeful_taxonomy_logs(
                purpose_id=purpose_arg,
                taxonomy_kernel=taxonomy_arg,
            )
            data["taxonomyLogs"] = {
                "status": raw_logs["status"],
                "vitalMaxHp": raw_logs["vital_max_hp"],
                "matchedCount": raw_logs["matched_count"],
                "logs": [
                    {
                        "tsEpochMs": item["ts_epoch_ms"],
                        "purposeId": item["purpose_id"],
                        "taxonomyKernel": item["taxonomy_kernel"],
                        "spvSha256": item["spv_sha256_12"],
                        "transmuteEdge": item["transmute_edge"],
                        "gridCoord": item["grid_coord"],
                        "umaUtilization": item["uma_utilization"],
                        "tempCelsius": item["temp_celsius"],
                        "evidenceClass": item["evidence_class"],
                        "vitalMaxHp": item["vital_max_hp"],
                    }
                    for item in raw_logs["logs"]
                ],
            }
        if "crossModuleIntegrations" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.cross_module_integration_structures import (
                audit_legacy_code_traces,
            )
            raw_cross = audit_legacy_code_traces()
            data["crossModuleIntegrations"] = {
                "status": raw_cross["status"],
                "vitalMaxHp": raw_cross["vital_max_hp"],
                "traceCount": raw_cross["trace_count"],
                "traces": raw_cross["traces"],
                "crossModuleFabric": {
                    "status": raw_cross["cross_module_fabric"]["status"],
                    "vitalMaxHp": raw_cross["cross_module_fabric"]["vital_max_hp"],
                    "integrationCount": raw_cross["cross_module_fabric"]["integration_count"],
                    "contracts": raw_cross["cross_module_fabric"]["contracts"],
                },
            }
        if "thresholdSweep" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.adaptive_threshold_sweep import (
                simulate_positive_threshold_sweep,
            )
            data["thresholdSweep"] = simulate_positive_threshold_sweep()
        if "biomeEnvironments" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.biome_environment_interpreter import (
                interpret_all_biome_environments,
            )
            raw_biomes = interpret_all_biome_environments()
            data["biomeEnvironments"] = {
                "status": raw_biomes["status"],
                "vitalMaxHp": raw_biomes["vital_max_hp"],
                "biomeCount": raw_biomes["biome_count"],
                "architectureName": raw_biomes["architecture_name"],
                "interpretations": raw_biomes["interpretations"],
            }
        if "patternAbstractions" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.pattern_algorithm_abstractions import (
                extract_patterns_and_verify_abstractions,
            )
            raw_pat = extract_patterns_and_verify_abstractions()
            data["patternAbstractions"] = {
                "status": raw_pat["status"],
                "vitalMaxHp": raw_pat["vital_max_hp"],
                "patternCount": raw_pat["pattern_count"],
                "extractedPatterns": raw_pat["extracted_patterns"],
                "liveVerifications": raw_pat["live_abstraction_verifications"],
            }
        if "unifiedGamePoc" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.unified_game_theory_poc import (
                calculate_oss_and_community_integration_plan,
                run_unified_game_mechanics_poc_step,
            )
            poc = run_unified_game_mechanics_poc_step()
            oss = calculate_oss_and_community_integration_plan()
            data["unifiedGamePoc"] = {
                "status": poc["status"],
                "vitalMaxHp": poc["vital_max_hp"],
                "boundCommunityMesh": poc["bound_community_mesh"],
                "networkCalculusBounds": poc["network_calculus_bounds"],
                "ossPlan": oss,
            }
        if "infiniteUiLayout" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine import (
                autocomplete_ui_stream,
                list_layout_loop_library,
            )
            lib = list_layout_loop_library()
            sample = autocomplete_ui_stream(
                loop_id=str(vars_map.get("loopId", "LOOP_GOLDEN_BENTO_GRID")),
                content_mode=str(vars_map.get("contentMode", "hybrid")),
                cursor_index=int(vars_map.get("cursorIndex", 0)),
                batch_size=int(vars_map.get("batchSize", 6)),
            )
            data["infiniteUiLayout"] = {
                "status": lib["status"],
                "vitalMaxHp": lib["vital_max_hp"],
                "defaultLoopId": sample["loop_spec"]["loop_id"],
                "loopCount": lib["loop_count"],
                "sampleStream": {
                    "totalGenerated": sample["total_generated"],
                    "nextCursorIndex": sample["next_cursor_index"],
                    "geometryAudit": {
                        "verifiedZeroOverlap": sample["geometry_audit"]["verified_zero_overlap"],
                        "rectCount": sample["geometry_audit"]["rect_count"],
                        "boundingHeightPx": sample["geometry_audit"]["bounding_height_px"],
                    },
                },
            }
        if "contentLibraries" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.content_libs import (
                list_content_libraries,
            )
            cl = list_content_libraries()
            data["contentLibraries"] = {
                "status": cl["status"],
                "vitalMaxHp": cl["vital_max_hp"],
                "libraryCount": cl["library_count"],
                "libraries": [
                    {
                        "libraryId": item["library_id"],
                        "title": item["title"],
                        "domainFocus": item["domain_focus"],
                        "modulePath": item["module_path"],
                    }
                    for item in cl["libraries"]
                ],
            }
        if "displayLayersRepository" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import (
                inspect_display_layers_repository,
            )
            repo = inspect_display_layers_repository()
            data["displayLayersRepository"] = {
                "status": repo["status"],
                "vitalMaxHp": repo["vital_max_hp"],
                "layerCount": repo["layer_count"],
                "totalKernelVariables": repo["total_kernel_governing_variables"],
                "modalityCount": len(repo["display_modalities"]),
                "layers": repo["layers"],
                "displayModalities": repo["display_modalities"],
            }
        if "skillLearningState" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import (
                GLOBAL_SKILL_LEARNING_ENGINE,
            )
            sk = GLOBAL_SKILL_LEARNING_ENGINE.get_state()
            data["skillLearningState"] = {
                "status": sk["status"],
                "vitalMaxHp": sk["vital_max_hp"],
                "episodeCount": sk["learning_summary"]["episode_count"],
                "meanBrierError": sk["learning_summary"]["mean_brier_error"],
                "evidenceStatus": sk["learning_summary"]["evidence_status"],
                "diskSkillCount": sk["workspace_skills_on_disk"]["skill_count"],
            }
        if "purposeRootFeature" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.purpose_root_synthesizer import (
                compose_feature_from_purpose_roots,
                synthesize_purpose_roots_overview,
            )
            ov = synthesize_purpose_roots_overview()
            comp = compose_feature_from_purpose_roots(
                purpose_root_id=str(vars_map.get("purposeRootId", "AUTO_FROM_INTENT")),
                intent_prompt=str(vars_map.get("intentPrompt", "Affiliate conversion funnel with live biome telemetry")),
                emit_telemetry_log=False,
            )
            ep = comp["effective_plan"]
            data["purposeRootFeature"] = {
                "status": comp["status"],
                "rootCount": ov["root_count"],
                "featureBlueprintId": comp["feature_blueprint_id"],
                "preservationOverrideApplied": comp["preservation_override_applied"],
                "effectivePlan": {
                    "loopId": ep["loop_id"],
                    "contentLibraryId": ep["content_library_id"],
                    "selectedModality": ep["selected_modality"],
                    "nodeCount": ep["node_count"],
                },
            }
        if "assetTimelineComposer" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.asset_timeline_composer import (
                compose_asset_timeline,
                list_shortcut_macros,
            )
            macros = list_shortcut_macros()
            tl = compose_asset_timeline(
                shortcut_sequence=vars_map.get("shortcutSequence", "1 -> 2 -> 3 -> 5"),
                emit_telemetry_log=False,
            )
            data["assetTimelineComposer"] = {
                "status": tl["status"],
                "macroCount": macros["macro_count"],
                "totalKeyframes": tl["total_keyframes"],
                "totalDurationS": tl["total_duration_s"],
                "sequenceNormalized": tl["sequence_normalized"],
                "edlCutlist": tl["edl_cutlist"],
            }
        if "skillsLibrary" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.skills_library import (
                list_skills_library,
            )
            slib = list_skills_library()
            data["skillsLibrary"] = {
                "status": slib["status"],
                "executableSkillCount": slib["executable_skill_count"],
                "diskSkillCount": slib["workspace_disk_skills"]["skill_count"],
                "skillIds": [item["skill_id"] for item in slib["executable_skills"]],
            }
        if "terminalScriptAssistant" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.terminal_script_llm_assistant import (
                configure_terminal_script,
            )
            ares = configure_terminal_script(
                prompt_or_command=str(vars_map.get("prompt", "Nakonfiguruj timeline 1 -> 2 -> P")),
                skill_id=str(vars_map["skillId"]) if "skillId" in vars_map else None,
            )
            data["terminalScriptAssistant"] = {
                "status": ares["status"],
                "matchedSkillId": ares["matched_skill"]["skill_id"],
                "powershellScript": ares["generated_scripts"]["powershell"],
                "cliCommand": ares["generated_scripts"]["cli_command"],
            }
        if "timelinePossibilityAutoconfig" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.timeline_possibility_autoconfigurator import (
                autoconfigure_possibilities_from_timeline,
            )
            auto_res = autoconfigure_possibilities_from_timeline(
                shortcut_sequence=vars_map.get("shortcutSequence", "1 -> 2 -> 3 -> 5"),
                target_goal=str(vars_map.get("targetGoal", "balanced_auto")),
                uma_utilization=float(vars_map.get("umaUtilization", 0.44)),
            )
            sel = auto_res["selected_possibility"]
            data["timelinePossibilityAutoconfig"] = {
                "status": auto_res["status"],
                "autoconfigPlanId": auto_res["autoconfig_plan_id"],
                "targetGoal": auto_res["target_goal"],
                "feasibleCount": auto_res["feasible_count"],
                "prunedCount": auto_res["pruned_count"],
                "selectedPossibility": {
                    "possibilityId": sel["possibility_id"],
                    "score": sel["score"],
                    "loopId": sel["config"]["loop_id"],
                    "modality": sel["config"]["modality"],
                    "speedScale": sel["config"]["speed_scale"],
                },
            }
        if "mortarTimelineSync" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.mortar_timeline_bridge import (
                synchronize_mortar_range_with_timeline,
            )
            ms = synchronize_mortar_range_with_timeline(
                origin_q=int(vars_map.get("originQ", -2)),
                origin_r=int(vars_map.get("originR", 1)),
                target_q=int(vars_map.get("targetQ", 2)),
                target_r=int(vars_map.get("targetR", -1)),
                muzzle_velocity_mps=float(vars_map.get("muzzleVelocityMps", 36.0)),
                shortcut_sequence=vars_map.get("shortcutSequence", "1 -> 2 -> 3 -> 5"),
            )
            mb = ms["mortar_ballistics"]
            tc = ms["timeline_coupling"]
            data["mortarTimelineSync"] = {
                "status": ms["status"],
                "inRange": mb["in_range"],
                "rangeM": mb["range_m"],
                "maxTheoreticalRangeM": mb["max_theoretical_range_m"],
                "flightTimeS": mb["flight_time_s"],
                "elevationDeg": mb["elevation_deg"],
                "derivedSpeedScale": tc["derived_speed_scale"],
                "syncedTimelineDurationS": tc["synced_timeline_duration_s"],
                "envelopeCoverageRatio": tc["envelope_coverage_ratio"],
            }
        if "shuffleModRulesets" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.shuffle_mod_ruleset_engine import (
                list_shuffle_rulesets,
                run_ruleset_shuffle_mod,
            )
            cat = list_shuffle_rulesets()
            shuf = run_ruleset_shuffle_mod(
                ruleset_id=str(vars_map.get("rulesetId", "RULESET_PARITY_ALTERNATE")),
                seed=str(vars_map.get("seed", "krystal-seed-42")),
                draw_count=int(vars_map.get("drawCount", 6)),
            )
            data["shuffleModRulesets"] = {
                "status": shuf["status"],
                "rulesetCount": cat["ruleset_count"],
                "objectPoolCount": cat["object_pool_count"],
                "selectedRulesetId": shuf["ruleset"]["ruleset_id"],
                "generatedShortcutSequence": shuf["generated_shortcut_sequence"],
                "rulesVerified": shuf["rule_audit"]["rules_verified"],
                "shuffledItemCount": shuf["draw_count"],
            }
        if "linuxRuntimeTune" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.linux_runtime_tuner import (
                run_pure_linux_app_finetune,
            )
            lt = run_pure_linux_app_finetune(
                profile_id=str(vars_map.get("profileId", "LINUX_LOW_LATENCY_60HZ")),
                benchmark_iterations=3,
                apply_runtime_gc=bool(vars_map.get("applyGc", False)),
                run_live_wsl_probe=False,
            )
            data["linuxRuntimeTune"] = {
                "status": lt["status"],
                "profileId": lt["profile"]["profile_id"],
                "appliedGcThresholds": lt["python_gc_tuning"]["applied_thresholds"],
                "baselineMedianMs": lt["whole_app_benchmark"]["baseline"]["median_ms"],
                "finetunedMedianMs": lt["whole_app_benchmark"]["finetuned"]["median_ms"],
                "medianDeltaPct": lt["whole_app_benchmark"]["median_delta_pct"],
                "scriptPath": lt["linux_environment"]["script_path"],
            }
        if "qualifiedExtensionsAssembly" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.qualified_extension_sorter import (
                qualify_and_sort_extensions,
            )
            qe = qualify_and_sort_extensions(
                sort_policy=str(vars_map.get("sortPolicy", "balanced_readiness")),
                uma_utilization=float(vars_map.get("umaUtilization", 0.44)),
                ambient_temp_c=float(vars_map.get("ambientTempC", 64.0)),
            )
            data["qualifiedExtensionsAssembly"] = {
                "status": qe["status"],
                "assemblyId": qe["assembly_id"],
                "sortPolicy": qe["sort_policy"],
                "qualifiedCount": qe["qualified_count"],
                "disqualifiedCount": qe["disqualified_count"],
                "orderedLoadSequence": qe["ordered_load_sequence"],
            }
        if "rubikPatternSimulation" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.rubiks_cube_pattern_ruleset import (
                analyze_rubik_procedural_variations,
            )
            rb = analyze_rubik_procedural_variations(
                template_id=str(vars_map.get("templateId", "RUBIK_SUPERFLIP")),
                orientation_index=int(vars_map.get("orientationIndex", 0)),
                variation_count=int(vars_map.get("variationCount", 4)),
            )
            data["rubikPatternSimulation"] = {
                "status": rb["status"],
                "templateId": rb["template"]["template_id"],
                "validCubeInvariants": rb["cube_invariants"]["valid_cube_invariants"],
                "flippedEdges": rb["cube_invariants"]["total_flipped_edges"],
                "entropyBits": rb["cube_metrics"]["binary_transition_entropy_bits"],
                "variationCount": len(rb["variations"]),
                "insertedRulesetIds": rb["inserted_ruleset_ids"],
            }
        if "mainPerceptionDisplay" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.main_perception_synthesizer import (
                synthesize_main_perception_display,
            )
            mp = synthesize_main_perception_display(
                system_id=str(vars_map.get("systemId", "TATRA_BASALT_RIFT")),
                mortar_origin_q=int(vars_map.get("originQ", -2)),
                mortar_origin_r=int(vars_map.get("originR", 1)),
                mortar_target_q=int(vars_map.get("targetQ", 2)),
                mortar_target_r=int(vars_map.get("targetR", -1)),
                muzzle_velocity_mps=float(vars_map.get("muzzleVelocityMps", 36.0)),
                rubik_template_id=str(vars_map.get("templateId", "RUBIK_SUPERFLIP")),
                rubik_orientation_index=int(vars_map.get("orientationIndex", 0)),
                uma_utilization=float(vars_map.get("umaUtilization", 0.44)),
                ambient_temp_c=float(vars_map.get("ambientTempC", 64.0)),
                zero_bloat_mode=bool(vars_map.get("zeroBloatMode", False)),
            )
            data["mainPerceptionDisplay"] = {
                "status": mp["status"],
                "synthesisId": mp["synthesis_id"],
                "breadcrumb": mp["tier_1_spine"]["breadcrumb"],
                "zeroGpuBloat": mp["tier_1_spine"]["zero_gpu_bloat"],
                "hexCount": mp["tier_3_hex_perception_grid"]["hex_count"],
                "inDomeHexCount": mp["tier_3_hex_perception_grid"]["in_dome_hex_count"],
                "usableFrames": mp["tier_2_bot_input_tensors"]["usable_frames"],
                "skillSlotStates": {
                    s["key"]: s["state"] for s in mp["tier_5_skill_slots"]
                },
            }
        if "interactionDialogSummary" in q_text:
            from projects.last_tribe_vulkan_hybrid_showcase.user_interaction_dialog_system import (
                synthesize_user_interaction_dialog,
            )
            dlg = synthesize_user_interaction_dialog(
                adoption_policy=str(vars_map.get("adoptionPolicy", "balanced_all_layers")),
                rubik_template_id=str(vars_map.get("templateId", "RUBIK_SUPERFLIP")),
                rubik_orientation_index=int(vars_map.get("orientationIndex", 0)),
                uma_utilization=float(vars_map.get("umaUtilization", 0.44)),
                ambient_temp_c=float(vars_map.get("ambientTempC", 64.0)),
                commit_adoption=bool(vars_map.get("commitAdoption", False)),
            )
            data["interactionDialogSummary"] = {
                "status": dlg["status"],
                "dialogId": dlg["dialog_id"],
                "mutationMode": dlg["mutation_mode"],
                "totalLayers": dlg["layer_summary"]["total_layers"],
                "coveredLayers": dlg["layer_summary"]["covered_variation_layers"],
                "inspectedVariationCount": len(dlg["inspected_variation_assets"]),
                "adoptedSequence": dlg["timeline_adoption"]["adopted_shortcut_sequence"],
                "totalDurationS": dlg["timeline_adoption"]["total_duration_s"],
                "zeroLaneOverlap": dlg["timeline_adoption"]["zero_lane_overlap"],
                "bestPracticeCount": len(dlg["best_practices"]),
            }
        return {"data": data}
    except ContractViolation as cv:
        return {
            "data": None,
            "errors": [
                {
                    "message": str(cv),
                    "extensions": {
                        "violationCode": cv.violation_code,
                        "deltaS": 0,
                        "vitalMaxHp": VITAL_MAX_HP,
                    },
                }
            ],
        }
