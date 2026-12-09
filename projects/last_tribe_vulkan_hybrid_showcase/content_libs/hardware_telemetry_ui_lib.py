#!/usr/bin/env python3
"""
CONTENT LIB 3 // HARDWARE, THERMAL & SPIR-V TELEMETRY UI LIBRARY
=================================================================
Generates live-grounded system telemetry widgets bound to Krystal Stack
kernel limits: UMA Hysteresis (0.70 / 0.78), Arrhenius Fuse (75.0 C),
128B SPSC Zero-Copy Ring, and SPIR-V compute kernels (`runtime_manifest.json`).
Zero bare `assert` statements.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    FRAME_SIZE_BYTES,
    HYSTERESIS_UPSCALE_RATIO,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)

TELEMETRY_WIDGET_BLUEPRINTS: Tuple[Dict[str, str], ...] = (
    {
        "widget_id": "TEL_UMA_HYSTERESIS",
        "title": "UMA Shared Bus & Hysteresis Gauge",
        "kernel_tag": "mem_stream",
        "subsystem": "Intel Iris Xe Unified Memory",
        "cta": "Tune Hysteresis Dwell (12 Frames)",
        "invariant_note": "Downscales >= 0.70; Hard veto >= 0.78 (Delta S = 0)",
    },
    {
        "widget_id": "TEL_ARRHENIUS_FUSE",
        "title": "Arrhenius Ceramic Thermal Fuse",
        "kernel_tag": "branch_heavy",
        "subsystem": "Win32 TZ_THRM & CPU/GPU Fallback",
        "cta": "Inspect Thermal Veto State",
        "invariant_note": "Auto-throttles > 75.0 C without logging drop",
    },
    {
        "widget_id": "TEL_SPSC_128B_IPC",
        "title": "128B Zero-Copy SPSC IPC Rail",
        "kernel_tag": "fp32_poly",
        "subsystem": "C11 ABI + 64B Cache-Line Frame",
        "cta": "Inspect 128B Alignment Spec",
        "invariant_note": "sizeof(Frame) == 128, alignof == 64 over /dev/shm",
    },
    {
        "widget_id": "TEL_OPENVINO_NPU_ROUTER",
        "title": "OpenVINO 2026.4.1 Heterogeneous Graph",
        "kernel_tag": "int8_dot",
        "subsystem": "CPU VNNI / GPU USM / NPU Probe",
        "cta": "Switch Target Device Routing",
        "invariant_note": "Phase-shadow scheduling: Scanout * Compute = 0",
    },
)


def synthesize_hardware_telemetry_node(
    *,
    index: int,
    context_ring: int,
    context_topic: str,
    hex_q: int,
    hex_r: int,
    z_layer: float,
    uma_utilization: float,
    ambient_temp_c: float,
    vital_hp: int,
    expansion_hint: str,
) -> Dict[str, Any]:
    """Generate a hardware/telemetry widget card pinned to node geometry."""
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"uma_utilization={uma_utilization} exceeds {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_HW_LIB_UMA",
        )
    if ambient_temp_c > ARRHENIUS_MAX_TEMP_C:
        raise ContractViolation(
            f"ambient_temp_c={ambient_temp_c} exceeds {ARRHENIUS_MAX_TEMP_C} C",
            violation_code="ERR_HW_LIB_TEMP",
        )
    bp = TELEMETRY_WIDGET_BLUEPRINTS[index % len(TELEMETRY_WIDGET_BLUEPRINTS)]
    downscale_active = uma_utilization >= HYSTERESIS_UPSCALE_RATIO
    uma_headroom_pct = round((UMA_SATURATION_THRESHOLD - uma_utilization) / UMA_SATURATION_THRESHOLD * 100.0, 1)
    return {
        "library_id": "hardware_telemetry_ui_lib",
        "content_kind": "game" if (index % 2 == 1) else "affiliate",
        "card_archetype": bp["subsystem"],
        "title": f"{bp['title']} · Slot ({hex_q},{hex_r})",
        "subtitle": f"Kernel {bp['kernel_tag']} · {FRAME_SIZE_BYTES}B Frame · Headroom {uma_headroom_pct}%",
        "body": (
            f"{bp['invariant_note']}. UMA={uma_utilization:.2f} | Temp={ambient_temp_c:.1f} C | "
            f"Downscale={'ACTIVE' if downscale_active else 'NOMINAL'} · Topic: {context_topic}."
        ),
        "cta_label": bp["cta"],
        "badge": f"HP {vital_hp}/{VITAL_MAX_HP} · z={z_layer}",
        "evidence_status": "DERIVED",
        "context_expansion_hook": expansion_hint,
        "structured_fields": {
            "widget_id": bp["widget_id"],
            "taxonomy_kernel": bp["kernel_tag"],
            "downscale_active": downscale_active,
            "uma_headroom_pct": uma_headroom_pct,
        },
    }
