#!/usr/bin/env python3
"""
KRYSTAL ENGINE V2 // 3D RENDER PIPELINE ALGORITHMS & HYSTERETIC LOD VERIFIER
============================================================================
Deterministic algorithmic kernel backing the Krystal Engine V2 WebGL2 pipeline:
  1. Render Quality Profiles (ULTRA_GLSL / BALANCED_UMA / ESPORTS_FAST)
  2. KSPP P8 12-Frame Dwell Hysteretic Dynamic Resolution & LOD Controller
  3. Zero-GC Instanced Frustum + Distance Culling Savings Estimator
  4. Constitutional Budget Verification (VITAL_MAX_HP == 6, UMA < 0.78, Draw Calls)

Zero bare `assert` statements.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation

HYSTERETIC_DWELL_FRAMES: int = 12
TARGET_FPS_DOWNSCALE_THRESHOLD: float = 28.0
TARGET_FPS_UPSCALE_THRESHOLD: float = 46.0

RENDER_PROFILES: Dict[str, Dict[str, Any]] = {
    "RENDER_ULTRA_GLSL": {
        "profile_id": "RENDER_ULTRA_GLSL",
        "label": "Ultra GLSL (Tri-Planar Terrain + Gerstner Water + AO)",
        "pixel_ratio": 1.0,
        "lod_distance_m": 120.0,
        "triplanar_terrain_glsl": True,
        "gerstner_water_glsl": True,
        "frustum_cull": True,
        "shadow_map_size": 1024,
        "uma_budget": 0.48,
    },
    "RENDER_BALANCED_UMA": {
        "profile_id": "RENDER_BALANCED_UMA",
        "label": "Balanced Iris Xe UMA (GLSL + 82m LOD + Frustum Cull)",
        "pixel_ratio": 0.90,
        "lod_distance_m": 82.0,
        "triplanar_terrain_glsl": True,
        "gerstner_water_glsl": True,
        "frustum_cull": True,
        "shadow_map_size": 1024,
        "uma_budget": 0.36,
    },
    "RENDER_ESPORTS_FAST": {
        "profile_id": "RENDER_ESPORTS_FAST",
        "label": "Esports 60+ FPS Fast (0.75x Scale + 58m LOD + Cull)",
        "pixel_ratio": 0.75,
        "lod_distance_m": 58.0,
        "triplanar_terrain_glsl": False,
        "gerstner_water_glsl": True,
        "frustum_cull": True,
        "shadow_map_size": 512,
        "uma_budget": 0.26,
    },
}

PROFILE_ORDER: Tuple[str, ...] = ("RENDER_ESPORTS_FAST", "RENDER_BALANCED_UMA", "RENDER_ULTRA_GLSL")


def compute_hysteretic_lod_step(
    *,
    current_profile_id: str,
    measured_fps: float,
    dwell_frames: int,
    uma_utilization: float = 0.34,
) -> Dict[str, Any]:
    """
    KSPP P8 anti-oscillation LOD step:
      - Immediate downscale when FPS < 28 or UMA >= 0.70.
      - Upscale only after >= 12 consecutive frames above 46 FPS and UMA < 0.55.
    """
    if current_profile_id not in RENDER_PROFILES:
        raise ContractViolation(
            f"Unknown render profile '{current_profile_id}'", violation_code="ERR_RENDER_PROFILE"
        )
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA={uma_utilization:.3f} breaches ceiling < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_RENDER_UMA",
        )
    if measured_fps <= 0.0:
        raise ContractViolation("measured_fps must be > 0", violation_code="ERR_RENDER_FPS")

    idx = PROFILE_ORDER.index(current_profile_id)
    next_idx = idx
    next_dwell = max(0, int(dwell_frames))
    transition = "HOLD"

    if (measured_fps < TARGET_FPS_DOWNSCALE_THRESHOLD or uma_utilization >= 0.70) and idx > 0:
        next_idx = idx - 1
        next_dwell = 0
        transition = "FAST_DOWNSCALE"
    elif measured_fps >= TARGET_FPS_UPSCALE_THRESHOLD and uma_utilization < 0.55 and idx < len(PROFILE_ORDER) - 1:
        next_dwell += 1
        if next_dwell >= HYSTERETIC_DWELL_FRAMES:
            next_idx = idx + 1
            next_dwell = 0
            transition = "HYSTERETIC_UPSCALE"
    else:
        next_dwell = 0

    selected = RENDER_PROFILES[PROFILE_ORDER[next_idx]]
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "previous_profile_id": current_profile_id,
        "active_profile_id": selected["profile_id"],
        "profile": selected,
        "transition": transition,
        "dwell_frames": next_dwell,
        "hysteresis_required": HYSTERETIC_DWELL_FRAMES,
        "uma_utilization": round(uma_utilization, 4),
    }


def compute_frustum_cull_savings(
    *,
    total_instances: int,
    culled_instances: int,
    triangles_per_instance: int = 180,
) -> Dict[str, Any]:
    """Compute geometric savings from Zero-GC instanced frustum + distance culling."""
    if total_instances < 0 or culled_instances < 0 or culled_instances > total_instances:
        raise ContractViolation("Invalid instance counts for frustum cull stats", violation_code="ERR_RENDER_CULL")
    visible = total_instances - culled_instances
    ratio = round(culled_instances / max(1, total_instances), 4)
    tris_saved = culled_instances * max(0, int(triangles_per_instance))
    return {
        "total_instances": total_instances,
        "visible_instances": visible,
        "culled_instances": culled_instances,
        "cull_ratio": ratio,
        "triangles_saved": tris_saved,
    }


def verify_render_pipeline_state(
    *,
    profile_id: str = "RENDER_ULTRA_GLSL",
    draw_calls: int = 120,
    draw_budget: int = 160,
    uma_utilization: float = 0.34,
    total_instances: int = 140,
    culled_instances: int = 48,
    vital_hp: int = VITAL_MAX_HP,
) -> Dict[str, Any]:
    """Verify full 3D pipeline budget and algorithmic capabilities."""
    if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
        raise ContractViolation(f"vital_hp={vital_hp} violates VITAL_MAX_HP={VITAL_MAX_HP}", violation_code="ERR_RENDER_HP")
    if profile_id not in RENDER_PROFILES:
        raise ContractViolation(f"Unknown render profile '{profile_id}'", violation_code="ERR_RENDER_PROFILE")
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA={uma_utilization:.3f} breaches ceiling < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_RENDER_UMA",
        )
    if draw_calls < 0 or draw_calls > draw_budget:
        raise ContractViolation(
            f"draw_calls={draw_calls} exceeds budget {draw_budget} (Delta S = 0)",
            violation_code="ERR_RENDER_DRAW_BUDGET",
        )
    cull_stats = compute_frustum_cull_savings(total_instances=total_instances, culled_instances=culled_instances)
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "profile": RENDER_PROFILES[profile_id],
        "draw_calls": draw_calls,
        "draw_budget": draw_budget,
        "uma_utilization": round(uma_utilization, 4),
        "cull_stats": cull_stats,
        "algorithms": [
            "TERRAIN_HEX_CREVICE_AO_HEIGHT_GLSL",
            "WATER_DUAL_GERSTNER_FRESNEL_FOAM_GLSL",
            "ZERO_GC_FRUSTUM_DISTANCE_INSTANCE_CULL",
            "KSPP_P8_12F_HYSTERETIC_LOD_SCALER",
        ],
    }
