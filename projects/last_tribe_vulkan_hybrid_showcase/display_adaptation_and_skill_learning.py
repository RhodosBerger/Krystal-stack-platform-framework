#!/usr/bin/env python3
"""
KRYSTAL STACK // DISPLAY ADAPTATION ARCHITECTURE, LAYERS REPOSITORY & SKILL LEARNING
======================================================================================
Unifies:
  1. Authoritative L0–L8 Layers Repository (`krystal_kernel/sovereign_bot_scale_dimensioner.py`
     `GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER` + `LayerSystemId` + `BackpressureState`) paired
     with live 5-modality UI projection capabilities (`Render(S) != S`).
  2. Display Adaptation Engine (`adapt_display_capabilities`): dynamically selects display
     modality, CSS State A/B tokens, geometric loop template, content library pack, and
     WebGL2/SVG LOD profile strictly under Constitutional Guards (`VITAL_MAX_HP == 6`,
     `UMA < 0.78`, `Arrhenius <= 75.0 C`, `12-frame dwell hysteresis`).
  3. Precise Skill Learning Engine (`PreciseSkillLearningEngine`): inventories live workspace
     skills under `.agents/skills/*/SKILL.md` and runs CDT-calibrated adaptation learning
     episodes with Brier prediction error, `PATTERN_CANDIDATE -> SUPPORTED_WITH_SCOPE`
     promotion gates, and automatic `ErrorPreventionRule` generation on drift.

Zero bare `assert` statements; invalid transitions raise `ContractViolation` (`Delta S == 0`).
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    HYSTERESIS_DWELL_FRAMES,
    HYSTERESIS_UPSCALE_RATIO,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from krystal_kernel.sovereign_bot_scale_dimensioner import (
    GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER,
    LayerSystemId,
)
from krystal_kernel.sovereign_extended_layers import BackpressureState
from projects.last_tribe_vulkan_hybrid_showcase.content_libs import list_content_libraries
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)
from projects.last_tribe_vulkan_hybrid_showcase.render_pipeline_algorithms import (
    RENDER_PROFILES,
    compute_hysteretic_lod_step,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
SKILLS_ROOT: Path = REPO_ROOT / ".agents" / "skills"

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


DISPLAY_LAYER_CAPABILITY_MATRIX: Tuple[Dict[str, Any], ...] = (
    {
        "layer_enum": LayerSystemId.L0_SILICON_PDN.value,
        "display_role": "Thermal Fuse & Clock Headroom Telemetry",
        "presentation_binding": "Arrhenius <= 75.0 C badge, Win32 MHz lanes, RAPL envelope",
        "degradation_rule": "At temp >= 72.5 C force CPU fallback & throttle shader pass",
    },
    {
        "layer_enum": LayerSystemId.L1_CHRONO_UMA.value,
        "display_role": "60 Hz Scanout & Shared UMA Arbitration",
        "presentation_binding": "State A (< 0.70 UMA) vs State B (>= 0.70 UMA) zero-reflow tokens",
        "degradation_rule": "At UMA >= 0.70 drop pixel ratio; >= 0.78 raise ContractViolation",
    },
    {
        "layer_enum": LayerSystemId.L2_SPATIAL_SYMPLECTIC.value,
        "display_role": "Precise Geometric Viewport & Hex-HSL Projection",
        "presentation_binding": "Golden Ratio subdivisions, axial (q, r) tiles, z-sep >= 0.012 m",
        "degradation_rule": "Collapse heavy dense lattices into Bento/5-Zone strips under narrow viewport",
    },
    {
        "layer_enum": LayerSystemId.L3_COGNITIVE_CADENCE.value,
        "display_role": "12-Frame Hysteretic LOD & UX Anti-Oscillation",
        "presentation_binding": "Immediate downscale on spike; 12-frame monotonic stability to upscale",
        "degradation_rule": "Hold safe downgraded state until 12 quiet dwell frames accumulate",
    },
    {
        "layer_enum": LayerSystemId.L4_COORDINATION_FABRIC.value,
        "display_role": "128B SPSC IPC & Multi-Window Rail Dispatch",
        "presentation_binding": "Decoupled Z2/Z4 tuner popout from locked Z3 60 Hz scanout canvas",
        "degradation_rule": "Offload tuner/GraphQL drawers off primary render loop thread",
    },
    {
        "layer_enum": LayerSystemId.L5_CONSTITUTIONAL_GATE.value,
        "display_role": "HUD Authority Boundary (Render(S) != S)",
        "presentation_binding": "Visual VITAL_MAX_HP == 6 pips & Delta S == 0 veto detent UI",
        "degradation_rule": "Reject mutating UI proposals on any invariant failure",
    },
    {
        "layer_enum": LayerSystemId.L6_EXECUTION_FABRIC.value,
        "display_role": "OpenVINO Inference & Domain Content Library Projection",
        "presentation_binding": "Routes 5 node content_libs onto geometry loops asynchronously",
        "degradation_rule": "Switch NPU/GPU -> CPU INT8 quantized stream without UI freeze",
    },
    {
        "layer_enum": LayerSystemId.L7_BACKPRESSURE_CONTROLLER.value,
        "display_role": "Backpressure Pacing & Progressive Card Batching",
        "presentation_binding": "MODALITY switch (WEBGL2 -> INFINITE_GEOMETRY_DOM -> WIREFRAME_SVG)",
        "degradation_rule": "Cap stream batch size from 12 -> 6 -> 2 when pressure enters PACING/THROTTLED",
    },
    {
        "layer_enum": LayerSystemId.L8_TRANSACTIONAL_COMMIT_LEDGER.value,
        "display_role": "Provenance-Tagged Purposeful Display Logs",
        "presentation_binding": "Audit log panel stamping spv_sha256_12 and EvidenceClass per render change",
        "degradation_rule": "Downgrade uncalibrated predictions explicitly to PATTERN_CANDIDATE",
    },
)


DISPLAY_MODALITIES: Dict[str, Dict[str, Any]] = {
    "WIREFRAME_SVG_ZERO_WEBGL": {
        "modality_id": "WIREFRAME_SVG_ZERO_WEBGL",
        "gpu_overhead": "minimal",
        "max_safe_uma": 0.779,
        "recommended_loop_id": "LOOP_5ZONE_HUD_CANVAS",
        "recommended_batch_size": 4,
        "description": "Zero-WebGL inline SVG + CSS State A/B custom properties; resilient under thermal throttling.",
    },
    "INFINITE_GEOMETRY_DOM": {
        "modality_id": "INFINITE_GEOMETRY_DOM",
        "gpu_overhead": "low",
        "max_safe_uma": 0.74,
        "recommended_loop_id": "LOOP_GOLDEN_BENTO_GRID",
        "recommended_batch_size": 6,
        "description": "Exact Golden-Ratio / Axial Hex SVG+DOM autocomplete stream driven by 5 domain content libraries.",
    },
    "WEBGL2_INSTANCED_ARENA": {
        "modality_id": "WEBGL2_INSTANCED_ARENA",
        "gpu_overhead": "moderate",
        "max_safe_uma": 0.68,
        "recommended_loop_id": "LOOP_ISOMETRIC_BIOME_TILES",
        "recommended_batch_size": 6,
        "description": "64B Float32 instanced biome arena synchronized with hysteretic WebGL2 shader profiles.",
    },
    "MULTI_WINDOW_COOP_SURFACE": {
        "modality_id": "MULTI_WINDOW_COOP_SURFACE",
        "gpu_overhead": "low",
        "max_safe_uma": 0.72,
        "recommended_loop_id": "LOOP_HEX_RADIAL_DOCK",
        "recommended_batch_size": 6,
        "description": "Multi-window split separating 60Hz Z3 viewport from detached Z2/Z4 Win32/GraphQL control rails.",
    },
    "GRAPHQL_HEADLESS_PROJECTION": {
        "modality_id": "GRAPHQL_HEADLESS_PROJECTION",
        "gpu_overhead": "negligible",
        "max_safe_uma": 0.779,
        "recommended_loop_id": "LOOP_SPLIT_AFFILIATE_FUNNEL",
        "recommended_batch_size": 8,
        "description": "Pure structured GraphQL/JSON layout packet for headless agents, CI verifiers, and external renderers.",
    },
}


def inspect_display_layers_repository() -> Dict[str, Any]:
    """
    Read and interpret the authoritative L0–L8 layers from `krystal_kernel` alongside
    concrete UI display capabilities, modality ceilings, and node content libraries.
    """
    layer_inventory: List[Dict[str, Any]] = []
    total_vars = 0
    for item in DISPLAY_LAYER_CAPABILITY_MATRIX:
        layer_enum = LayerSystemId(item["layer_enum"])
        vars_in_layer = GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER.list_variables_by_layer(layer_enum)
        total_vars += len(vars_in_layer)
        layer_inventory.append(
            {
                **item,
                "kernel_variable_count": len(vars_in_layer),
                "kernel_variable_ids": [v.variable_id for v in vars_in_layer],
                "sample_variables": [
                    {
                        "variable_id": v.variable_id,
                        "current_value": v.current_value,
                        "unit": v.unit,
                        "scale_domain": v.scale_domain.value,
                    }
                    for v in vars_in_layer[:3]
                ],
            }
        )

    content_libs = list_content_libraries()
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "projection_invariant": "Render(S) != S",
        "uma_ceiling": UMA_SATURATION_THRESHOLD,
        "arrhenius_ceiling_c": ARRHENIUS_MAX_TEMP_C,
        "layer_count": len(layer_inventory),
        "total_kernel_governing_variables": total_vars,
        "layers": layer_inventory,
        "display_modalities": list(DISPLAY_MODALITIES.values()),
        "render_profiles": list(RENDER_PROFILES.values()),
        "content_libraries_summary": {
            "library_count": content_libs["library_count"],
            "library_ids": [lib["library_id"] for lib in content_libs["libraries"]],
        },
    }


def adapt_display_capabilities(
    *,
    workload_intensity: float = 0.45,
    measured_fps: float = 58.0,
    uma_utilization: float = 0.42,
    ambient_temp_c: float = 64.0,
    dwell_frames: int = 12,
    viewport_width_px: int = 1280,
    current_render_profile_id: str = "RENDER_BALANCED_UMA",
    preferred_modality: str = "INFINITE_GEOMETRY_DOM",
) -> Dict[str, Any]:
    """
    Interpret L0–L8 telemetry and compute an adaptive UI/Display plan:
      - Enforces constitutional gates (ContractViolation on UMA >= 0.78 or Temp > 75.0 C).
      - Evaluates SovereignBot operating point + P8 12-frame hysteretic LOD step.
      - Routes optimal Display Modality, CSS State A/B, Loop Geometry, Batch Cap & Content Lib.
    """
    if not (0.0 <= workload_intensity <= 1.0):
        raise ContractViolation(
            f"workload_intensity={workload_intensity} must be in [0.0, 1.0]",
            violation_code="ERR_ADAPT_WORKLOAD",
        )
    if not math.isfinite(uma_utilization) or uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"uma_utilization={uma_utilization} violates < {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
            violation_code="ERR_ADAPT_UMA_VETO",
        )
    if not math.isfinite(ambient_temp_c) or ambient_temp_c < -40.0 or ambient_temp_c > ARRHENIUS_MAX_TEMP_C:
        raise ContractViolation(
            f"ambient_temp_c={ambient_temp_c} exceeds {ARRHENIUS_MAX_TEMP_C} C (Delta S = 0)",
            violation_code="ERR_ADAPT_TEMP_VETO",
        )
    if preferred_modality not in DISPLAY_MODALITIES:
        raise ContractViolation(
            f"Unknown preferred_modality='{preferred_modality}'",
            violation_code="ERR_DISPLAY_MODALITY_UNKNOWN",
        )
    if viewport_width_px < 320:
        raise ContractViolation(
            f"viewport_width_px={viewport_width_px} below 320px minimum",
            violation_code="ERR_VIEWPORT_MIN",
        )

    op_receipt = GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER.solve_optimal_operating_point(workload_intensity)
    lod_step = compute_hysteretic_lod_step(
        current_profile_id=current_render_profile_id,
        measured_fps=measured_fps,
        dwell_frames=dwell_frames,
        uma_utilization=uma_utilization,
    )

    thermal_pressure = ambient_temp_c >= (ARRHENIUS_MAX_TEMP_C - 2.5)
    uma_pressure = uma_utilization >= HYSTERESIS_UPSCALE_RATIO

    if uma_pressure or thermal_pressure or measured_fps < 28.0:
        backpressure = BackpressureState.THROTTLED if (uma_utilization >= 0.74 or thermal_pressure) else BackpressureState.PACING
        selected_modality = "WIREFRAME_SVG_ZERO_WEBGL"
        css_state_token = "B"
        recommended_loop = "LOOP_5ZONE_HUD_CANVAS"
        recommended_lib = "hardware_telemetry_ui_lib"
        batch_cap = 3 if backpressure == BackpressureState.THROTTLED else 4
        adapt_reason = "High UMA/Thermal pressure detected: zero-WebGL State-B SVG wireframe active"
    else:
        backpressure = BackpressureState.NOMINAL
        mod_spec = DISPLAY_MODALITIES[preferred_modality]
        if uma_utilization > mod_spec["max_safe_uma"]:
            selected_modality = "INFINITE_GEOMETRY_DOM"
            adapt_reason = f"Preferred modality {preferred_modality} exceeds safe UMA cap; routed to INFINITE_GEOMETRY_DOM"
        else:
            selected_modality = preferred_modality
            adapt_reason = f"Nominal headroom: serving {selected_modality}"
        css_state_token = "A"
        recommended_loop = (
            "LOOP_GOLDEN_BENTO_GRID"
            if viewport_width_px >= 900
            else "LOOP_5ZONE_HUD_CANVAS"
        )
        recommended_lib = "auto"
        batch_cap = DISPLAY_MODALITIES[selected_modality]["recommended_batch_size"]

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "projection_invariant": "Render(S) != S",
        "backpressure_state": backpressure.value,
        "css_token_state": css_state_token,
        "selected_modality": selected_modality,
        "adaptation_reason": adapt_reason,
        "recommended_loop_id": recommended_loop,
        "recommended_content_library_id": recommended_lib,
        "recommended_batch_size": batch_cap,
        "recommended_canvas_width_px": max(320, min(960, viewport_width_px - 32)),
        "hysteretic_lod": lod_step,
        "kernel_operating_point": {
            "operating_point_id": op_receipt.operating_point_id,
            "target_fps": op_receipt.target_fps,
            "allocated_shadow_ms": op_receipt.allocated_shadow_ms,
            "projected_power_w": op_receipt.projected_power_w,
            "kernel_uma_estimate": op_receipt.uma_utilization,
        },
        "observed_telemetry": {
            "uma_utilization": round(uma_utilization, 4),
            "ambient_temp_c": round(ambient_temp_c, 2),
            "measured_fps": round(measured_fps, 2),
            "dwell_frames": dwell_frames,
        },
    }


def list_workspace_skill_inventory() -> Dict[str, Any]:
    """Scan `.agents/skills/*/SKILL.md` on disk and return structured skill metadata."""
    skills: List[Dict[str, Any]] = []
    if SKILLS_ROOT.is_dir():
        for skill_md in sorted(SKILLS_ROOT.glob("*/SKILL.md")):
            text = skill_md.read_text(encoding="utf-8", errors="replace")
            name = skill_md.parent.name
            desc = ""
            lines = text.splitlines()
            if lines and lines[0].strip() == "---":
                for ln in lines[1:15]:
                    if ln.strip() == "---":
                        break
                    if ln.startswith("name:"):
                        name = ln.split(":", 1)[1].strip()
                    elif ln.startswith("description:"):
                        desc = ln.split(":", 1)[1].strip()
            skills.append(
                {
                    "skill_id": name,
                    "folder": skill_md.parent.name,
                    "path": str(skill_md.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "line_count": len(lines),
                    "description": desc,
                    "source_status": "DISK_VERIFIED",
                }
            )
    return {
        "status": "OK",
        "skill_count": len(skills),
        "skills": skills,
    }


@dataclass(frozen=True)
class SkillCalibrationEpisode:
    episode_id: int
    skill_id: str
    predicted_fps: float
    observed_fps: float
    uma_utilization: float
    ambient_temp_c: float
    brier_error: float
    invariant_preserved: bool
    selected_modality: str
    timestamp_ms: int


class PreciseSkillLearningEngine:
    """
    CDT-Gated Precise Skill Learning & Error-Prevention Ledger.
    Tracks calibration error (predicted vs observed FPS/stability) across adaptations,
    requiring >= 3 zero-breach episodes to promote `PATTERN_CANDIDATE -> SUPPORTED_WITH_SCOPE`,
    and emitting explicit ErrorPreventionRules whenever drift/misprediction exceeds 0.15.
    """

    def __init__(self) -> None:
        self._episodes: List[SkillCalibrationEpisode] = []
        self._error_rules: List[Dict[str, Any]] = []

    def record_episode(
        self,
        *,
        skill_id: str,
        predicted_fps: float = 60.0,
        observed_fps: float = 58.0,
        uma_utilization: float = 0.42,
        ambient_temp_c: float = 64.0,
        dwell_frames: int = HYSTERESIS_DWELL_FRAMES,
        preferred_modality: str = "INFINITE_GEOMETRY_DOM",
        emit_log: bool = False,
    ) -> Dict[str, Any]:
        """Execute adaptation under bounds and calibrate skill prediction accuracy."""
        if not skill_id or not skill_id.strip():
            raise ContractViolation("skill_id must be non-empty", violation_code="ERR_SKILL_ID_EMPTY")
        if predicted_fps <= 0.0 or observed_fps < 0.0:
            raise ContractViolation("FPS values must be positive/non-negative", violation_code="ERR_SKILL_FPS_INVALID")

        adapt = adapt_display_capabilities(
            measured_fps=observed_fps,
            uma_utilization=uma_utilization,
            ambient_temp_c=ambient_temp_c,
            dwell_frames=dwell_frames,
            preferred_modality=preferred_modality,
        )

        # Normalized squared calibration error in [0, 1]
        norm_diff = min(1.0, abs(predicted_fps - observed_fps) / max(1.0, predicted_fps))
        brier_err = round(norm_diff ** 2, 5)
        idx = len(self._episodes) + 1
        ep = SkillCalibrationEpisode(
            episode_id=idx,
            skill_id=skill_id.strip(),
            predicted_fps=round(predicted_fps, 2),
            observed_fps=round(observed_fps, 2),
            uma_utilization=round(uma_utilization, 4),
            ambient_temp_c=round(ambient_temp_c, 2),
            brier_error=brier_err,
            invariant_preserved=True,
            selected_modality=adapt["selected_modality"],
            timestamp_ms=int(time.time() * 1000),
        )
        self._episodes.append(ep)

        rule_generated: Optional[Dict[str, Any]] = None
        if brier_err >= 0.15 or adapt["backpressure_state"] == BackpressureState.THROTTLED.value:
            rule_generated = {
                "rule_id": f"EPR_{len(self._error_rules) + 1:03d}",
                "trigger_skill": ep.skill_id,
                "reason": (
                    f"Calibration residual {brier_err:.4f} >= 0.15 or backpressure={adapt['backpressure_state']}; "
                    f"lock fallback modality to {adapt['selected_modality']} until 12 quiet frames"
                ),
                "recommended_loop_id": adapt["recommended_loop_id"],
            }
            self._error_rules.append(rule_generated)

        if emit_log:
            emit_purposeful_taxonomy_log(
                purpose_id="PURPOSE_CLOCK_ACTUATION",
                taxonomy_kernel="mem_stream",
                source_domain=f"SkillLearn.{ep.skill_id}",
                target_domain=f"Display.{adapt['selected_modality']}",
                grid_coord=(idx % 5, 0),
                uma_utilization=uma_utilization,
                temp_celsius=ambient_temp_c,
                evidence_class="LOCAL-MEASURED",
                payload_summary={"brier_error": brier_err, "css_state": adapt["css_token_state"]},
            )

        state = self.get_state()
        return {
            "status": "OK",
            "episode": asdict(ep),
            "adaptation_decision": adapt,
            "error_prevention_rule_emitted": rule_generated,
            "learning_summary": state["learning_summary"],
        }

    def get_state(self) -> Dict[str, Any]:
        """Return calibrated variance/percentile stats, mastery status, and disk skill inventory."""
        skills_on_disk = list_workspace_skill_inventory()
        n = len(self._episodes)
        if n == 0:
            mean_brier = 0.0
            std_brier = 0.0
            evidence_status = "UNVERIFIED"
        else:
            errors = [e.brier_error for e in self._episodes]
            mean_brier = round(statistics.fmean(errors), 5)
            std_brier = round(statistics.pstdev(errors), 5) if n > 1 else 0.0
            has_recent_high_err = any(e.brier_error >= 0.15 for e in self._episodes[-2:])
            if n >= 3 and mean_brier < 0.08 and not has_recent_high_err:
                evidence_status = "SUPPORTED_WITH_SCOPE"
            elif has_recent_high_err:
                evidence_status = "RECALIBRATION_REQUIRED"
            else:
                evidence_status = "PATTERN_CANDIDATE"

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "learning_summary": {
                "episode_count": n,
                "mean_brier_error": mean_brier,
                "brier_stddev": std_brier,
                "evidence_status": evidence_status,
                "error_prevention_rule_count": len(self._error_rules),
                "promotion_threshold_note": "Requires n >= 3 calibrated episodes with mean_brier_error < 0.08 and no recent spike >= 0.15",
            },
            "recent_episodes": [asdict(e) for e in self._episodes[-8:]],
            "error_prevention_rules": list(self._error_rules[-6:]),
            "workspace_skills_on_disk": skills_on_disk,
        }


GLOBAL_SKILL_LEARNING_ENGINE = PreciseSkillLearningEngine()
