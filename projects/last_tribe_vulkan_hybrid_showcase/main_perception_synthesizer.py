#!/usr/bin/env python3
"""
KRYSTAL STACK // MAIN PERCEPTION SYNTHESIZER DISPLAY SYSTEM
============================================================
Synthesizes all active platform perception signals into a unified 5-Tier Display
System aligned with `.agents/skills/krystal-ux-wireframe-hud-patterns/SKILL.md`:

  Tier 1 (Top Spine)     : WORLD -> FACTION -> SYSTEM + VITAL_MAX_HP == 6 + Zero-Bloat Switch
  Tier 2 (Left Rail)     : BOT INPUT TENSORS (UMA, Temp, Rubik Entropy, Extensions, Linux GC)
  Tier 3 (Center Stage)  : 37-Hex Axial Perception Grid (pointy-top SVG coordinates + Mortar Dome)
  Tier 4 (Right Rail)    : SHADOW VERIFIER PLAN (P0/P1 prioritized prompt-perception proposals)
  Tier 5 (Bottom Dock)   : `[Q]/[W]/[E]/[R]` Deterministic 4-State Skill-Slot Machine
                           (`READY`, `INSUFFICIENT_FRAMES`, `HARDWARE_VETOED`, `PRECONDITION_LOCKED`)

Contracts:
  - Pure Projection (`Render(S) != S`)
  - Zero-GPU-Bloat Wireframe Mode (`0 WebGL`, `0 box-shadow`, `0 backdrop-filter`)
  - VITAL_MAX_HP == 6, UMA < 0.78, T <= 75.0 C (`ContractViolation -> Delta S == 0`)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    HYSTERESIS_UPSCALE_RATIO,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.biome_environment_interpreter import (
    BIOME_ARCHITECTURE_PROFILES,
)
from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import (
    adapt_display_capabilities,
)
from projects.last_tribe_vulkan_hybrid_showcase.godot_mortar_benchmark_template import (
    HEX_GRID_RADIUS,
    AxialHexCoord,
    HexStepwiseMortarBenchmarkTemplate,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)
from projects.last_tribe_vulkan_hybrid_showcase.pattern_algorithm_abstractions import (
    HexHslFieldTransducerAdapter,
    KrystalConstitutionalZ3Gate,
)
from projects.last_tribe_vulkan_hybrid_showcase.qualified_extension_sorter import (
    qualify_and_sort_extensions,
)
from projects.last_tribe_vulkan_hybrid_showcase.rubiks_cube_pattern_ruleset import (
    RUBIK_PATTERN_TEMPLATES,
    analyze_rubik_procedural_variations,
)
from projects.last_tribe_vulkan_hybrid_showcase.shuffle_mod_ruleset_engine import (
    SHUFFLE_RULESETS,
    run_ruleset_shuffle_mod,
)

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )

VALID_SKILL_SLOT_STATES: Tuple[str, ...] = (
    "READY",
    "INSUFFICIENT_FRAMES",
    "HARDWARE_VETOED",
    "PRECONDITION_LOCKED",
)


def _hex_to_svg_xy(q: int, r: int, size_px: float = 34.0, cx0: float = 300.0, cy0: float = 215.0) -> Tuple[float, float]:
    """Pointy-top axial (q, r) to SVG center coordinates."""
    px = cx0 + size_px * math.sqrt(3.0) * (float(q) + float(r) * 0.5)
    py = cy0 + size_px * 1.5 * float(r)
    return round(px, 2), round(py, 2)


def _pointy_hex_polygon(cx: float, cy: float, size_px: float = 31.5) -> str:
    pts: List[str] = []
    for k in range(6):
        ang = math.radians(60.0 * k - 30.0)
        pts.append(f"{cx + size_px * math.cos(ang):.1f},{cy + size_px * math.sin(ang):.1f}")
    return " ".join(pts)


def synthesize_main_perception_display(
    *,
    world_name: str = "LOST_HEAVEN_TATRY",
    faction_name: str = "KRYSTAL_VANGUARD",
    system_id: str = "TATRA_BASALT_RIFT",
    mortar_origin_q: int = -2,
    mortar_origin_r: int = 1,
    mortar_target_q: int = 2,
    mortar_target_r: int = -1,
    muzzle_velocity_mps: float = 36.0,
    rubik_template_id: str = "RUBIK_SUPERFLIP",
    rubik_orientation_index: int = 0,
    shuffle_ruleset_id: str = "RULESET_PARITY_ALTERNATE",
    uma_utilization: float = 0.44,
    ambient_temp_c: float = 64.0,
    measured_fps: float = 58.0,
    vital_hp: int = VITAL_MAX_HP,
    zero_bloat_mode: bool = False,
    emit_telemetry_log: bool = False,
) -> Dict[str, Any]:
    """
    Assemble the complete 5-Tier Main Perception Synthesizer projection across live
    spatial geometry, mortar ballistics, Rubik symmetry entropy, extension readiness,
    hardware telemetry, and deterministic `[Q]/[W]/[E]/[R]` skill-slot states.
    """
    if system_id not in BIOME_ARCHITECTURE_PROFILES:
        raise ContractViolation(
            f"Unknown system_id='{system_id}'; expected {sorted(BIOME_ARCHITECTURE_PROFILES)}",
            violation_code="ERR_PERCEPTION_SYSTEM_UNKNOWN",
        )
    if rubik_template_id not in RUBIK_PATTERN_TEMPLATES:
        raise ContractViolation(
            f"Unknown rubik_template_id='{rubik_template_id}'",
            violation_code="ERR_RUBIK_TEMPLATE_UNKNOWN",
        )
    if shuffle_ruleset_id not in SHUFFLE_RULESETS:
        raise ContractViolation(
            f"Unknown shuffle_ruleset_id='{shuffle_ruleset_id}'",
            violation_code="ERR_SHUFFLE_RULESET_UNKNOWN",
        )
    if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
        raise ContractViolation(
            f"vital_hp={vital_hp} outside [0, {VITAL_MAX_HP}] (Delta S = 0)",
            violation_code="ERR_PERCEPTION_VITAL_HP",
        )

    gate = KrystalConstitutionalZ3Gate()
    gate.check_invariants(
        {
            "vital_max_hp": VITAL_MAX_HP,
            "vital_hp": vital_hp,
            "uma_utilization": uma_utilization,
            "temp_celsius": ambient_temp_c,
        }
    )

    origin = AxialHexCoord(mortar_origin_q, mortar_origin_r)
    target = AxialHexCoord(mortar_target_q, mortar_target_r)
    origin.validate(HEX_GRID_RADIUS)
    target.validate(HEX_GRID_RADIUS)

    # Gather live signals across subsystems
    adapt = adapt_display_capabilities(
        measured_fps=measured_fps,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        preferred_modality="WIREFRAME_SVG_ZERO_WEBGL" if zero_bloat_mode else "INFINITE_GEOMETRY_DOM",
    )
    zero_gpu_bloat = bool(zero_bloat_mode or adapt["css_token_state"] == "B")

    mortar_sol = HexStepwiseMortarBenchmarkTemplate.compute_mortar_targeting_solution(
        origin=origin,
        target=target,
        muzzle_velocity_mps=muzzle_velocity_mps,
    )
    rubik_sim = analyze_rubik_procedural_variations(
        template_id=rubik_template_id,
        orientation_index=rubik_orientation_index,
        variation_count=4,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
    )
    ext_asm = qualify_and_sort_extensions(
        sort_policy="balanced_readiness",
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
    )
    shuffle_pass = run_ruleset_shuffle_mod(
        ruleset_id=shuffle_ruleset_id,
        seed=f"percept-{rubik_template_id}-{rubik_orientation_index}",
        draw_count=6,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
    )

    # Synthesize the 37-Hex Spatial Perception Field
    board = HexStepwiseMortarBenchmarkTemplate.build_37_hex_board(HEX_GRID_RADIUS)
    hsl_adapter = HexHslFieldTransducerAdapter()
    ox, oz = origin.to_world_xz()
    max_mortar_m = float(mortar_sol["max_theoretical_range_m"])
    entropy_bits = float(rubik_sim["cube_metrics"]["binary_transition_entropy_bits"])

    hex_cells: List[Dict[str, Any]] = []
    in_dome_cells = 0
    for idx, cell in enumerate(board):
        cx, cy = _hex_to_svg_xy(cell.q, cell.r)
        wx, wz = cell.to_world_xz()
        dist_from_origin_m = round(math.hypot(wx - ox, wz - oz), 2)
        in_dome = dist_from_origin_m <= max_mortar_m
        if in_dome:
            in_dome_cells += 1

        dist_to_target = cell.distance_to(target)
        is_origin = (cell.q == origin.q and cell.r == origin.r)
        is_target = (cell.q == target.q and cell.r == target.r)
        # Saliency blends target lock, Rubik entropy resonance, and origin beacon
        saliency = round(
            min(
                1.0,
                max(
                    0.12,
                    (1.0 / (1.0 + 0.55 * dist_to_target)) * 0.75 + 0.25 * entropy_bits + (0.15 if is_origin else 0.0),
                ),
            ),
            4,
        )
        hsl = hsl_adapter.project_field(cell.q, cell.r, elevation=round(saliency * 0.4, 3), wave_psi=round(entropy_bits * 0.3, 3))
        shuf_node = shuffle_pass["shuffled_nodes"][idx % len(shuffle_pass["shuffled_nodes"])]

        role = "MORTAR_TARGET" if is_target else ("MORTAR_ORIGIN" if is_origin else ("IN_DOME" if in_dome else "OUTSIDE_DOME"))
        hex_cells.append(
            {
                "cell_index": idx,
                "q": cell.q,
                "r": cell.r,
                "s": -cell.q - cell.r,
                "svg_cx": cx,
                "svg_cy": cy,
                "svg_points": _pointy_hex_polygon(cx, cy),
                "role": role,
                "distance_from_origin_m": dist_from_origin_m,
                "within_mortar_dome": in_dome,
                "perception_saliency": saliency,
                "hsl_color": hsl,
                "bound_object_type": shuf_node["object_type"],
                "bound_object_id": shuf_node["object_id"],
            }
        )

    # Tier 5: Deterministic 4-State Skill-Slot State Machine ([Q]/[W]/[E]/[R])
    headroom_ratio = max(0.0, (UMA_SATURATION_THRESHOLD - uma_utilization) / UMA_SATURATION_THRESHOLD)
    usable_frames = int(round(headroom_ratio * 24.0))
    hw_saturated = uma_utilization >= HYSTERESIS_UPSCALE_RATIO or ambient_temp_c >= (ARRHENIUS_MAX_TEMP_C - 2.5)

    def _resolve_slot_state(cost_frames: int, hw_sensitive: bool, precondition_ok: bool, lock_reason: str) -> Tuple[str, str]:
        if hw_sensitive and hw_saturated:
            return ("HARDWARE_VETOED", f"UMA {uma_utilization:.2f} / Temp {ambient_temp_c:.1f} C near ceiling")
        if not precondition_ok:
            return ("PRECONDITION_LOCKED", lock_reason)
        if usable_frames < cost_frames:
            return ("INSUFFICIENT_FRAMES", f"Needs {cost_frames} frames, available={usable_frames}")
        return ("READY", "Armed and constitutionally authorized")

    q_state, q_why = _resolve_slot_state(2, False, True, "")
    w_state, w_why = _resolve_slot_state(3, True, bool(mortar_sol["in_range"]), "Target outside max mortar range")
    e_state, e_why = _resolve_slot_state(2, False, True, "")
    r_state, r_why = _resolve_slot_state(6, True, ext_asm["qualified_count"] >= 4, "Fewer than 4 extensions qualified")

    skill_slots = [
        {
            "key": "Q",
            "slot_id": "SLOT_Q_HEX_PULSE",
            "title": "Hex Perception Autocomplete",
            "cost_frames": 2,
            "state": q_state,
            "reason": q_why,
            "endpoint": "/api/showcase/infinite_ui_architect",
        },
        {
            "key": "W",
            "slot_id": "SLOT_W_MORTAR_VOLLEY",
            "title": "Mortar Trajectory Sync",
            "cost_frames": 3,
            "state": w_state,
            "reason": w_why,
            "endpoint": "/api/showcase/mortar_timeline_sync",
        },
        {
            "key": "E",
            "slot_id": "SLOT_E_RUBIK_ORBIT",
            "title": f"SO(3) Rotate #{(rubik_orientation_index + 1) % 24}",
            "cost_frames": 2,
            "state": e_state,
            "reason": e_why,
            "endpoint": "/api/showcase/rubik_patterns",
        },
        {
            "key": "R",
            "slot_id": "SLOT_R_EXTENSION_AUDIT",
            "title": "Assemble Qualified Extensions",
            "cost_frames": 6,
            "state": r_state,
            "reason": r_why,
            "endpoint": "/api/showcase/qualified_extensions",
        },
    ]

    # Tier 4: Shadow Verifier Plan (P0 / P1 Prioritized Action Queue)
    shadow_verifier_plan = [
        {
            "priority": "P0",
            "proposal": "Enforce Zero-GPU-Bloat Wireframe Mode (`0 WebGL, 0 box-shadow`)"
            if zero_gpu_bloat
            else "Maintain Nominal Chronometric Scanout (60Hz lock, State A)",
            "guard": f"VITAL_MAX_HP=={VITAL_MAX_HP} & UMA {uma_utilization:.2f} < {UMA_SATURATION_THRESHOLD}",
            "status": "ACTIVE" if zero_gpu_bloat else "NOMINAL",
        },
        {
            "priority": "P0" if not mortar_sol["in_range"] else "P1",
            "proposal": f"Mortar Reticle {origin.q},{origin.r} -> {target.q},{target.r} ({mortar_sol['range_m']}m / {mortar_sol['max_theoretical_range_m']}m)",
            "guard": f"{in_dome_cells}/37 hexes inside ballistic dome",
            "status": "LOCKED" if mortar_sol["in_range"] else "PRECONDITION_LOCKED",
        },
        {
            "priority": "P1",
            "proposal": f"Deploy {ext_asm['qualified_count']} topologically qualified extensions via {shuffle_ruleset_id}",
            "guard": f"{ext_asm['disqualified_count']} disqualified; Rubik entropy={entropy_bits}b",
            "status": "VERIFIED",
        },
    ]

    synth_hash = hashlib.sha256(
        f"{world_name}|{system_id}|{rubik_template_id}|{rubik_orientation_index}|{uma_utilization}|{zero_gpu_bloat}".encode("utf-8")
    ).hexdigest()[:12]

    if emit_telemetry_log:
        emit_purposeful_taxonomy_log(
            purpose_id="PURPOSE_TRANSMUTE_IPC",
            taxonomy_kernel="branch_heavy",
            source_domain=f"MainPerception.{system_id}",
            target_domain=f"HUD.{'Wireframe' if zero_gpu_bloat else 'StateA'}",
            grid_coord=(target.q, target.r),
            uma_utilization=uma_utilization,
            temp_celsius=ambient_temp_c,
            evidence_class="DERIVED",
            payload_summary={
                "zero_gpu_bloat": zero_gpu_bloat,
                "in_dome_cells": in_dome_cells,
                "usable_frames": usable_frames,
            },
        )

    return {
        "status": "OK",
        "synthesis_id": f"PERCEPT_{synth_hash.upper()}",
        "projection_invariant": "Render(S) != S",
        "vital_max_hp": VITAL_MAX_HP,
        "evidence_status": "DERIVED",
        "tier_1_spine": {
            "breadcrumb": f"{world_name} -> {faction_name} -> {system_id}",
            "vital_hp": vital_hp,
            "vital_max_hp": VITAL_MAX_HP,
            "zero_gpu_bloat": zero_gpu_bloat,
            "css_token_state": "B" if zero_gpu_bloat else "A",
            "render_flags": {
                "webgl_contexts": 0,
                "box_shadow": False if zero_gpu_bloat else True,
                "backdrop_filter": False,
            },
        },
        "tier_2_bot_input_tensors": {
            "uma_utilization": round(uma_utilization, 4),
            "uma_ceiling": UMA_SATURATION_THRESHOLD,
            "ambient_temp_c": round(ambient_temp_c, 2),
            "measured_fps": round(measured_fps, 2),
            "usable_frames": usable_frames,
            "mortar_in_range": bool(mortar_sol["in_range"]),
            "mortar_range_m": mortar_sol["range_m"],
            "mortar_max_range_m": mortar_sol["max_theoretical_range_m"],
            "rubik_template_id": rubik_template_id,
            "rubik_orientation_so3": rubik_orientation_index,
            "rubik_entropy_bits": entropy_bits,
            "qualified_extensions": ext_asm["qualified_count"],
            "disqualified_extensions": ext_asm["disqualified_count"],
            "backpressure_state": adapt["backpressure_state"],
        },
        "tier_3_hex_perception_grid": {
            "viewbox": "0 0 600 430",
            "hex_count": len(hex_cells),
            "in_dome_hex_count": in_dome_cells,
            "origin": {"q": origin.q, "r": origin.r},
            "target": {"q": target.q, "r": target.r},
            "cells": hex_cells,
        },
        "tier_4_shadow_verifier_plan": shadow_verifier_plan,
        "tier_5_skill_slots": skill_slots,
    }
