#!/usr/bin/env python3
"""
KRYSTAL STACK // TIMELINE POSSIBILITY AUTOCONFIGURATOR
=======================================================
Analyzes any compiled or candidate Shortcut Asset Timeline (`asset_timeline_composer.py`),
explores the combinatorial space of (Loop Geometry x Display Modality x Speed Cadence x
Content Track Alignment x Terminal Skill Binding), prunes physically unsafe options via
L0–L8 & KrystalConstitutionalZ3Gate (`VITAL_MAX_HP == 6`, `UMA < 0.78`, `T <= 75.0 C`),
and auto-configures a ranked set of executable Possibility Profiles + Terminal Scripts.

Epistemic & Safety Guarantees:
  - Scores are explicitly derived structural heuristics (`DERIVED` / `SUPPORTED_WITH_SCOPE`).
  - Pruned/rejected possibilities preserve exact veto codes (`ContractViolation` rules).
  - Zero bare `assert` statements (`Delta S == 0` on invalid goal/bounds).
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.asset_timeline_composer import (
    SHORTCUT_ASSET_MACROS,
    compose_asset_timeline,
    parse_shortcut_sequence,
)
from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import (
    DISPLAY_MODALITIES,
    adapt_display_capabilities,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)
from projects.last_tribe_vulkan_hybrid_showcase.terminal_script_llm_assistant import (
    configure_terminal_script,
)

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )

VALID_AUTOCONFIG_GOALS: Tuple[str, ...] = (
    "balanced_auto",
    "monetization_focus",
    "biome_showcase",
    "thermal_safe",
    "rapid_preview",
)

# Candidate Possibility Archetypes evaluated against the timeline signature + hardware limits
POSSIBILITY_ARCHETYPES: Tuple[Dict[str, Any], ...] = (
    {
        "possibility_id": "POSS_GOLDEN_HYBRID_BALANCED",
        "title_sk": "Vyvážený Golden-Bento Hybridný Stream",
        "title_en": "Balanced Golden-Bento Hybrid Stream",
        "loop_id": "LOOP_GOLDEN_BENTO_GRID",
        "modality": "INFINITE_GEOMETRY_DOM",
        "speed_scale": 1.0,
        "recommended_skill_id": "SKILL_SHORTCUT_TIMELINE_COMPILER",
        "goal_affinity": ("balanced_auto",),
        "track_affinity": ("TRACK_UI_CARDS", "TRACK_MEDIA_BANNER", "TRACK_3D_BIOME"),
    },
    {
        "possibility_id": "POSS_FUNNEL_CONVERSION_BURST",
        "title_sk": "Rýchly Affiliate & Konverzný Lievik (2.0x)",
        "title_en": "Rapid Affiliate & Conversion Funnel (2.0x)",
        "loop_id": "LOOP_SPLIT_AFFILIATE_FUNNEL",
        "modality": "INFINITE_GEOMETRY_DOM",
        "speed_scale": 2.0,
        "recommended_skill_id": "SKILL_PURPOSE_ROOT_SYNTHESIZER",
        "goal_affinity": ("monetization_focus", "rapid_preview"),
        "track_affinity": ("TRACK_UI_CARDS", "TRACK_MEDIA_BANNER"),
    },
    {
        "possibility_id": "POSS_ISOMETRIC_BIOME_SHOWCASE",
        "title_sk": "Izometrická KBHA Bióm & CC0 3D Scéna",
        "title_en": "Isometric KBHA Biome & CC0 3D Showcase",
        "loop_id": "LOOP_ISOMETRIC_BIOME_TILES",
        "modality": "WEBGL2_INSTANCED_ARENA",
        "speed_scale": 1.0,
        "recommended_skill_id": "SKILL_INFINITE_UI_STREAM",
        "goal_affinity": ("biome_showcase",),
        "track_affinity": ("TRACK_3D_BIOME", "TRACK_MEDIA_BANNER"),
    },
    {
        "possibility_id": "POSS_HEX_MULTIWINDOW_OPERATOR",
        "title_sk": "Hex Radiálna Mriežka & Multi-Window Operátor",
        "title_en": "Hex Radial Dock & Multi-Window Robotics Operator",
        "loop_id": "LOOP_HEX_RADIAL_DOCK",
        "modality": "MULTI_WINDOW_COOP_SURFACE",
        "speed_scale": 1.25,
        "recommended_skill_id": "SKILL_INFINITE_UI_STREAM",
        "goal_affinity": ("balanced_auto", "biome_showcase"),
        "track_affinity": ("TRACK_3D_BIOME", "TRACK_TELEMETRY_GUARD"),
    },
    {
        "possibility_id": "POSS_THERMAL_SAFE_5ZONE_SVG",
        "title_sk": "Tepelne Bezpečný 5-Zónový Zero-WebGL Režim",
        "title_en": "Thermal/UMA Safe 5-Zone Zero-WebGL Surface",
        "loop_id": "LOOP_5ZONE_HUD_CANVAS",
        "modality": "WIREFRAME_SVG_ZERO_WEBGL",
        "speed_scale": 0.75,
        "recommended_skill_id": "SKILL_DISPLAY_ADAPT_CALIBRATOR",
        "goal_affinity": ("thermal_safe",),
        "track_affinity": ("TRACK_TELEMETRY_GUARD", "TRACK_UI_CARDS"),
    },
    {
        "possibility_id": "POSS_HEADLESS_AUTOMATION_CLI",
        "title_sk": "Bezhlavá GraphQL & CI Terminálová Automatizácia (2.5x)",
        "title_en": "Headless GraphQL & CI Terminal Automation (2.5x)",
        "loop_id": "LOOP_SPLIT_AFFILIATE_FUNNEL",
        "modality": "GRAPHQL_HEADLESS_PROJECTION",
        "speed_scale": 2.5,
        "recommended_skill_id": "SKILL_PYTEST_VERIFIER",
        "goal_affinity": ("rapid_preview",),
        "track_affinity": ("TRACK_TELEMETRY_GUARD", "TRACK_MEDIA_BANNER"),
    },
)


def autoconfigure_possibilities_from_timeline(
    *,
    shortcut_sequence: Union[str, Sequence[str]] = "1 -> 2 -> 3 -> 5",
    target_goal: str = "balanced_auto",
    uma_utilization: float = 0.44,
    ambient_temp_c: float = 64.0,
    measured_fps: float = 58.0,
    viewport_width_px: int = 1280,
    context_topic: str = "Krystal Stack Timeline Possibility Matrix",
    emit_telemetry_log: bool = False,
) -> Dict[str, Any]:
    """
    Analyze a timeline's shortcut composition and runtime bounds to automatically
    generate, prune, score, and configure the top executable Possibility Profile.
    """
    if target_goal not in VALID_AUTOCONFIG_GOALS:
        raise ContractViolation(
            f"Unknown target_goal='{target_goal}'; expected one of {VALID_AUTOCONFIG_GOALS}",
            violation_code="ERR_AUTOCONFIG_GOAL",
        )

    # Validate baseline timeline + constitutional hardware adaptation (raises ContractViolation on UMA>=0.78 or T>75)
    baseline_tl = compose_asset_timeline(
        shortcut_sequence=shortcut_sequence,
        loop_id="LOOP_GOLDEN_BENTO_GRID",
        context_topic=context_topic,
        canvas_width=float(max(320, min(960, viewport_width_px - 32))),
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        measured_fps=measured_fps,
        emit_telemetry_log=False,
    )
    adapt = adapt_display_capabilities(
        measured_fps=measured_fps,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        viewport_width_px=viewport_width_px,
    )
    keys = parse_shortcut_sequence(shortcut_sequence)
    track_counts = baseline_tl["track_distribution"]
    total_kfs = max(1, baseline_tl["total_keyframes"])
    uma_headroom = max(0.0, (UMA_SATURATION_THRESHOLD - uma_utilization) / UMA_SATURATION_THRESHOLD)
    temp_headroom = max(0.0, (ARRHENIUS_MAX_TEMP_C - ambient_temp_c) / ARRHENIUS_MAX_TEMP_C)

    feasible: List[Dict[str, Any]] = []
    pruned: List[Dict[str, Any]] = []

    for arch in POSSIBILITY_ARCHETYPES:
        mod_spec = DISPLAY_MODALITIES[arch["modality"]]
        # Constitutional & Thermal/UMA Pruning Gate
        if uma_utilization > mod_spec["max_safe_uma"]:
            pruned.append(
                {
                    "possibility_id": arch["possibility_id"],
                    "modality": arch["modality"],
                    "prune_reason_code": "ERR_MODALITY_UMA_CEILING",
                    "prune_reason": (
                        f"Modality {arch['modality']} max_safe_uma={mod_spec['max_safe_uma']} "
                        f"exceeded by observed uma_utilization={uma_utilization}"
                    ),
                }
            )
            continue
        if adapt["css_token_state"] == "B" and mod_spec["gpu_overhead"] not in ("minimal", "negligible"):
            pruned.append(
                {
                    "possibility_id": arch["possibility_id"],
                    "modality": arch["modality"],
                    "prune_reason_code": "ERR_THERMAL_BACKPRESSURE_PRUNE",
                    "prune_reason": "DOM/WebGL2 modality pruned during State-B thermal/UMA backpressure",
                }
            )
            continue

        # Heuristic Score Calculation (explicitly derived weights summing to <= 1.0 base + goal bonus)
        matched_tracks = sum(track_counts.get(lane, 0) for lane in arch["track_affinity"])
        track_fit = round(matched_tracks / float(total_kfs), 4)
        goal_bonus = 0.28 if target_goal in arch["goal_affinity"] else 0.0
        state_b_bonus = 0.45 if (adapt["css_token_state"] == "B" and arch["modality"] == "WIREFRAME_SVG_ZERO_WEBGL") else 0.0
        cadence_score = round(min(0.20, 0.08 * arch["speed_scale"]), 4)
        safety_score = round(0.18 * min(uma_headroom, temp_headroom), 4)
        total_score = round(min(1.0, 0.35 * track_fit + goal_bonus + state_b_bonus + cadence_score + safety_score), 4)

        candidate_duration = round(baseline_tl["total_duration_s"] / arch["speed_scale"], 3)
        seq_str = " -> ".join(keys)

        feasible.append(
            {
                "possibility_id": arch["possibility_id"],
                "title_sk": arch["title_sk"],
                "title_en": arch["title_en"],
                "score": total_score,
                "score_breakdown": {
                    "track_fit": track_fit,
                    "goal_bonus": goal_bonus,
                    "state_b_resilience_bonus": state_b_bonus,
                    "cadence_score": cadence_score,
                    "safety_margin_score": safety_score,
                },
                "config": {
                    "loop_id": arch["loop_id"],
                    "modality": arch["modality"],
                    "css_token_state": adapt["css_token_state"],
                    "speed_scale": arch["speed_scale"],
                    "estimated_duration_s": candidate_duration,
                    "recommended_skill_id": arch["recommended_skill_id"],
                    "shortcut_sequence": seq_str,
                },
                "ui_apply_payload": {
                    "loop_id": arch["loop_id"],
                    "shortcut_sequence": seq_str,
                    "speed_scale": arch["speed_scale"],
                    "uma_utilization": uma_utilization,
                    "ambient_temp_c": ambient_temp_c,
                },
            }
        )

    feasible.sort(key=lambda item: item["score"], reverse=True)
    if not feasible:
        raise ContractViolation(
            "No feasible display/timeline possibilities remained after constitutional pruning (Delta S = 0)",
            violation_code="ERR_NO_FEASIBLE_POSSIBILITY",
        )

    selected = feasible[0]
    sel_cfg = selected["config"]

    # Auto-compile winning timeline AND matching LLM terminal script bundle!
    recompiled_timeline = compose_asset_timeline(
        shortcut_sequence=keys,
        loop_id=sel_cfg["loop_id"],
        context_topic=context_topic,
        speed_scale=sel_cfg["speed_scale"],
        canvas_width=float(max(320, min(960, viewport_width_px - 32))),
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        measured_fps=measured_fps,
        emit_telemetry_log=False,
    )
    assistant_bundle = configure_terminal_script(
        prompt_or_command=f"Autoconfig {sel_cfg['shortcut_sequence']} speed={sel_cfg['speed_scale']} uma={uma_utilization}",
        skill_id=sel_cfg["recommended_skill_id"],
        override_params={
            k: v
            for k, v in {
                "loop_id": sel_cfg["loop_id"],
                "shortcut_sequence": sel_cfg["shortcut_sequence"],
                "speed_scale": sel_cfg["speed_scale"],
                "uma_utilization": uma_utilization,
                "ambient_temp_c": ambient_temp_c,
                "measured_fps": measured_fps,
            }.items()
            if (
                (sel_cfg["recommended_skill_id"] == "SKILL_SHORTCUT_TIMELINE_COMPILER" and k in ("shortcut_sequence", "speed_scale"))
                or (sel_cfg["recommended_skill_id"] == "SKILL_INFINITE_UI_STREAM" and k in ("loop_id", "uma_utilization"))
                or (sel_cfg["recommended_skill_id"] == "SKILL_DISPLAY_ADAPT_CALIBRATOR" and k in ("uma_utilization", "ambient_temp_c", "measured_fps"))
            )
        },
        execute_safe=False,
        emit_telemetry_log=False,
    )

    if emit_telemetry_log:
        emit_purposeful_taxonomy_log(
            purpose_id="PURPOSE_LOGISTICS_DISPATCH",
            taxonomy_kernel="fp32_poly",
            source_domain="Autoconfig.TimelinePossibilities",
            target_domain=f"Possibility.{selected['possibility_id']}",
            grid_coord=(recompiled_timeline["keyframes"][0]["geometry"]["hex_q"], recompiled_timeline["keyframes"][0]["geometry"]["hex_r"]),
            uma_utilization=uma_utilization,
            temp_celsius=ambient_temp_c,
            evidence_class="DERIVED",
            payload_summary={
                "target_goal": target_goal,
                "feasible_count": len(feasible),
                "pruned_count": len(pruned),
                "selected_id": selected["possibility_id"],
            },
        )

    plan_hash = hashlib.sha256(
        f"{selected['possibility_id']}|{sel_cfg['shortcut_sequence']}|{target_goal}|{uma_utilization}".encode("utf-8")
    ).hexdigest()[:10]

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "evidence_status": "DERIVED",
        "autoconfig_plan_id": f"AUTO_{plan_hash.upper()}",
        "target_goal": target_goal,
        "timeline_signature": {
            "sequence_normalized": keys,
            "keyframe_count": len(keys),
            "track_distribution": track_counts,
            "hotkeys_used": [SHORTCUT_ASSET_MACROS[k].macro_id for k in keys],
        },
        "adaptation_context": adapt,
        "feasible_count": len(feasible),
        "pruned_count": len(pruned),
        "selected_possibility": selected,
        "feasible_possibilities": feasible,
        "pruned_possibilities": pruned,
        "configured_timeline": recompiled_timeline,
        "configured_terminal_scripts": assistant_bundle["generated_scripts"],
    }
