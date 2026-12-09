#!/usr/bin/env python3
"""
KRYSTAL STACK // PURPOSE ROOT SYNTHESIZER & INTENT-TO-FEATURE COMPOSER
========================================================================
Synthesizes the fundamental Roots of Purpose unifying the platform's recent
capabilities:
  - Geometric Autocomplete Loops (`ui_layout_loop_engine.py`)
  - 5 Domain Content Libraries (`content_libs/`)
  - L0–L8 Display Adaptation & CDT Skill Learning (`display_adaptation_and_skill_learning.py`)
  - Purposeful Taxonomy Logs (`VALID_LOG_PURPOSES`, `VALID_TAXONOMY_KERNELS`)

Provides the `compose_feature_from_purpose_roots(...)` pipeline: takes one
high-level purpose root (or intent prompt) plus live telemetry, negotiates L0–L8
adaptation headroom, auto-generates zero-overlap UI nodes from the matched loop
+ content library, records a skill calibration episode, and emits an auditable
Feature Blueprint (`Render(S) != S`, zero bare `assert`s, `Delta S == 0` on veto).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import (
    GLOBAL_SKILL_LEARNING_ENGINE,
    adapt_display_capabilities,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)
from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine import (
    autocomplete_ui_stream,
)

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


@dataclass(frozen=True)
class PurposeRootSpec:
    root_id: str
    title: str
    root_question: str
    purpose_id: str
    taxonomy_kernel: str
    loop_id: str
    content_library_id: str
    content_mode: str
    preferred_modality: str
    skill_id: str
    synergy_pillars: Tuple[str, ...]
    outcome_artifact: str


PURPOSE_ROOT_CATALOG: Dict[str, PurposeRootSpec] = {
    "ROOT_CONVERSION_ENGINE": PurposeRootSpec(
        root_id="ROOT_CONVERSION_ENGINE",
        title="Value & Affiliate Conversion Root",
        root_question="How do autonomous geometric layouts turn live system telemetry into verifiable conversion funnels?",
        purpose_id="PURPOSE_DISTRIBUTION_GATE",
        taxonomy_kernel="fp32_poly",
        loop_id="LOOP_SPLIT_AFFILIATE_FUNNEL",
        content_library_id="affiliate_funnel_lib",
        content_mode="affiliate",
        preferred_modality="INFINITE_GEOMETRY_DOM",
        skill_id="krystal-display-adaptation-and-skill-learning",
        synergy_pillars=("1.618:1 Hero Slabs", "Partner RevShare UTM", "Editorial KSPP Proof"),
        outcome_artifact="Zero-reflow Affiliate & Proof Landing Funnel",
    ),
    "ROOT_SPATIAL_SIMULATION": PurposeRootSpec(
        root_id="ROOT_SPATIAL_SIMULATION",
        title="Playable World & Spatial Biome Root",
        root_question="How do 5-plane biomes, CC0 meshes, and tactical waves co-render coherently under UMA limits?",
        purpose_id="PURPOSE_LOGISTICS_DISPATCH",
        taxonomy_kernel="int8_dot",
        loop_id="LOOP_ISOMETRIC_BIOME_TILES",
        content_library_id="game_biome_combat_lib",
        content_mode="game",
        preferred_modality="WEBGL2_INSTANCED_ARENA",
        skill_id="procedural-generation-pipelines",
        synergy_pillars=("KBHA 5-Plane Biome", "CC0 KayKit Assets", "TacticalEnemyDirector"),
        outcome_artifact="Instanced Isometric Biome & Fair Combat Workspace",
    ),
    "ROOT_THERMAL_PRESERVATION": PurposeRootSpec(
        root_id="ROOT_THERMAL_PRESERVATION",
        title="Constitutional Survival & Resilience Root",
        root_question="How does the UI survive thermal/UMA stress while holding VITAL_MAX_HP == 6 and Delta S == 0?",
        purpose_id="PURPOSE_THERMAL_GUARD",
        taxonomy_kernel="branch_heavy",
        loop_id="LOOP_5ZONE_HUD_CANVAS",
        content_library_id="hardware_telemetry_ui_lib",
        content_mode="hybrid",
        preferred_modality="WIREFRAME_SVG_ZERO_WEBGL",
        skill_id="krystal-stitch-mcp-hud-ux-patterns",
        synergy_pillars=("L0-L8 Sovereign Guards", "State B Zero-WebGL SVG", "Arrhenius <= 75.0 C"),
        outcome_artifact="Thermal/UMA-Safe Emergency 5-Zone HUD Surface",
    ),
    "ROOT_SKILL_EVOLUTION": PurposeRootSpec(
        root_id="ROOT_SKILL_EVOLUTION",
        title="Epistemic Learning & Robotics Twin Root",
        root_question="How do CDT calibration residuals and Control Barrier Functions upgrade skills across domains?",
        purpose_id="PURPOSE_CLOCK_ACTUATION",
        taxonomy_kernel="mem_stream",
        loop_id="LOOP_HEX_RADIAL_DOCK",
        content_library_id="robotics_mlops_edge_lib",
        content_mode="hybrid",
        preferred_modality="MULTI_WINDOW_COOP_SURFACE",
        skill_id="krystal-display-adaptation-and-skill-learning",
        synergy_pillars=("CDT Brier Calibration", "CBF h(x) Safety Margin", "ErrorPreventionRules"),
        outcome_artifact="Self-Calibrating Robotics & MLOps Multi-Window Studio",
    ),
}

ROOT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "ROOT_CONVERSION_ENGINE": ("affiliate", "funnel", "revenue", "monetiz", "offer", "utm", "marketing", "roi"),
    "ROOT_SPATIAL_SIMULATION": ("game", "biome", "combat", "hex", "mesh", "3d", "arena", "kaykit"),
    "ROOT_THERMAL_PRESERVATION": ("thermal", "uma", "battery", "safe", "veto", "survival", "wireframe", "throttle"),
    "ROOT_SKILL_EVOLUTION": ("skill", "learn", "robot", "mlops", "cbf", "calibrat", "brier", "cdt"),
}


def infer_purpose_root_from_intent(intent_prompt: str) -> str:
    """Deterministically infer the closest Purpose Root from a brief intent string."""
    lower = intent_prompt.lower()
    best_root = "ROOT_CONVERSION_ENGINE"
    best_score = -1
    for root_id, kws in ROOT_KEYWORDS.items():
        score = sum(1 for kw in kws if kw in lower)
        if score > best_score:
            best_score = score
            best_root = root_id
    return best_root if best_score > 0 else "BLEND_HYBRID"


def synthesize_purpose_roots_overview() -> Dict[str, Any]:
    """Return the unified Roots-of-Purpose taxonomy linking recent modules."""
    roots_out = [asdict(spec) for spec in PURPOSE_ROOT_CATALOG.values()]
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "projection_invariant": "Render(S) != S",
        "root_count": len(roots_out),
        "roots": roots_out,
        "blend_modes": ["BLEND_HYBRID", "AUTO_FROM_INTENT"],
        "synthesis_law": "PurposeRoot -> L0-L8 Adaptation Gate -> Loop Geometry + Content Lib -> CDT Skill Receipt",
    }


def compose_feature_from_purpose_roots(
    *,
    purpose_root_id: str = "AUTO_FROM_INTENT",
    intent_prompt: str = "Hybrid autonomous showcase pairing affiliate conversion funnels with biome telemetry",
    uma_utilization: float = 0.44,
    ambient_temp_c: float = 64.0,
    measured_fps: float = 58.0,
    viewport_width_px: int = 1280,
    batch_size: int = 4,
    emit_telemetry_log: bool = True,
) -> Dict[str, Any]:
    """
    Synthesize and execute a full feature composition directly from a Purpose Root
    or natural-language intent under L0–L8 physical adaptation & skill calibration.
    """
    resolved_root_id = purpose_root_id
    if resolved_root_id == "AUTO_FROM_INTENT":
        resolved_root_id = infer_purpose_root_from_intent(intent_prompt)

    if resolved_root_id != "BLEND_HYBRID" and resolved_root_id not in PURPOSE_ROOT_CATALOG:
        raise ContractViolation(
            f"Unknown purpose_root_id='{purpose_root_id}'",
            violation_code="ERR_PURPOSE_ROOT_UNKNOWN",
        )

    if resolved_root_id == "BLEND_HYBRID":
        active_spec = PurposeRootSpec(
            root_id="BLEND_HYBRID",
            title="Unified Multi-Root Autonomous Studio",
            root_question="Unify conversion, spatial biome simulation, thermal survival, and CDT skill evolution.",
            purpose_id="PURPOSE_TRANSMUTE_IPC",
            taxonomy_kernel="mem_stream",
            loop_id="LOOP_GOLDEN_BENTO_GRID",
            content_library_id="all",
            content_mode="hybrid",
            preferred_modality="INFINITE_GEOMETRY_DOM",
            skill_id="krystal-display-adaptation-and-skill-learning",
            synergy_pillars=("Golden Bento + 5-Lib Stream", "L0-L8 Adaptation", "CDT Skill Receipt"),
            outcome_artifact="Multi-Domain Autonomous Infinite UI Feature",
        )
    else:
        active_spec = PURPOSE_ROOT_CATALOG[resolved_root_id]

    # Stage 1: Check L0-L8 physical adaptation & backpressure
    adaptation = adapt_display_capabilities(
        measured_fps=measured_fps,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        viewport_width_px=viewport_width_px,
        preferred_modality=active_spec.preferred_modality,
    )

    # Preservation Override: if backpressure throttles/paces into Zero-WebGL State B,
    # respect the physical guard while keeping the purpose context topic intact.
    preservation_override = adaptation["backpressure_state"] != "NOMINAL"
    effective_loop = adaptation["recommended_loop_id"] if preservation_override else active_spec.loop_id
    effective_lib = (
        adaptation["recommended_content_library_id"]
        if preservation_override
        else active_spec.content_library_id
    )
    capped_batch = min(batch_size, adaptation["recommended_batch_size"])

    # Stage 2: Autocomplete zero-overlap geometric nodes from synthesized loop & library
    ui_stream = autocomplete_ui_stream(
        loop_id=effective_loop,
        content_mode=active_spec.content_mode,
        cursor_index=0,
        batch_size=capped_batch,
        context_topic=f"[{active_spec.root_id}] {intent_prompt}",
        canvas_width=float(adaptation["recommended_canvas_width_px"]),
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        vital_hp=VITAL_MAX_HP,
        emit_telemetry_log=False,
        content_library_id=effective_lib,
    )

    # Stage 3: Calibrate Skill Learning Engine
    skill_ep = GLOBAL_SKILL_LEARNING_ENGINE.record_episode(
        skill_id=active_spec.skill_id,
        predicted_fps=60.0,
        observed_fps=measured_fps,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        preferred_modality=active_spec.preferred_modality,
        emit_log=False,
    )

    # Stage 4: Record Purposeful Taxonomy Receipt
    log_receipt: Optional[Dict[str, Any]] = None
    if emit_telemetry_log:
        log_receipt = emit_purposeful_taxonomy_log(
            purpose_id=active_spec.purpose_id,
            taxonomy_kernel=active_spec.taxonomy_kernel,
            source_domain=f"PurposeRoot.{active_spec.root_id}",
            target_domain=f"Feature.{adaptation['selected_modality']}",
            grid_coord=(ui_stream["nodes"][0]["geometry"]["hex_q"], ui_stream["nodes"][0]["geometry"]["hex_r"]),
            uma_utilization=uma_utilization,
            temp_celsius=ambient_temp_c,
            evidence_class="PATTERN_CANDIDATE",
            payload_summary={
                "effective_loop": effective_loop,
                "effective_lib": effective_lib,
                "preservation_override": preservation_override,
                "node_count": len(ui_stream["nodes"]),
            },
        )

    blueprint_digest = hashlib.sha256(
        f"{active_spec.root_id}|{effective_loop}|{effective_lib}|{adaptation['selected_modality']}|{intent_prompt}".encode(
            "utf-8"
        )
    ).hexdigest()[:12]

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "projection_invariant": "Render(S) != S",
        "feature_blueprint_id": f"FEAT_{blueprint_digest.upper()}",
        "synthesized_root": asdict(active_spec),
        "preservation_override_applied": preservation_override,
        "effective_plan": {
            "loop_id": effective_loop,
            "content_library_id": effective_lib,
            "content_mode": active_spec.content_mode,
            "selected_modality": adaptation["selected_modality"],
            "css_token_state": adaptation["css_token_state"],
            "backpressure_state": adaptation["backpressure_state"],
            "node_count": len(ui_stream["nodes"]),
        },
        "adaptation_decision": adaptation,
        "skill_calibration": skill_ep["learning_summary"],
        "purposeful_log_receipt": log_receipt,
        "generated_ui_stream": ui_stream,
    }
