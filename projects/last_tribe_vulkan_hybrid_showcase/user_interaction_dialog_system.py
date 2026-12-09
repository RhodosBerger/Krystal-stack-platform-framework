#!/usr/bin/env python3
"""
KRYSTAL STACK // USER INTERACTION DIALOG SYSTEM (UX BEST PRACTICES)
====================================================================
Summarizes the full Krystal Stack platform into precise L0-L8 layers of
functionalities and drives reversible, pattern-verified timeline adoption
using inspected procedural variation assets (Rubik SO(3), Shuffle Rulesets,
Display Adaptation Modalities, and Shortcut Asset Macros).

UX & Constitutional Invariants:
  - Pure Projection (`Render(S) != S`): dialog previewing & cancellation leave
    authoritative timeline state strictly unmodified (`Delta S == 0`).
  - Accessible Modal Semantics: `role="dialog"`, `aria-modal="true"`, Escape
    & backdrop dismiss, focus return, progressive disclosure across 3 tabs.
  - Hard Safety Guards: `VITAL_MAX_HP == 6`, `UMA < 0.78`, `T <= 75.0 C`
    enforced via `KrystalConstitutionalZ3Gate` & `ContractViolation`.
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.asset_timeline_composer import (
    SHORTCUT_ASSET_MACROS,
    compose_asset_timeline,
)
from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import (
    DISPLAY_LAYER_CAPABILITY_MATRIX,
    adapt_display_capabilities,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)
from projects.last_tribe_vulkan_hybrid_showcase.pattern_algorithm_abstractions import (
    EXTRACTED_PATTERN_CATALOG,
    KrystalConstitutionalZ3Gate,
)
from projects.last_tribe_vulkan_hybrid_showcase.rubiks_cube_pattern_ruleset import (
    RUBIK_PATTERN_TEMPLATES,
    analyze_rubik_procedural_variations,
)


if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


UX_DIALOG_BEST_PRACTICES: Tuple[Dict[str, str], ...] = (
    {
        "practice_id": "BP_01_PROGRESSIVE_DISCLOSURE",
        "title": "L0-L8 Functional Layer Hierarchy & Progressive Disclosure",
        "rule": "Summarize hardware, adaptation, geometry, governance, and timeline tiers into structured tabs rather than flat overload.",
    },
    {
        "practice_id": "BP_02_ACCESSIBLE_ARIA_MODAL",
        "title": "ARIA Modal Semantics & Keyboard Escape Safety",
        "rule": "Use role='dialog', aria-modal='true', labelled header, Escape dismiss, and focus restoration back to trigger.",
    },
    {
        "practice_id": "BP_03_REVERSIBLE_PREVIEW_BEFORE_COMMIT",
        "title": "Pure Projection Preview Before Timeline Commit (Render(S) != S)",
        "rule": "Inspecting layers/variations computes non-mutating EDL preview; cancel/Esc strictly preserves Delta S == 0.",
    },
    {
        "practice_id": "BP_04_PATTERN_EVIDENCE_BADGES",
        "title": "Evidence-Tagged Pattern Inspection Before Asset Adoption",
        "rule": "Every variation asset displays matched PAT_01..PAT_07 invariants, entropy metric, and hardware headroom before commit.",
    },
    {
        "practice_id": "BP_05_ZERO_BLOAT_GRACEFUL_DEGRADATION",
        "title": "Thermal & UMA Zero-Bloat Dialog Rendering",
        "rule": "At UMA >= 0.70 or State B, drop box-shadow/backdrop-filter and prioritize lightweight wireframe/eco timeline adoption.",
    },
)


LAYER_MODULE_MAP: Tuple[Dict[str, Any], ...] = (
    {
        "layer_index": 0,
        "layer_id": "L0_SILICON_PDN",
        "functional_domain": "Hardware Telemetry, Win32 Clocks & Thermal Fuse",
        "modules": ("openvino_telemetry_graphql_layer.py", "linux_runtime_tuner.py"),
        "pattern_id": "PAT_06_SELF_HEALING_TRANSIENT_GOVERNOR",
        "timeline_hotkey": "3",
    },
    {
        "layer_index": 1,
        "layer_id": "L1_CHRONO_UMA",
        "functional_domain": "Chronometric 60Hz Scanout & Shared UMA Arbitration",
        "modules": ("display_adaptation_and_skill_learning.py", "main_perception_synthesizer.py"),
        "pattern_id": "PAT_05_CHRONOMETRIC_SHADOW_MULTIPLEXING",
        "timeline_hotkey": "H",
    },
    {
        "layer_index": 2,
        "layer_id": "L2_SPATIAL_SYMPLECTIC",
        "functional_domain": "Precise Geometry, Axial 37-Hex & 5-Plane Biome Projection",
        "modules": ("ui_layout_loop_engine.py", "biome_environment_interpreter.py", "godot_mortar_benchmark_template.py"),
        "pattern_id": "PAT_04_SPATIAL_HEX_HSL_BIJECTION",
        "timeline_hotkey": "2",
    },
    {
        "layer_index": 3,
        "layer_id": "L3_COGNITIVE_CADENCE",
        "functional_domain": "12-Frame Hysteretic LOD & Adaptive Threshold Calibration",
        "modules": ("render_pipeline_algorithms.py", "adaptive_threshold_sweep.py"),
        "pattern_id": "PAT_02_ASYMMETRIC_DWELL_HYSTERESIS",
        "timeline_hotkey": "3",
    },
    {
        "layer_index": 4,
        "layer_id": "L4_COORDINATION_FABRIC",
        "functional_domain": "128B Zero-Copy IPC, OpenVINO Compute & Extension Sorter",
        "modules": ("platform_peak_assets.py", "qualified_extension_sorter.py"),
        "pattern_id": "PAT_03_ZERO_COPY_ALIGNED_SLAB_PACKING",
        "timeline_hotkey": "4",
    },
    {
        "layer_index": 5,
        "layer_id": "L5_CONSTITUTIONAL_GATE",
        "functional_domain": "Z3 Invariants, ContractViolation (Delta S = 0) & Shuffle Rulesets",
        "modules": ("pattern_algorithm_abstractions.py", "shuffle_mod_ruleset_engine.py"),
        "pattern_id": "PAT_01_DUAL_MODE_ARTIFACT_AND_Z3_GATE",
        "timeline_hotkey": "1",
    },
    {
        "layer_index": 6,
        "layer_id": "L6_EXECUTION_FABRIC",
        "functional_domain": "5 Node Content Libraries & LLM Terminal Skill Assistant",
        "modules": ("content_libs.py", "terminal_script_llm_assistant.py", "skills_library.py"),
        "pattern_id": "PAT_07_MONADIC_LEGACY_TO_TAXONOMY_TRANSMUTATION",
        "timeline_hotkey": "5",
    },
    {
        "layer_index": 7,
        "layer_id": "L7_BACKPRESSURE_CONTROLLER",
        "functional_domain": "Shortcut Timeline Composer, Autoconfigurator & Mortar Sync",
        "modules": ("asset_timeline_composer.py", "timeline_possibility_autoconfigurator.py", "mortar_timeline_bridge.py"),
        "pattern_id": "PAT_02_ASYMMETRIC_DWELL_HYSTERESIS",
        "timeline_hotkey": "P",
    },
    {
        "layer_index": 8,
        "layer_id": "L8_TRANSACTIONAL_COMMIT_LEDGER",
        "functional_domain": "Rubik SO(3) Variation Rulesets, Purpose Roots & Provenance Logs",
        "modules": ("rubiks_cube_pattern_ruleset.py", "purpose_root_synthesizer.py", "cross_module_integration_structures.py"),
        "pattern_id": "PAT_07_MONADIC_LEGACY_TO_TAXONOMY_TRANSMUTATION",
        "timeline_hotkey": "4",
    },
)


VALID_ADOPTION_POLICIES: Tuple[str, ...] = (
    "balanced_all_layers",
    "zero_bloat_low_uma",
    "max_entropy_showcase",
    "custom_selection",
)


def _pattern_lookup() -> Dict[str, Dict[str, Any]]:
    return {p.pattern_id: p.to_dict() for p in EXTRACTED_PATTERN_CATALOG}


def synthesize_user_interaction_dialog(
    *,
    adoption_policy: str = "balanced_all_layers",
    rubik_template_id: str = "RUBIK_SUPERFLIP",
    rubik_orientation_index: int = 0,
    selected_variation_indices: Optional[Sequence[int]] = None,
    uma_utilization: float = 0.44,
    ambient_temp_c: float = 64.0,
    measured_fps: float = 58.0,
    vital_hp: int = VITAL_MAX_HP,
    commit_adoption: bool = False,
    emit_telemetry_log: bool = False,
) -> Dict[str, Any]:
    """
    Build the complete UX-best-practices Interaction Dialog model summarizing L0-L8
    functionalities, pattern-inspected procedural variation assets, and reversible
    or committed multi-track timeline adoption.
    """
    if adoption_policy not in VALID_ADOPTION_POLICIES:
        raise ContractViolation(
            f"Unknown adoption_policy='{adoption_policy}'; valid={VALID_ADOPTION_POLICIES}",
            violation_code="ERR_DIALOG_POLICY_UNKNOWN",
        )
    if rubik_template_id not in RUBIK_PATTERN_TEMPLATES:
        raise ContractViolation(
            f"Unknown rubik_template_id='{rubik_template_id}'",
            violation_code="ERR_RUBIK_TEMPLATE_UNKNOWN",
        )
    if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
        raise ContractViolation(
            f"vital_hp={vital_hp} outside [0, {VITAL_MAX_HP}] (Delta S = 0)",
            violation_code="ERR_DIALOG_VITAL_HP",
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

    adapt = adapt_display_capabilities(
        measured_fps=measured_fps,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
    )
    zero_bloat = bool(adapt["css_token_state"] == "B")
    patterns_by_id = _pattern_lookup()
    cap_by_layer = {entry["layer_enum"]: entry for entry in DISPLAY_LAYER_CAPABILITY_MATRIX}

    # 1. Build L0-L8 Functional Layer Summary
    functional_layers: List[Dict[str, Any]] = []
    for meta in LAYER_MODULE_MAP:
        lid = meta["layer_id"]
        cap = cap_by_layer[lid]
        pat = patterns_by_id[meta["pattern_id"]]
        degraded = False
        if lid == "L0_SILICON_PDN" and ambient_temp_c >= 72.5:
            degraded = True
        elif lid in ("L1_CHRONO_UMA", "L3_COGNITIVE_CADENCE", "L7_BACKPRESSURE_CONTROLLER") and uma_utilization >= 0.70:
            degraded = True

        functional_layers.append(
            {
                "layer_index": meta["layer_index"],
                "layer_id": lid,
                "functional_domain": meta["functional_domain"],
                "display_role": cap["display_role"],
                "presentation_binding": cap["presentation_binding"],
                "degradation_rule": cap["degradation_rule"],
                "bound_modules": list(meta["modules"]),
                "pattern_id": pat["pattern_id"],
                "pattern_abstraction": pat["translated_abstraction"],
                "pattern_invariant": pat["invariant_law"],
                "timeline_hotkey": meta["timeline_hotkey"],
                "layer_status": "STATE_B_GUARDED" if degraded else "NOMINAL_STATE_A",
            }
        )

    # 2. Inspect Variation Assets via Extracted Patterns (Rubik SO(3) + Procedural Modes + Macros)
    rubik_sim = analyze_rubik_procedural_variations(
        template_id=rubik_template_id,
        orientation_index=rubik_orientation_index,
        variation_count=4,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
    )
    hotkeys_for_modes = ("1", "2", "3", "4")
    target_layers_for_modes = (
        "L4_COORDINATION_FABRIC",
        "L2_SPATIAL_SYMPLECTIC",
        "L5_CONSTITUTIONAL_GATE",
        "L8_TRANSACTIONAL_COMMIT_LEDGER",
    )
    mode_patterns: Dict[str, Tuple[str, ...]] = {
        "WEBGL2_VOXEL_27": ("PAT_03_ZERO_COPY_ALIGNED_SLAB_PACKING", "PAT_02_ASYMMETRIC_DWELL_HYSTERESIS"),
        "SVG_UNFOLDED_NET": ("PAT_01_DUAL_MODE_ARTIFACT_AND_Z3_GATE", "PAT_06_SELF_HEALING_TRANSIENT_GOVERNOR"),
        "GOLDEN_BENTO_FACES": ("PAT_04_SPATIAL_HEX_HSL_BIJECTION", "PAT_05_CHRONOMETRIC_SHADOW_MULTIPLEXING"),
        "HEX_PROJECTION_LATTICE": ("PAT_04_SPATIAL_HEX_HSL_BIJECTION", "PAT_07_MONADIC_LEGACY_TO_TAXONOMY_TRANSMUTATION"),
    }

    inspected_assets: List[Dict[str, Any]] = []
    for idx, var in enumerate(rubik_sim["variations"]):
        mode_id = var["procedural_render_mode"]
        hotkey = hotkeys_for_modes[idx % len(hotkeys_for_modes)]
        macro = SHORTCUT_ASSET_MACROS[hotkey]
        matched_pat_ids = list(mode_patterns.get(mode_id, ("PAT_01_DUAL_MODE_ARTIFACT_AND_Z3_GATE",)))
        gpu_heavy = mode_id == "WEBGL2_VOXEL_27"
        eco_safe = not (zero_bloat and gpu_heavy)

        inspected_assets.append(
            {
                "variation_index": idx,
                "asset_id": var["node_id"],
                "title": var["title"],
                "procedural_render_mode": mode_id,
                "orientation_so3_index": var["orientation_so3_index"],
                "entropy_bits": var["metrics"]["binary_transition_entropy_bits"],
                "cubies_instanced": var["cubies_instanced"],
                "f32_slab_bytes": var["f32_slab_bytes"],
                "target_layer": target_layers_for_modes[idx % len(target_layers_for_modes)],
                "matched_patterns": matched_pat_ids,
                "inspection_verdict": "PASS_PATTERNS_ECO" if eco_safe else "DEFER_TO_WIREFRAME_STATE_B",
                "timeline_hotkey": "H" if (zero_bloat and gpu_heavy) else hotkey,
                "macro_id": macro.macro_id,
                "track_lane": macro.track_lane,
                "linked_ruleset_id": rubik_sim["linked_shuffle_preview"]["ruleset_id"],
            }
        )

    # 3. Select Variation Assets per Adoption Policy & Compile Timeline Preview / Commit
    if selected_variation_indices is not None and len(selected_variation_indices) > 0:
        chosen_indices: List[int] = []
        for raw_idx in selected_variation_indices:
            iv = int(raw_idx)
            if iv < 0 or iv >= len(inspected_assets):
                raise ContractViolation(
                    f"selected_variation_index={iv} out of range [0, {len(inspected_assets) - 1}] (Delta S = 0)",
                    violation_code="ERR_DIALOG_VARIATION_INDEX",
                )
            if iv not in chosen_indices:
                chosen_indices.append(iv)
    elif adoption_policy == "custom_selection":
        raise ContractViolation(
            "adoption_policy='custom_selection' requires non-empty selected_variation_indices (Delta S = 0)",
            violation_code="ERR_DIALOG_EMPTY_CUSTOM_SELECTION",
        )
    elif adoption_policy == "zero_bloat_low_uma":
        chosen_indices = [1, 2, 3]  # Excludes WEBGL2_VOXEL_27; finishes with wireframe eco modes
    elif adoption_policy == "max_entropy_showcase":
        chosen_indices = sorted(
            range(len(inspected_assets)),
            key=lambda i: (-float(inspected_assets[i]["entropy_bits"]), i),
        )
    else:  # balanced_all_layers
        chosen_indices = [0, 1, 2, 3]

    adopted_hotkeys: List[str] = [inspected_assets[i]["timeline_hotkey"] for i in chosen_indices]
    if zero_bloat and "H" not in adopted_hotkeys:
        adopted_hotkeys.append("H")
    else:
        adopted_hotkeys.append("5")  # Editorial / KSPP v1 closing beat

    adopted_sequence_dsl = " -> ".join(adopted_hotkeys)
    timeline_compiled = compose_asset_timeline(
        shortcut_sequence=adopted_sequence_dsl,
        speed_scale=1.0,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        measured_fps=measured_fps,
        emit_telemetry_log=False,
    )

    covered_layers = sorted({inspected_assets[i]["target_layer"] for i in chosen_indices})
    dialog_hash = hashlib.sha256(
        f"{adoption_policy}|{rubik_template_id}|{rubik_orientation_index}|{adopted_sequence_dsl}|{uma_utilization:.2f}".encode("utf-8")
    ).hexdigest()[:12]
    timeline_id = f"TL_{dialog_hash[:8].upper()}"
    kfs = timeline_compiled["keyframes"]
    zero_lane_overlap = all(
        kfs[i]["t_start_s"] >= kfs[i - 1]["t_end_s"] for i in range(1, len(kfs))
    )

    if emit_telemetry_log and commit_adoption:
        emit_purposeful_taxonomy_log(
            purpose_id="PURPOSE_DISTRIBUTION_GATE",
            taxonomy_kernel="fp32_poly",
            source_domain="InteractionDialog.InspectVariations",
            target_domain=f"Timeline.{timeline_id}",
            grid_coord=(0, 0),
            uma_utilization=uma_utilization,
            temp_celsius=ambient_temp_c,
            evidence_class="DERIVED",
            payload_summary={
                "adoption_policy": adoption_policy,
                "adopted_sequence": adopted_sequence_dsl,
                "chosen_variation_count": len(chosen_indices),
                "commit_adoption": True,
            },
        )

    return {
        "status": "OK",
        "dialog_id": f"UXDLG_{dialog_hash.upper()}",
        "projection_invariant": "Render(S) != S",
        "mutation_mode": "COMMITTED" if commit_adoption else "PREVIEW_ONLY",
        "delta_s_on_cancel": 0,
        "vital_max_hp": VITAL_MAX_HP,
        "vital_hp": vital_hp,
        "css_token_state": adapt["css_token_state"],
        "zero_gpu_bloat": zero_bloat,
        "best_practices": list(UX_DIALOG_BEST_PRACTICES),
        "layer_summary": {
            "total_layers": len(functional_layers),
            "covered_variation_layers": covered_layers,
            "layers": functional_layers,
        },
        "inspected_variation_assets": inspected_assets,
        "timeline_adoption": {
            "adoption_policy": adoption_policy,
            "selected_variation_indices": chosen_indices,
            "adopted_shortcut_sequence": adopted_sequence_dsl,
            "timeline_id": timeline_id,
            "total_duration_s": timeline_compiled["total_duration_s"],
            "zero_lane_overlap": zero_lane_overlap,
            "track_lanes": timeline_compiled["track_distribution"],
            "keyframes": kfs,
            "rubik_linked_ruleset_id": rubik_sim["linked_shuffle_preview"]["ruleset_id"],
        },
        "display_adaptation_snapshot": {
            "selected_modality": adapt["selected_modality"],
            "backpressure_state": adapt["backpressure_state"],
            "recommended_loop_id": adapt["recommended_loop_id"],
        },
    }
