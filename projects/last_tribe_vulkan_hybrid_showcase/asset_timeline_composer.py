#!/usr/bin/env python3
"""
KRYSTAL STACK // SHORTCUT TIMELINE COMPOSER OF ASSETS
=====================================================
Deterministic hotkey-driven asset sequencing & multi-track timeline composer
binding workspace artifacts (`.obj` CC0 KayKit meshes, `monetizacia/*.png/*.mp4`,
`dist/taxonomy_hybrid_runtime/runtime_manifest.json`), the 5 `content_libs`,
and `PreciseGeometricLayoutSolver` slots into playable, non-overlapping keyframes.

Shortcut Contracts:
  - Hotkeys `1`..`5`, `P`, `H` (also mapped cleanly from `[Q]/[W]/[E]/[R]` aliases).
  - Enforces temporal monotonicity (zero overlap per lane), `VITAL_MAX_HP == 6`,
    `UMA < 0.78`, `temp_c <= 75.0 C`, and `Render(S) != S`.
  - Zero bare `assert` statements (`ContractViolation` -> `Delta S == 0`).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs import synthesize_node_content
from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import (
    adapt_display_capabilities,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)
from projects.last_tribe_vulkan_hybrid_showcase.pattern_algorithm_abstractions import (
    KrystalConstitutionalZ3Gate,
)
from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine import (
    LAYOUT_LOOP_LIBRARY,
    PreciseGeometricLayoutSolver,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


@dataclass(frozen=True)
class ShortcutAssetMacro:
    hotkey: str
    hud_alias: str
    macro_id: str
    title: str
    track_lane: str
    content_library_id: str
    content_mode: str
    purpose_id: str
    taxonomy_kernel: str
    asset_rel_path: str
    default_duration_s: float
    transition_hint: str


SHORTCUT_ASSET_MACROS: Dict[str, ShortcutAssetMacro] = {
    "1": ShortcutAssetMacro(
        hotkey="1",
        hud_alias="Q",
        macro_id="MACRO_AFFILIATE_SLAB",
        title="Affiliate Funnel & Hero Card Drop",
        track_lane="TRACK_UI_CARDS",
        content_library_id="affiliate_funnel_lib",
        content_mode="affiliate",
        purpose_id="PURPOSE_DISTRIBUTION_GATE",
        taxonomy_kernel="fp32_poly",
        asset_rel_path="monetizacia/krystal_stack_linkedin_hero.png",
        default_duration_s=2.5,
        transition_hint="golden_ratio_slide_in",
    ),
    "2": ShortcutAssetMacro(
        hotkey="2",
        hud_alias="W",
        macro_id="MACRO_BIOME_CC0_SPAWN",
        title="KBHA Biome + CC0 KayKit Encounter",
        track_lane="TRACK_3D_BIOME",
        content_library_id="game_biome_combat_lib",
        content_mode="game",
        purpose_id="PURPOSE_LOGISTICS_DISPATCH",
        taxonomy_kernel="int8_dot",
        asset_rel_path="krystal_web_hub/godot_assets/cc0_kaykit_barbarian.obj",
        default_duration_s=3.0,
        transition_hint="isometric_hex_morph",
    ),
    "3": ShortcutAssetMacro(
        hotkey="3",
        hud_alias="E",
        macro_id="MACRO_TELEMETRY_GUARD",
        title="L0-L8 Thermal & UMA Guard Gauge",
        track_lane="TRACK_TELEMETRY_GUARD",
        content_library_id="hardware_telemetry_ui_lib",
        content_mode="hybrid",
        purpose_id="PURPOSE_THERMAL_GUARD",
        taxonomy_kernel="branch_heavy",
        asset_rel_path="dist/taxonomy_hybrid_runtime/runtime_manifest.json",
        default_duration_s=2.0,
        transition_hint="arrhenius_meter_sweep",
    ),
    "4": ShortcutAssetMacro(
        hotkey="4",
        hud_alias="R",
        macro_id="MACRO_ROBOTICS_CBF_CLIP",
        title="Robotics CBF h(x) & MLOps Edge Gate",
        track_lane="TRACK_TELEMETRY_GUARD",
        content_library_id="robotics_mlops_edge_lib",
        content_mode="hybrid",
        purpose_id="PURPOSE_CLOCK_ACTUATION",
        taxonomy_kernel="mem_stream",
        asset_rel_path="krystal_web_hub/godot_assets/cc0_kaykit_knight.obj",
        default_duration_s=2.5,
        transition_hint="spsc_ring_pulse",
    ),
    "5": ShortcutAssetMacro(
        hotkey="5",
        hud_alias="T",
        macro_id="MACRO_EDITORIAL_CAROUSEL",
        title="KSPP v1 / Community Social Card",
        track_lane="TRACK_MEDIA_BANNER",
        content_library_id="editorial_community_kit_lib",
        content_mode="affiliate",
        purpose_id="PURPOSE_DISTRIBUTION_GATE",
        taxonomy_kernel="fp32_poly",
        asset_rel_path="monetizacia/krystal_stack_social_battle_card.png",
        default_duration_s=2.5,
        transition_hint="state_a_b_crossfade",
    ),
    "P": ShortcutAssetMacro(
        hotkey="P",
        hud_alias="Shift+P",
        macro_id="MACRO_SHOWCASE_VIDEO_CUT",
        title="Gameplay MP4 Showcase & Purpose Root",
        track_lane="TRACK_MEDIA_BANNER",
        content_library_id="game_biome_combat_lib",
        content_mode="game",
        purpose_id="PURPOSE_TRANSMUTE_IPC",
        taxonomy_kernel="mem_stream",
        asset_rel_path="monetizacia/krystal_stack_gameplay_showcase.mp4",
        default_duration_s=4.0,
        transition_hint="cut_on_vsync_shadow",
    ),
    "H": ShortcutAssetMacro(
        hotkey="H",
        hud_alias="Shift+H",
        macro_id="MACRO_WIREFRAME_CUTOVER",
        title="Hysteresis State-B Wireframe Fallback",
        track_lane="TRACK_UI_CARDS",
        content_library_id="hardware_telemetry_ui_lib",
        content_mode="hybrid",
        purpose_id="PURPOSE_THERMAL_GUARD",
        taxonomy_kernel="branch_heavy",
        asset_rel_path="projects/last_tribe_vulkan_hybrid_showcase/web/infinite_layout_autocomplete_studio.html",
        default_duration_s=2.0,
        transition_hint="zero_reflow_state_b",
    ),
}

HUD_ALIAS_TO_HOTKEY: Dict[str, str] = {
    macro.hud_alias.upper(): key for key, macro in SHORTCUT_ASSET_MACROS.items()
}


def parse_shortcut_sequence(sequence_input: Union[str, Sequence[str]]) -> List[str]:
    """Parse DSL strings ('1 -> 2 -> P', 'Q,W,E,R', '1234') or lists into normalized hotkeys."""
    if isinstance(sequence_input, str):
        stripped = sequence_input.strip()
        if not stripped:
            raise ContractViolation("Shortcut sequence cannot be empty", violation_code="ERR_TIMELINE_EMPTY")
        tokens = [t for t in re.split(r"[\s,>+|;/\-]+", stripped) if t]
        if len(tokens) == 1 and len(tokens[0]) > 1 and tokens[0].upper() not in SHORTCUT_ASSET_MACROS and tokens[0].upper() not in HUD_ALIAS_TO_HOTKEY:
            # Support compact chars like "123P"
            tokens = list(tokens[0])
    else:
        tokens = [str(t).strip() for t in sequence_input if str(t).strip()]

    if not tokens:
        raise ContractViolation("Shortcut sequence yielded zero keys", violation_code="ERR_TIMELINE_EMPTY")

    normalized: List[str] = []
    for raw in tokens:
        up = raw.upper()
        if up in SHORTCUT_ASSET_MACROS:
            normalized.append(up)
        elif up in HUD_ALIAS_TO_HOTKEY:
            normalized.append(HUD_ALIAS_TO_HOTKEY[up])
        else:
            raise ContractViolation(
                f"Unknown shortcut key '{raw}'; valid keys={sorted(SHORTCUT_ASSET_MACROS)} or aliases={sorted(HUD_ALIAS_TO_HOTKEY)}",
                violation_code="ERR_TIMELINE_SHORTCUT_UNKNOWN",
            )
    if len(normalized) > 32:
        raise ContractViolation(
            f"Sequence length {len(normalized)} exceeds safe 32-keyframe cap",
            violation_code="ERR_TIMELINE_LENGTH_CAP",
        )
    return normalized


def list_shortcut_macros() -> Dict[str, Any]:
    """Return all registered asset shortcut macros along with on-disk asset existence checks."""
    macros_out: List[Dict[str, Any]] = []
    for macro in SHORTCUT_ASSET_MACROS.values():
        asset_full = REPO_ROOT / macro.asset_rel_path
        macros_out.append(
            {
                **asdict(macro),
                "asset_exists_on_disk": asset_full.is_file(),
            }
        )
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "macro_count": len(macros_out),
        "macros": macros_out,
        "example_sequences": ["1 -> 2 -> 3 -> 5", "Q -> W -> E -> R", "1 -> 2 -> P -> H"],
    }


def _format_tc(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds % 60.0
    return f"00:{mins:02d}:{secs:05.2f}"


def compose_asset_timeline(
    *,
    shortcut_sequence: Union[str, Sequence[str]] = "1 -> 2 -> 3 -> 5",
    loop_id: str = "LOOP_GOLDEN_BENTO_GRID",
    context_topic: str = "Krystal Stack Shortcut Timeline Mix",
    speed_scale: float = 1.0,
    canvas_width: float = 960.0,
    uma_utilization: float = 0.44,
    ambient_temp_c: float = 64.0,
    measured_fps: float = 58.0,
    emit_telemetry_log: bool = False,
) -> Dict[str, Any]:
    """
    Compile a hotkey sequence into deterministic, non-overlapping multi-track
    keyframes bound to workspace assets, precise geometry rects, and L0–L8 limits.
    """
    if loop_id not in LAYOUT_LOOP_LIBRARY:
        raise ContractViolation(f"Unknown loop_id={loop_id}", violation_code="ERR_LOOP_ID_UNKNOWN")
    if speed_scale <= 0.1 or speed_scale > 4.0:
        raise ContractViolation(
            f"speed_scale={speed_scale} outside safe bounds (0.1, 4.0]",
            violation_code="ERR_TIMELINE_SPEED_SCALE",
        )

    gate = KrystalConstitutionalZ3Gate()
    gate.check_invariants(
        {
            "vital_max_hp": VITAL_MAX_HP,
            "vital_hp": VITAL_MAX_HP,
            "uma_utilization": uma_utilization,
            "temp_celsius": ambient_temp_c,
        }
    )
    adapt = adapt_display_capabilities(
        measured_fps=measured_fps,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        viewport_width_px=int(canvas_width),
    )

    keys = parse_shortcut_sequence(shortcut_sequence)
    spec = LAYOUT_LOOP_LIBRARY[loop_id]
    solver = PreciseGeometricLayoutSolver()

    t_cursor_s = 0.0
    keyframes: List[Dict[str, Any]] = []
    lane_counts: Dict[str, int] = {}

    for idx, key in enumerate(keys):
        macro = SHORTCUT_ASSET_MACROS[key]
        dur_s = round(macro.default_duration_s / speed_scale, 3)
        t_start_s = round(t_cursor_s, 3)
        t_end_s = round(t_start_s + dur_s, 3)
        t_cursor_s = t_end_s

        rect = solver.compute_rect(spec, idx, canvas_width=canvas_width, min_gap_px=spec.min_gap_px)
        node_content = synthesize_node_content(
            library_id=macro.content_library_id,
            index=idx,
            context_ring=1 + (idx // 4),
            context_topic=context_topic,
            hex_q=rect.hex_q,
            hex_r=rect.hex_r,
            phi_ratio=rect.phi_ratio,
            z_layer=rect.z_layer,
            uma_utilization=uma_utilization,
            ambient_temp_c=ambient_temp_c,
            vital_hp=VITAL_MAX_HP,
            expansion_hint=f"Next beat via [{key}/{macro.hud_alias}] -> {macro.transition_hint}",
            content_mode=macro.content_mode,
        )

        asset_path = REPO_ROOT / macro.asset_rel_path
        lane_counts[macro.track_lane] = lane_counts.get(macro.track_lane, 0) + 1
        kf_hash = hashlib.sha256(f"{key}|{idx}|{context_topic}|{t_start_s}".encode("utf-8")).hexdigest()[:10]
        keyframes.append(
            {
                "keyframe_id": f"KF_{idx:02d}_{kf_hash.upper()}",
                "step_index": idx,
                "hotkey": macro.hotkey,
                "hud_alias": macro.hud_alias,
                "macro_id": macro.macro_id,
                "track_lane": macro.track_lane,
                "t_start_s": t_start_s,
                "t_end_s": t_end_s,
                "duration_s": dur_s,
                "timecode_range": f"{_format_tc(t_start_s)} -> {_format_tc(t_end_s)}",
                "transition_hint": macro.transition_hint,
                "asset_rel_path": macro.asset_rel_path,
                "asset_exists_on_disk": asset_path.is_file(),
                "purpose_id": macro.purpose_id,
                "taxonomy_kernel": macro.taxonomy_kernel,
                "content_node": node_content,
                "geometry": {
                    "x": rect.x,
                    "y": rect.y,
                    "w": rect.w,
                    "h": rect.h,
                    "z_layer": rect.z_layer,
                    "zone_id": rect.zone_id,
                    "hex_q": rect.hex_q,
                    "hex_r": rect.hex_r,
                    "phi_ratio": rect.phi_ratio,
                },
            }
        )

    # Verify strict temporal non-overlap / monotonicity
    for i in range(1, len(keyframes)):
        if keyframes[i]["t_start_s"] < keyframes[i - 1]["t_end_s"]:
            raise ContractViolation(
                "Temporal overlap detected in compiled asset timeline",
                violation_code="ERR_TIMELINE_TEMPORAL_OVERLAP",
            )

    edl_lines = [
        f"{kf['step_index']:02d}  [{kf['hotkey']}/{kf['hud_alias']}]  {kf['timecode_range']}  {kf['track_lane']}  {kf['asset_rel_path']}  ({kf['transition_hint']})"
        for kf in keyframes
    ]

    if emit_telemetry_log and keyframes:
        emit_purposeful_taxonomy_log(
            purpose_id="PURPOSE_LOGISTICS_DISPATCH",
            taxonomy_kernel="mem_stream",
            source_domain="Composer.ShortcutTimeline",
            target_domain=f"Loop.{loop_id}",
            grid_coord=(keyframes[-1]["geometry"]["hex_q"], keyframes[-1]["geometry"]["hex_r"]),
            uma_utilization=uma_utilization,
            temp_celsius=ambient_temp_c,
            evidence_class="DERIVED",
            payload_summary={
                "sequence": "->".join(keys),
                "total_duration_s": round(t_cursor_s, 3),
                "keyframe_count": len(keyframes),
            },
        )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "projection_invariant": "Render(S) != S",
        "sequence_normalized": keys,
        "loop_id": loop_id,
        "total_keyframes": len(keyframes),
        "total_duration_s": round(t_cursor_s, 3),
        "track_distribution": lane_counts,
        "adaptation_decision": adapt,
        "edl_cutlist": edl_lines,
        "keyframes": keyframes,
    }
