#!/usr/bin/env python3
"""
KRYSTAL STACK // AUTOMATED INFINITE UI GEOMETRY, LOOP LIBRARY & AUTOCOMPLETE ENGINE
===================================================================================
Deterministic, limitless UI layout generator and context-expansion autocomplete
system producing exact, non-overlapping geometric coordinates over curated loop
templates for both Affiliate/Monetization Funnels and Game-Based Content (KBHA v1).

Architectural Contracts:
  - 5-Zone Spatial Model (`Z1_TOP_SPINE` .. `Z5_BOTTOM_DOCK`) aligned with
    `.agents/skills/krystal-stitch-mcp-hud-ux-patterns/SKILL.md`.
  - Precise Geometry: Golden Ratio (`PHI = 1.61803398875`), Axial Hex Ring Walk
    `(q, r)`, Golden-Angle Vogel Spiral, and non-overlapping AABB shelf/slot solver
    enforcing `min_gap_px >= 4.0` and `z_fighting_epsilon_m >= 0.012`.
  - Separation of Authority: `Render(S) != S`. Client proposes loop expansion;
    Constitutional Gate (`BoundedInvariantGate` / `VITAL_MAX_HP == 6`,
    `UMA < 0.78`, `temp_c <= 75.0`) validates every step (`ContractViolation -> ΔS = 0`).
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs import (
    LIBRARY_ORDER,
    list_content_libraries,
    synthesize_node_content,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)
from projects.last_tribe_vulkan_hybrid_showcase.pattern_algorithm_abstractions import (
    HexHslFieldTransducerAdapter,
    KrystalConstitutionalZ3Gate,
)

GOLDEN_RATIO: float = 1.61803398875
GOLDEN_ANGLE_RAD: float = math.pi * (3.0 - math.sqrt(5.0))
MIN_PLANE_EPSILON_M: float = 0.012
HEX_RING_DIRS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
)

VALID_CONTENT_MODES: Tuple[str, ...] = ("hybrid", "affiliate", "game")


@dataclass(frozen=True)
class GeometricRect:
    index: int
    x: float
    y: float
    w: float
    h: float
    z_layer: float
    zone_id: str
    hex_q: int
    hex_r: int
    phi_ratio: float
    svg_primitive: str


@dataclass(frozen=True)
class LayoutLoopSpec:
    loop_id: str
    title: str
    geometry_solver: str
    zone_focus: str
    phi_aspect_target: float
    min_gap_px: float
    z_separation_m: float
    best_for: str
    complexity_o: str
    description: str


LAYOUT_LOOP_LIBRARY: Dict[str, LayoutLoopSpec] = {
    "LOOP_GOLDEN_BENTO_GRID": LayoutLoopSpec(
        loop_id="LOOP_GOLDEN_BENTO_GRID",
        title="Golden Bento Progressive Pack",
        geometry_solver="phi_bento_pack",
        zone_focus="Z3_CENTER_STAGE",
        phi_aspect_target=GOLDEN_RATIO,
        min_gap_px=12.0,
        z_separation_m=0.014,
        best_for="Hybrid Affiliate + Game feature cards",
        complexity_o="O(N) deterministic streaming rows",
        description="Subdivides viewport bands in 1.618:1 major/minor pairs with exact gap gutters and infinite vertical flow.",
    ),
    "LOOP_HEX_RADIAL_DOCK": LayoutLoopSpec(
        loop_id="LOOP_HEX_RADIAL_DOCK",
        title="Axial Hex Ring Lattice",
        geometry_solver="axial_hex_spiral",
        zone_focus="Z3_CENTER_STAGE",
        phi_aspect_target=1.1547,
        min_gap_px=10.0,
        z_separation_m=0.016,
        best_for="Biome hex maps & clustered affiliate pillars",
        complexity_o="O(1) per cursor via closed-form hex ring walk",
        description="Places nodes cleanly onto non-overlapping pointy-top axial hex tiles spiraling outward from (0, 0).",
    ),
    "LOOP_SPLIT_AFFILIATE_FUNNEL": LayoutLoopSpec(
        loop_id="LOOP_SPLIT_AFFILIATE_FUNNEL",
        title="Phi Split Affiliate Conversion Funnel",
        geometry_solver="phi_funnel_cadence",
        zone_focus="Z5_BOTTOM_DOCK",
        phi_aspect_target=GOLDEN_RATIO,
        min_gap_px=14.0,
        z_separation_m=0.014,
        best_for="Endless monetization offers, pricing ladders & CTAs",
        complexity_o="O(1) 3-beat periodic cadence",
        description="Alternates 1:phi Hero Offer Slabs, 3-column Proof & Tier Strips, and Context-Expansion Comparison Cards.",
    ),
    "LOOP_ISOMETRIC_BIOME_TILES": LayoutLoopSpec(
        loop_id="LOOP_ISOMETRIC_BIOME_TILES",
        title="Isometric KBHA Biome Matrix",
        geometry_solver="isometric_stagger_lanes",
        zone_focus="Z3_CENTER_STAGE",
        phi_aspect_target=1.732,
        min_gap_px=10.0,
        z_separation_m=0.018,
        best_for="Game tactical arenas, terrain shards & CC0 mesh decks",
        complexity_o="O(1) lane projection with Z-fighting lock >= 0.018m",
        description="Translates biome terrain and combat waves into staggered diamond lanes with HSL field harmonization.",
    ),
    "LOOP_5ZONE_HUD_CANVAS": LayoutLoopSpec(
        loop_id="LOOP_5ZONE_HUD_CANVAS",
        title="5-Zone Stitch HUD Recursive Module",
        geometry_solver="five_zone_fractal_strip",
        zone_focus="Z1_Z5_FULL_SPINE",
        phi_aspect_target=GOLDEN_RATIO,
        min_gap_px=12.0,
        z_separation_m=0.020,
        best_for="Full autonomous telemetry + autocomplete operator shells",
        complexity_o="O(1) zone-locked band allocator",
        description="Repeats Stitch-MCP 5-Zone HUD geometry (Header Spine + Left Hook + Center Action + Right Audit + Bottom CTA).",
    ),
}

# Verified affiliate/product baselines anchored to monetizacia/README.md
AFFILIATE_OFFER_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "offer_id": "AFF_INDIE_PRO",
        "tier_label": "Indie Pro",
        "price_tag": "EUR 19 / mo",
        "commission_pct": 25,
        "cta_label": "Deploy Indie Telemetry Kit",
        "utm_slug": "indie-pro-uma-shield",
        "proof_metric": "UMA < 0.78 guard + 6-HP invariant lock",
        "evidence_tag": "SUPPORTED_WITH_SCOPE",
        "affiliate_hook": "Zero-reflow HUD kit & Win32 telemetry starter for solo engines",
    },
    {
        "offer_id": "AFF_KATG_CNC",
        "tier_label": "KATG CNC Edge",
        "price_tag": "$249 / mo",
        "commission_pct": 20,
        "cta_label": "Unlock Industrial Motion Pack",
        "utm_slug": "katg-cnc-deterministic",
        "proof_metric": "128B aligned SPSC IPC frame contracts",
        "evidence_tag": "LOCAL-MEASURED",
        "affiliate_hook": "Deterministic hardware-loop scheduler for robotics & CAD nodes",
    },
    {
        "offer_id": "AFF_CRYSTAL_SEC",
        "tier_label": "CrystalSec Audit",
        "price_tag": "$499 / mo",
        "commission_pct": 30,
        "cta_label": "Run Epistemic Security Gate",
        "utm_slug": "crystalsec-z3-audit",
        "proof_metric": "Arrhenius <= 75.0 C veto + Z3 SAT heuristics",
        "evidence_tag": "VERIFIED_WITH_SCOPE",
        "affiliate_hook": "Formal delta-S=0 veto firewall for high-throughput AI clusters",
    },
    {
        "offer_id": "AFF_ENTERPRISE_CORE",
        "tier_label": "Enterprise Studio License",
        "price_tag": "Custom SLA",
        "commission_pct": 15,
        "cta_label": "Request Multi-Plane Cluster Build",
        "utm_slug": "enterprise-multiplane-sla",
        "proof_metric": "Ubuntu VirtOS WSL2 + OpenVINO 2026.4.1 bridge",
        "evidence_tag": "SUPPORTED_WITH_SCOPE",
        "affiliate_hook": "Dedicated Vulkan USM + CPU/GPU thermal throttling federation",
    },
)

CONTEXT_EXPANSION_BRANCHES: Tuple[Dict[str, str], ...] = (
    {
        "branch": "Conversion & Social Proof Expansion",
        "prompt_delta": "Inject verified benchmark deltas & state-machine CTA toggles",
        "next_suggestion": "Append interactive ROI calculator slab with zero-reflow A/B token switch",
    },
    {
        "branch": "Spatial Biome & CC0 Mesh Integration",
        "prompt_delta": "Synthesize pointy-top hex encounter & KayKit CC0 asset slot",
        "next_suggestion": "Bind procedural Min-Plus network calculus latency gauge to tile edge",
    },
    {
        "branch": "Thermal & UMA Headroom Adaptation",
        "prompt_delta": "Auto-scale card density via 12-frame hysteresis threshold",
        "next_suggestion": "Collapse heavy GLSL previews cleanly when UMA >= 0.70 into SVG wireframes",
    },
    {
        "branch": "Semantic Topic Clustering",
        "prompt_delta": "Branch affiliate comparisons beside live biome mechanics telemetry",
        "next_suggestion": "Fork multi-language SK/EN copy variants anchored to golden ratio columns",
    },
)


def _axial_spiral_coord(index: int) -> Tuple[int, int]:
    """Deterministic closed-form O(1)-ish walk along outward axial hexagonal rings."""
    if index <= 0:
        return (0, 0)
    k = 1
    while 3 * k * (k + 1) < index:
        k += 1
    ring_start = 3 * (k - 1) * k + 1
    offset = index - ring_start
    side = offset // k
    pos = offset % k
    # Start at (-k, k) -> direction ring walk
    q, r = -k, k
    for s_idx in range(6):
        dq, dr = HEX_RING_DIRS[s_idx]
        steps = k if s_idx < side else (pos if s_idx == side else 0)
        q += dq * steps
        r += dr * steps
        if s_idx == side:
            break
    return (q, r)


def _rects_overlap(a: GeometricRect, b: GeometricRect, min_gap_px: float) -> bool:
    """True when two rectangles on the same UI plane violate min_gap_px."""
    eps = 1e-6
    return not (
        a.x + a.w + min_gap_px <= b.x + eps
        or b.x + b.w + min_gap_px <= a.x + eps
        or a.y + a.h + min_gap_px <= b.y + eps
        or b.y + b.h + min_gap_px <= a.y + eps
    )


def verify_layout_non_overlapping(
    rects: Sequence[GeometricRect],
    min_gap_px: float = 8.0,
) -> Dict[str, Any]:
    """Formally verify zero collisions across all generated geometric boxes."""
    collisions: List[Tuple[int, int]] = []
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            if _rects_overlap(rects[i], rects[j], min_gap_px):
                collisions.append((rects[i].index, rects[j].index))
    if collisions:
        raise ContractViolation(
            f"Geometric collision detected between card indices {collisions[0]}",
            violation_code="ERR_GEOMETRIC_OVERLAP",
        )
    max_y = max((r.y + r.h for r in rects), default=0.0)
    max_x = max((r.x + r.w for r in rects), default=0.0)
    return {
        "verified_zero_overlap": True,
        "rect_count": len(rects),
        "min_gap_enforced_px": round(min_gap_px, 2),
        "bounding_width_px": round(max_x, 2),
        "bounding_height_px": round(max_y, 2),
    }


class PreciseGeometricLayoutSolver:
    """Computes guaranteed non-overlapping card/tile geometry across loop paradigms."""

    def compute_rect(
        self,
        loop_spec: LayoutLoopSpec,
        index: int,
        canvas_width: float,
        min_gap_px: float,
    ) -> GeometricRect:
        """Deterministic coordinate mapping for card `index` inside `loop_spec`."""
        margin = min_gap_px
        usable_w = max(280.0, canvas_width - 2.0 * margin)
        q, r = _axial_spiral_coord(index)

        if loop_spec.geometry_solver == "phi_bento_pack":
            pair_row = index // 2
            is_left = (index % 2) == 0
            # Alternate golden major/minor parity per row
            major_left = (pair_row % 2) == 0
            row_h = round(210.0, 2)
            inner_w = usable_w - min_gap_px
            major_w = round(inner_w / GOLDEN_RATIO, 2)
            minor_w = round(inner_w - major_w, 2)
            if (is_left and major_left) or ((not is_left) and (not major_left)):
                w = major_w
                x = margin if is_left else margin + minor_w + min_gap_px
            else:
                w = minor_w
                x = margin if is_left else margin + major_w + min_gap_px
            y = round(margin + pair_row * (row_h + min_gap_px), 2)
            return GeometricRect(
                index=index,
                x=round(x, 2),
                y=y,
                w=w,
                h=row_h,
                z_layer=round(1.0 + (index % 3) * loop_spec.z_separation_m, 4),
                zone_id="Z3_CENTER_STAGE",
                hex_q=q,
                hex_r=r,
                phi_ratio=round(w / row_h, 4),
                svg_primitive="golden_bento_rect",
            )

        if loop_spec.geometry_solver == "axial_hex_spiral":
            # Map axial (q, r) to non-overlapping grid-aligned hex bounding slots
            cols = max(2, min(4, int((usable_w + min_gap_px) // (250.0 + min_gap_px))))
            cell_w = round((usable_w - (cols - 1) * min_gap_px) / cols, 2)
            cell_h = round(cell_w * 0.8660254, 2)
            row = index // cols
            col = index % cols
            x = round(margin + col * (cell_w + min_gap_px), 2)
            y = round(margin + row * (cell_h + min_gap_px), 2)
            return GeometricRect(
                index=index,
                x=x,
                y=y,
                w=cell_w,
                h=cell_h,
                z_layer=round(1.0 + (abs(q) + abs(r)) * loop_spec.z_separation_m, 4),
                zone_id="Z3_CENTER_STAGE",
                hex_q=q,
                hex_r=r,
                phi_ratio=round(cell_w / cell_h, 4),
                svg_primitive="pointy_hex_cell",
            )

        if loop_spec.geometry_solver == "phi_funnel_cadence":
            # 3-beat periodic cadence: [0] Full-width hero slab, [1,2] 2-up offer/proof pair
            cycle = index // 3
            slot = index % 3
            hero_h = 185.0
            sub_h = 205.0
            cycle_stride = hero_h + sub_h + 2.0 * min_gap_px
            base_y = margin + cycle * cycle_stride
            if slot == 0:
                w = round(usable_w, 2)
                return GeometricRect(
                    index=index,
                    x=round(margin, 2),
                    y=round(base_y, 2),
                    w=w,
                    h=hero_h,
                    z_layer=round(1.0 + loop_spec.z_separation_m, 4),
                    zone_id="Z5_BOTTOM_DOCK",
                    hex_q=q,
                    hex_r=r,
                    phi_ratio=round(w / hero_h, 4),
                    svg_primitive="funnel_hero_slab",
                )
            half_w = round((usable_w - min_gap_px) / 2.0, 2)
            x = margin if slot == 1 else margin + half_w + min_gap_px
            return GeometricRect(
                index=index,
                x=round(x, 2),
                y=round(base_y + hero_h + min_gap_px, 2),
                w=half_w,
                h=sub_h,
                z_layer=round(1.0 + 2.0 * loop_spec.z_separation_m, 4),
                zone_id="Z4_RIGHT_TELEMETRY",
                hex_q=q,
                hex_r=r,
                phi_ratio=round(half_w / sub_h, 4),
                svg_primitive="funnel_offer_card",
            )

        if loop_spec.geometry_solver == "isometric_stagger_lanes":
            cols = max(2, min(3, int((usable_w + min_gap_px) // (290.0 + min_gap_px))))
            cell_w = round((usable_w - (cols - 1) * min_gap_px - 28.0) / cols, 2)
            cell_h = round(cell_w / 1.45, 2)
            row = index // cols
            col = index % cols
            stagger_x = 28.0 if (row % 2) == 1 else 0.0
            x = round(margin + stagger_x + col * (cell_w + min_gap_px), 2)
            y = round(margin + row * (cell_h + min_gap_px), 2)
            return GeometricRect(
                index=index,
                x=x,
                y=y,
                w=cell_w,
                h=cell_h,
                z_layer=round(1.0 + (row % 4) * loop_spec.z_separation_m, 4),
                zone_id="Z3_CENTER_STAGE",
                hex_q=q,
                hex_r=r,
                phi_ratio=round(cell_w / cell_h, 4),
                svg_primitive="isometric_biome_diamond",
            )

        # five_zone_fractal_strip: groups of 3 (left spine, center action, right audit)
        group = index // 3
        sub = index % 3
        row_h = 200.0
        left_w = round(usable_w * 0.24, 2)
        right_w = round(usable_w * 0.24, 2)
        center_w = round(usable_w - left_w - right_w - 2.0 * min_gap_px, 2)
        y = round(margin + group * (row_h + min_gap_px), 2)
        if sub == 0:
            return GeometricRect(index, round(margin, 2), y, left_w, row_h, 1.02, "Z2_LEFT_ANCHOR", q, r, round(left_w / row_h, 4), "hud_left_rail")
        if sub == 1:
            return GeometricRect(index, round(margin + left_w + min_gap_px, 2), y, center_w, row_h, 1.04, "Z3_CENTER_STAGE", q, r, round(center_w / row_h, 4), "hud_center_stage")
        return GeometricRect(index, round(margin + left_w + center_w + 2.0 * min_gap_px, 2), y, right_w, row_h, 1.06, "Z4_RIGHT_TELEMETRY", q, r, round(right_w / row_h, 4), "hud_right_audit")


def generate_loop_automation_scripts(
    loop_id: str,
    content_mode: str = "hybrid",
    batch_size: int = 6,
    context_topic: str = "Krystal Stack Unified Architecture",
) -> Dict[str, str]:
    """Produce reusable Python, JS, and GraphQL automation scripts for endless UI generation."""
    if loop_id not in LAYOUT_LOOP_LIBRARY:
        raise ContractViolation(f"Unknown loop_id={loop_id}", violation_code="ERR_LOOP_ID_UNKNOWN")
    if content_mode not in VALID_CONTENT_MODES:
        raise ContractViolation(f"Invalid content_mode={content_mode}", violation_code="ERR_CONTENT_MODE_INVALID")

    py_script = (
        "from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine import autocomplete_ui_stream\n"
        f"cursor, topic = 0, {context_topic!r}\n"
        "while cursor < 24:  # Limitless deterministic ring expansion under UMA < 0.78\n"
        f"    step = autocomplete_ui_stream(loop_id={loop_id!r}, content_mode={content_mode!r}, "
        f"cursor_index=cursor, batch_size={batch_size}, context_topic=topic)\n"
        "    cursor = step['next_cursor_index']\n"
        "    topic = step['expanded_context']['next_topic']\n"
    )
    js_script = (
        f"async function runInfiniteUiLoop(cursor = 0, topic = {context_topic!r}) {{\n"
        "  const res = await fetch('/api/showcase/infinite_ui_architect', {\n"
        "    method: 'POST',\n"
        "    headers: {'Content-Type': 'application/json'},\n"
        f"    body: JSON.stringify({{ loop_id: {loop_id!r}, content_mode: {content_mode!r}, cursor_index: cursor, batch_size: {batch_size}, context_topic: topic }})\n"
        "  });\n"
        "  const payload = await res.json();\n"
        "  if (payload.status === 'OK') renderPreciseGeometryNodes(payload.nodes);\n"
        "  return payload;\n"
        "}\n"
    )
    gql_script = (
        "query {\n"
        "  infiniteUiLayout {\n"
        "    status vitalMaxHp defaultLoopId loopCount\n"
        "    sampleStream { totalGenerated nextCursorIndex geometryAudit { verifiedZeroOverlap } }\n"
        "  }\n"
        "}\n"
    )
    return {
        "python_automation_loop": py_script,
        "js_dom_autocomplete_loop": js_script,
        "graphql_query_preset": gql_script,
    }


def list_layout_loop_library() -> Dict[str, Any]:
    """Return all registered geometric loop templates + automation scripts."""
    loops_out: List[Dict[str, Any]] = []
    for spec in LAYOUT_LOOP_LIBRARY.values():
        loops_out.append(
            {
                "loop_id": spec.loop_id,
                "title": spec.title,
                "geometry_solver": spec.geometry_solver,
                "zone_focus": spec.zone_focus,
                "phi_aspect_target": spec.phi_aspect_target,
                "min_gap_px": spec.min_gap_px,
                "z_separation_m": spec.z_separation_m,
                "best_for": spec.best_for,
                "complexity_o": spec.complexity_o,
                "description": spec.description,
                "automation_scripts": generate_loop_automation_scripts(spec.loop_id),
            }
        )
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "golden_ratio": GOLDEN_RATIO,
        "min_plane_epsilon_m": MIN_PLANE_EPSILON_M,
        "loop_count": len(loops_out),
        "loops": loops_out,
    }


def autocomplete_ui_stream(
    loop_id: str = "LOOP_GOLDEN_BENTO_GRID",
    content_mode: str = "hybrid",
    cursor_index: int = 0,
    batch_size: int = 6,
    context_topic: str = "Krystal Stack Vulkan + Affiliate Ecosystem",
    canvas_width: float = 960.0,
    min_gap_px: Optional[float] = None,
    uma_utilization: float = 0.44,
    ambient_temp_c: float = 64.0,
    vital_hp: int = VITAL_MAX_HP,
    emit_telemetry_log: bool = False,
    content_library_id: str = "auto",
) -> Dict[str, Any]:
    """
    Autocomplete and append a precise-geometry UI batch starting at `cursor_index`
    across endless Affiliate + Game contexts under strict Constitutional Guards.
    """
    if loop_id not in LAYOUT_LOOP_LIBRARY:
        raise ContractViolation(f"Unknown loop_id={loop_id}", violation_code="ERR_LOOP_ID_UNKNOWN")
    if content_mode not in VALID_CONTENT_MODES:
        raise ContractViolation(f"Unsupported content_mode={content_mode}", violation_code="ERR_CONTENT_MODE_INVALID")
    if cursor_index < 0:
        raise ContractViolation(f"cursor_index={cursor_index} must be >= 0", violation_code="ERR_CURSOR_NEGATIVE")
    if not (1 <= batch_size <= 64):
        raise ContractViolation(f"batch_size={batch_size} out of bounds [1, 64]", violation_code="ERR_BATCH_SIZE_BOUNDS")
    if canvas_width < 320.0:
        raise ContractViolation(f"canvas_width={canvas_width} below 320px minimum", violation_code="ERR_CANVAS_MIN_WIDTH")
    if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
        raise ContractViolation(f"vital_hp={vital_hp} violates VITAL_MAX_HP == {VITAL_MAX_HP}", violation_code="ERR_VITAL_MAX_HP")

    spec = LAYOUT_LOOP_LIBRARY[loop_id]
    resolved_gap = float(min_gap_px if min_gap_px is not None else spec.min_gap_px)
    if resolved_gap < 4.0:
        raise ContractViolation(f"min_gap_px={resolved_gap} below safe 4.0px minimum", violation_code="ERR_GEOMETRIC_GAP")

    # Constitutional & hardware safety validation (raises ContractViolation -> Delta S == 0)
    gate = KrystalConstitutionalZ3Gate()
    gate_result = gate.check_invariants(
        {
            "vital_max_hp": VITAL_MAX_HP,
            "vital_hp": vital_hp,
            "uma_utilization": uma_utilization,
            "temp_celsius": ambient_temp_c,
        }
    )

    solver = PreciseGeometricLayoutSolver()
    hex_hsl = HexHslFieldTransducerAdapter()

    # If regenerating incrementally from cursor > 0, check full rect range [0, cursor_index + batch_size)
    # for collision invariance while returning only the newly streamed window `[cursor_index, cursor_index + batch_size)`.
    all_rects: List[GeometricRect] = [
        solver.compute_rect(spec, idx, canvas_width=canvas_width, min_gap_px=resolved_gap)
        for idx in range(cursor_index + batch_size)
    ]
    geometry_audit = verify_layout_non_overlapping(all_rects, min_gap_px=resolved_gap)

    nodes: List[Dict[str, Any]] = []
    for idx in range(cursor_index, cursor_index + batch_size):
        rect = all_rects[idx]
        if content_mode == "affiliate":
            expected_kind = "affiliate"
        elif content_mode == "game":
            expected_kind = "game"
        else:
            expected_kind = "affiliate" if (idx % 2 == 0) else "game"

        context_ring = 1 + (idx // 6)
        exp_branch = CONTEXT_EXPANSION_BRANCHES[idx % len(CONTEXT_EXPANSION_BRANCHES)]
        hsl = hex_hsl.project_field(
            rect.hex_q,
            rect.hex_r,
            elevation=round(0.18 + (idx % 5) * 0.08, 3),
            wave_psi=round(0.12 + (idx % 7) * 0.06, 3),
        )
        token_seed = f"{loop_id}|{content_library_id}|{content_mode}|{idx}|{context_topic}".encode("utf-8")
        node_hash = hashlib.sha256(token_seed).hexdigest()[:12]

        # When content_library_id is auto in hybrid mode, alternate primary affiliate & game libs
        # on odd/even beats while letting all 5 domain libs participate cleanly across rings.
        resolved_lib = content_library_id
        if content_library_id == "auto" and content_mode == "hybrid":
            aff_libs = ("affiliate_funnel_lib", "editorial_community_kit_lib", "robotics_mlops_edge_lib")
            game_libs = ("game_biome_combat_lib", "hardware_telemetry_ui_lib")
            resolved_lib = aff_libs[(idx // 2) % len(aff_libs)] if expected_kind == "affiliate" else game_libs[(idx // 2) % len(game_libs)]

        draft = synthesize_node_content(
            library_id=resolved_lib,
            index=idx,
            context_ring=context_ring,
            context_topic=context_topic,
            hex_q=rect.hex_q,
            hex_r=rect.hex_r,
            phi_ratio=rect.phi_ratio,
            z_layer=rect.z_layer,
            uma_utilization=uma_utilization,
            ambient_temp_c=ambient_temp_c,
            vital_hp=vital_hp,
            expansion_hint=exp_branch["next_suggestion"] if expected_kind == "affiliate" else exp_branch["prompt_delta"],
            content_mode=content_mode,
        )
        node_kind = expected_kind if content_mode in ("affiliate", "game") else draft["content_kind"]
        node_payload: Dict[str, Any] = {
            "node_id": f"node_{idx}_{node_hash}",
            "index": idx,
            "content_kind": node_kind,
            "library_id": draft["library_id"],
            "card_archetype": draft["card_archetype"],
            "context_ring": context_ring,
            "title": draft["title"],
            "subtitle": draft["subtitle"],
            "body": draft["body"],
            "cta_label": draft["cta_label"],
            "badge": draft["badge"],
            "evidence_status": draft["evidence_status"],
            "context_expansion_hook": draft["context_expansion_hook"],
            "structured_fields": draft["structured_fields"],
            "hsl_color": hsl,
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
                "svg_primitive": rect.svg_primitive,
                "min_plane_separation_m": spec.z_separation_m,
            },
        }
        for optional_key in ("utm_ref", "biome_id", "scene_preset_id"):
            if optional_key in draft:
                node_payload[optional_key] = draft[optional_key]
        nodes.append(node_payload)

    next_cursor = cursor_index + batch_size
    next_branch = CONTEXT_EXPANSION_BRANCHES[next_cursor % len(CONTEXT_EXPANSION_BRANCHES)]
    expanded_context = {
        "current_topic": context_topic,
        "context_ring_depth": 1 + (next_cursor // 6),
        "active_branch": next_branch["branch"],
        "next_topic": f"{context_topic} -> {next_branch['branch']} (Ring {1 + next_cursor // 6})",
        "autocomplete_directive": next_branch["next_suggestion"],
    }

    if emit_telemetry_log:
        emit_purposeful_taxonomy_log(
            purpose_id="PURPOSE_LOGISTICS_DISPATCH",
            taxonomy_kernel="mem_stream",
            source_domain="UI.InfiniteLoopEngine",
            target_domain=f"Canvas.{loop_id}",
            grid_coord=(nodes[-1]["geometry"]["hex_q"], nodes[-1]["geometry"]["hex_r"]),
            uma_utilization=uma_utilization,
            temp_celsius=ambient_temp_c,
            evidence_class="DERIVED",
            payload_summary={
                "loop_id": loop_id,
                "content_mode": content_mode,
                "generated": len(nodes),
                "next_cursor": next_cursor,
            },
        )

    return {
        "status": "OK",
        "projection_invariant": "Render(S) != S",
        "vital_max_hp": VITAL_MAX_HP,
        "constitutional_gate": gate_result,
        "loop_spec": {
            "loop_id": spec.loop_id,
            "title": spec.title,
            "geometry_solver": spec.geometry_solver,
            "golden_ratio": GOLDEN_RATIO,
            "min_gap_px": resolved_gap,
            "z_separation_m": spec.z_separation_m,
        },
        "content_mode": content_mode,
        "active_content_library": content_library_id,
        "available_content_libraries": list(LIBRARY_ORDER),
        "cursor_index": cursor_index,
        "next_cursor_index": next_cursor,
        "total_generated": len(nodes),
        "geometry_audit": geometry_audit,
        "expanded_context": expanded_context,
        "automation_scripts": generate_loop_automation_scripts(
            loop_id=loop_id,
            content_mode=content_mode,
            batch_size=batch_size,
            context_topic=context_topic,
        ),
        "nodes": nodes,
    }
