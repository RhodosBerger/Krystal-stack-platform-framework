#!/usr/bin/env python3
"""
KRYSTAL STACK // RULE-DRIVEN SHUFFLE MOD FOR TYPES & OBJECTS
=============================================================
Deterministic, constitutionally guarded Shuffle Mod composing typed objects
(Affiliate Offers, KBHA Biomes, CC0 KayKit 3D Meshes, Mortar Ordnance,
Hardware Telemetry Guards, Robotics CBF Nodes, and KSPP Editorial Cards)
under formal type/adjacency/quota rulesets (`SHUFFLE_RULESETS`).

Connects directly to:
  - `PreciseGeometricLayoutSolver` (exact zero-overlap coordinates)
  - `asset_timeline_composer.py` (exports shuffled `shortcut_sequence`)
  - Real workspace CC0 meshes (`krystal_web_hub/godot_assets/cc0_kaykit_*.obj`)
  - Constitutional Gates (`VITAL_MAX_HP == 6`, `UMA < 0.78`, `T <= 75.0 C`, `Delta S == 0`).

Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs.affiliate_funnel_lib import (
    AFFILIATE_OFFER_CATALOG,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs.editorial_community_kit_lib import (
    KSPP_EDITORIAL_CARDS,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs.hardware_telemetry_ui_lib import (
    TELEMETRY_WIDGET_BLUEPRINTS,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs.robotics_mlops_edge_lib import (
    ROBOTICS_MLOPS_PROFILES,
)
from projects.last_tribe_vulkan_hybrid_showcase.ml_decision_tensor_director import (
    BIOME_CATALOG,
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
    verify_layout_non_overlapping,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


@dataclass(frozen=True)
class ShuffleObjectItem:
    object_id: str
    object_type: str
    domain_group: str  # "affiliate" or "game"
    label: str
    shortcut_key: str
    asset_rel_path: str
    weight: float
    heavy_unit: bool


@dataclass(frozen=True)
class ShuffleRulesetSpec:
    ruleset_id: str
    title_sk: str
    title_en: str
    no_consecutive_same_type: bool
    no_consecutive_same_object: bool
    require_guard_after_heavy: bool
    preferred_type_cycle: Optional[Tuple[str, ...]]
    max_same_type_per_draw: int
    description_sk: str


OBJECT_TYPES: Tuple[str, ...] = (
    "TYPE_AFFILIATE_OFFER",
    "TYPE_BIOME_ARENA",
    "TYPE_CC0_UNIT_MESH",
    "TYPE_MORTAR_ORDNANCE",
    "TYPE_TELEMETRY_GUARD",
    "TYPE_ROBOTICS_MLOPS",
    "TYPE_EDITORIAL_KSPP",
)


def build_shuffle_object_pool() -> List[ShuffleObjectItem]:
    """Assemble typed object catalog grounded in real workspace modules & disk assets."""
    pool: List[ShuffleObjectItem] = []

    for offer in AFFILIATE_OFFER_CATALOG:
        pool.append(
            ShuffleObjectItem(
                object_id=offer["offer_id"],
                object_type="TYPE_AFFILIATE_OFFER",
                domain_group="affiliate",
                label=f"{offer['tier_label']} ({offer['price_tag']})",
                shortcut_key="1",
                asset_rel_path="monetizacia/krystal_stack_linkedin_hero.png",
                weight=1.1,
                heavy_unit=False,
            )
        )

    for biome in BIOME_CATALOG:
        pool.append(
            ShuffleObjectItem(
                object_id=f"BIOME_{biome['biome_id']}",
                object_type="TYPE_BIOME_ARENA",
                domain_group="game",
                label=biome["lexicon_title"],
                shortcut_key="2",
                asset_rel_path="krystal_web_hub/godot_assets/cc0_kaykit_barbarian.obj",
                weight=1.0,
                heavy_unit=True,
            )
        )

    cc0_meshes = (
        ("CC0_BARBARIAN", "KayKit Barbarian", "krystal_web_hub/godot_assets/cc0_kaykit_barbarian.obj"),
        ("CC0_KNIGHT", "KayKit Knight", "krystal_web_hub/godot_assets/cc0_kaykit_knight.obj"),
        ("CC0_MAGE", "KayKit Mage", "krystal_web_hub/godot_assets/cc0_kaykit_mage.obj"),
        ("CC0_ROGUE", "KayKit Rogue Hooded", "krystal_web_hub/godot_assets/cc0_kaykit_rogue_hooded.obj"),
        ("CC0_SKELETON_MAGE", "KayKit Skeleton Mage", "krystal_web_hub/godot_assets/cc0_kaykit_skeleton_mage.obj"),
        ("CC0_SKELETON_WARRIOR", "KayKit Skeleton Warrior", "krystal_web_hub/godot_assets/cc0_kaykit_skeleton_warrior.obj"),
    )
    for oid, label, rel_p in cc0_meshes:
        pool.append(
            ShuffleObjectItem(
                object_id=oid,
                object_type="TYPE_CC0_UNIT_MESH",
                domain_group="game",
                label=label,
                shortcut_key="2",
                asset_rel_path=rel_p,
                weight=1.0,
                heavy_unit=True,
            )
        )

    mortar_profiles = (
        ("MORTAR_HIGH_ARC_VOLLEY", "High-Arc Volley >= 45 deg", "P", True),
        ("MORTAR_EMP_CONDUIT", "Ohm Surge EMP Shell", "P", True),
        ("MORTAR_THERMAL_SMOKE", "Arrhenius Thermal Smoke", "H", False),
    )
    for oid, label, hk, is_heavy in mortar_profiles:
        pool.append(
            ShuffleObjectItem(
                object_id=oid,
                object_type="TYPE_MORTAR_ORDNANCE",
                domain_group="game",
                label=label,
                shortcut_key=hk,
                asset_rel_path="monetizacia/krystal_stack_gameplay_showcase.mp4",
                weight=1.0,
                heavy_unit=is_heavy,
            )
        )

    for bp in TELEMETRY_WIDGET_BLUEPRINTS:
        pool.append(
            ShuffleObjectItem(
                object_id=bp["widget_id"],
                object_type="TYPE_TELEMETRY_GUARD",
                domain_group="game",
                label=bp["title"],
                shortcut_key="3",
                asset_rel_path="dist/taxonomy_hybrid_runtime/runtime_manifest.json",
                weight=1.05,
                heavy_unit=False,
            )
        )

    for rob in ROBOTICS_MLOPS_PROFILES:
        pool.append(
            ShuffleObjectItem(
                object_id=rob["node_code"],
                object_type="TYPE_ROBOTICS_MLOPS",
                domain_group="affiliate",
                label=rob["title"],
                shortcut_key="4",
                asset_rel_path="krystal_web_hub/godot_assets/cc0_kaykit_knight.obj",
                weight=1.0,
                heavy_unit=False,
            )
        )

    for ed in KSPP_EDITORIAL_CARDS:
        pool.append(
            ShuffleObjectItem(
                object_id=ed["code"],
                object_type="TYPE_EDITORIAL_KSPP",
                domain_group="affiliate",
                label=f"{ed['code']} · {ed['title']}",
                shortcut_key="5",
                asset_rel_path="monetizacia/krystal_stack_social_battle_card.png",
                weight=1.0,
                heavy_unit=False,
            )
        )

    return pool


SHUFFLE_RULESETS: Dict[str, ShuffleRulesetSpec] = {
    "RULESET_PARITY_ALTERNATE": ShuffleRulesetSpec(
        ruleset_id="RULESET_PARITY_ALTERNATE",
        title_sk="Pravidlo Striedania Typov (Zero Adjacent Repeat)",
        title_en="Strict Alternating Type Parity Ruleset",
        no_consecutive_same_type=True,
        no_consecutive_same_object=True,
        require_guard_after_heavy=False,
        preferred_type_cycle=None,
        max_same_type_per_draw=2,
        description_sk="Zakazuje dva rovnaké typy alebo objekty tesne za sebou a obmedzuje dominanciu typu v okne.",
    ),
    "RULESET_MORTAR_SYNERGY_CAP": ShuffleRulesetSpec(
        ruleset_id="RULESET_MORTAR_SYNERGY_CAP",
        title_sk="Pravidlo Minometnej & Guard Synergie",
        title_en="Mortar & Telemetry Guard Coupling Ruleset",
        no_consecutive_same_type=True,
        no_consecutive_same_object=True,
        require_guard_after_heavy=True,
        preferred_type_cycle=None,
        max_same_type_per_draw=3,
        description_sk="Po každej ťažkej jednotke/bióme musí nasledovať Telemetry Guard, Ordnance alebo Robotics CBF kontrola.",
    ),
    "RULESET_AFFILIATE_FUNNEL_CADENCE": ShuffleRulesetSpec(
        ruleset_id="RULESET_AFFILIATE_FUNNEL_CADENCE",
        title_sk="Pravidlo Affiliate Lievika (Offer -> Proof -> 3D Demo -> Robotics)",
        title_en="Offer -> Proof -> Unit Showcase Funnel Cadence",
        no_consecutive_same_type=True,
        no_consecutive_same_object=True,
        require_guard_after_heavy=False,
        preferred_type_cycle=(
            "TYPE_AFFILIATE_OFFER",
            "TYPE_EDITORIAL_KSPP",
            "TYPE_CC0_UNIT_MESH",
            "TYPE_TELEMETRY_GUARD",
        ),
        max_same_type_per_draw=3,
        description_sk="Mieša objekty v presnom konverznom cykle Ponuka -> Dôkaz -> 3D Hrdina -> Hardvérový Guard.",
    ),
    "RULESET_TYPE_QUOTA_BALANCED": ShuffleRulesetSpec(
        ruleset_id="RULESET_TYPE_QUOTA_BALANCED",
        title_sk="Vyvážená Kvóta Všetkých 7 Typov",
        title_en="Balanced All-Type Quota Shuffle",
        no_consecutive_same_type=True,
        no_consecutive_same_object=True,
        require_guard_after_heavy=False,
        preferred_type_cycle=OBJECT_TYPES,
        max_same_type_per_draw=2,
        description_sk="Rovnomerne prestrieda všetkých 7 typov objektov bez opakovania susedov.",
    ),
    "RULESET_CHAOS_FAIR_GUARDED": ShuffleRulesetSpec(
        ruleset_id="RULESET_CHAOS_FAIR_GUARDED",
        title_sk="Strážený Chaos Shuffle (UMA/Thermal Limiter)",
        title_en="Constitutional Guarded Chaos Shuffle",
        no_consecutive_same_type=True,
        no_consecutive_same_object=True,
        require_guard_after_heavy=True,
        preferred_type_cycle=None,
        max_same_type_per_draw=2,
        description_sk="Náhodne permutuje objekty pod deterministickým seedom pri zachovaní fair-play a guard párovania.",
    ),
}

_SAFE_GUARD_FOLLOWERS: Tuple[str, ...] = (
    "TYPE_TELEMETRY_GUARD",
    "TYPE_MORTAR_ORDNANCE",
    "TYPE_ROBOTICS_MLOPS",
    "TYPE_EDITORIAL_KSPP",
)


def verify_shuffle_ruleset_invariants(
    sequence: Sequence[ShuffleObjectItem],
    ruleset: ShuffleRulesetSpec,
) -> Dict[str, Any]:
    """Formally verify that a shuffled object sequence obeys all ruleset constraints."""
    type_counts: Dict[str, int] = {}
    for idx, item in enumerate(sequence):
        type_counts[item.object_type] = type_counts.get(item.object_type, 0) + 1
        if idx > 0:
            prev = sequence[idx - 1]
            if ruleset.no_consecutive_same_object and prev.object_id == item.object_id:
                raise ContractViolation(
                    f"Ruleset {ruleset.ruleset_id} violated: duplicate object {item.object_id} at idx={idx}",
                    violation_code="ERR_SHUFFLE_DUP_OBJECT",
                )
            if ruleset.no_consecutive_same_type and prev.object_type == item.object_type:
                raise ContractViolation(
                    f"Ruleset {ruleset.ruleset_id} violated: consecutive type {item.object_type} at idx={idx}",
                    violation_code="ERR_SHUFFLE_DUP_TYPE",
                )
            if ruleset.require_guard_after_heavy and prev.heavy_unit and item.object_type not in _SAFE_GUARD_FOLLOWERS:
                raise ContractViolation(
                    f"Ruleset {ruleset.ruleset_id} violated: heavy item {prev.object_id} must be followed by guard/ordnance, got {item.object_type}",
                    violation_code="ERR_SHUFFLE_HEAVY_UNGUARDED",
                )
        if type_counts[item.object_type] > ruleset.max_same_type_per_draw:
            raise ContractViolation(
                f"Ruleset {ruleset.ruleset_id} violated: type {item.object_type} count exceeded cap {ruleset.max_same_type_per_draw}",
                violation_code="ERR_SHUFFLE_TYPE_QUOTA",
            )
    return {
        "rules_verified": True,
        "ruleset_id": ruleset.ruleset_id,
        "item_count": len(sequence),
        "distinct_types_drawn": len(type_counts),
        "type_distribution": type_counts,
    }


def list_shuffle_rulesets() -> Dict[str, Any]:
    """Return all registered Shuffle Mod rulesets and typed object pool counts."""
    pool = build_shuffle_object_pool()
    by_type: Dict[str, int] = {}
    for item in pool:
        by_type[item.object_type] = by_type.get(item.object_type, 0) + 1
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "ruleset_count": len(SHUFFLE_RULESETS),
        "object_pool_count": len(pool),
        "object_type_counts": by_type,
        "rulesets": [
            {
                **asdict(r),
                "preferred_type_cycle": list(r.preferred_type_cycle) if r.preferred_type_cycle else None,
            }
            for r in SHUFFLE_RULESETS.values()
        ],
    }


def run_ruleset_shuffle_mod(
    *,
    ruleset_id: str = "RULESET_PARITY_ALTERNATE",
    seed: str = "krystal-seed-42",
    draw_count: int = 6,
    loop_id: str = "LOOP_GOLDEN_BENTO_GRID",
    canvas_width: float = 960.0,
    uma_utilization: float = 0.44,
    ambient_temp_c: float = 64.0,
    emit_telemetry_log: bool = False,
) -> Dict[str, Any]:
    """
    Deterministically shuffle typed workspace objects under `ruleset_id`, verify
    ruleset invariants, bind exact zero-overlap UI geometry, and export a playable
    Shortcut Timeline sequence (`generated_shortcut_sequence`).
    """
    if ruleset_id not in SHUFFLE_RULESETS:
        raise ContractViolation(f"Unknown ruleset_id='{ruleset_id}'", violation_code="ERR_SHUFFLE_RULESET_UNKNOWN")
    if loop_id not in LAYOUT_LOOP_LIBRARY:
        raise ContractViolation(f"Unknown loop_id='{loop_id}'", violation_code="ERR_LOOP_ID_UNKNOWN")
    if not (2 <= draw_count <= 14):
        raise ContractViolation(
            f"draw_count={draw_count} out of valid range [2, 14]",
            violation_code="ERR_SHUFFLE_COUNT",
        )
    if not seed or not seed.strip():
        raise ContractViolation("seed cannot be empty", violation_code="ERR_SHUFFLE_SEED")

    gate = KrystalConstitutionalZ3Gate()
    gate.check_invariants(
        {
            "vital_max_hp": VITAL_MAX_HP,
            "vital_hp": VITAL_MAX_HP,
            "uma_utilization": uma_utilization,
            "temp_celsius": ambient_temp_c,
        }
    )

    ruleset = SHUFFLE_RULESETS[ruleset_id]
    pool = build_shuffle_object_pool()
    seed_int = int(hashlib.sha256(f"{ruleset_id}|{seed.strip()}".encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed_int)

    # Pre-shuffle deterministic copy
    remaining = list(pool)
    rng.shuffle(remaining)

    chosen: List[ShuffleObjectItem] = []
    type_counts: Dict[str, int] = {}

    for step in range(draw_count):
        prev = chosen[-1] if chosen else None
        desired_type: Optional[str] = None
        if ruleset.preferred_type_cycle:
            desired_type = ruleset.preferred_type_cycle[step % len(ruleset.preferred_type_cycle)]

        # Filter candidates satisfying hard ruleset predicates
        candidates: List[ShuffleObjectItem] = []
        for item in pool:
            if type_counts.get(item.object_type, 0) >= ruleset.max_same_type_per_draw:
                continue
            if prev is not None:
                if ruleset.no_consecutive_same_object and item.object_id == prev.object_id:
                    continue
                if ruleset.no_consecutive_same_type and item.object_type == prev.object_type:
                    continue
                if ruleset.require_guard_after_heavy and prev.heavy_unit and item.object_type not in _SAFE_GUARD_FOLLOWERS:
                    continue
            candidates.append(item)

        if desired_type is not None:
            typed_matches = [c for c in candidates if c.object_type == desired_type]
            if typed_matches:
                candidates = typed_matches

        if not candidates:
            raise ContractViolation(
                f"Shuffle solver exhausted valid candidates at step={step} under {ruleset_id} (Delta S = 0)",
                violation_code="ERR_SHUFFLE_UNSAT",
            )

        # Prefer items drawn cleanly from shuffled order that weren't picked yet
        chosen_ids = {c.object_id for c in chosen}
        fresh = [c for c in remaining if c in candidates and c.object_id not in chosen_ids]
        pick_pool = fresh if fresh else [c for c in remaining if c in candidates]
        picked = pick_pool[0] if pick_pool else rng.choice(candidates)
        chosen.append(picked)
        type_counts[picked.object_type] = type_counts.get(picked.object_type, 0) + 1

    rule_audit = verify_shuffle_ruleset_invariants(chosen, ruleset)

    spec = LAYOUT_LOOP_LIBRARY[loop_id]
    solver = PreciseGeometricLayoutSolver()
    rects = [
        solver.compute_rect(spec, idx, canvas_width=canvas_width, min_gap_px=spec.min_gap_px)
        for idx in range(len(chosen))
    ]
    geometry_audit = verify_layout_non_overlapping(rects, min_gap_px=spec.min_gap_px)

    shuffled_nodes: List[Dict[str, Any]] = []
    shortcut_keys: List[str] = []
    for idx, (item, rect) in enumerate(zip(chosen, rects)):
        shortcut_keys.append(item.shortcut_key)
        asset_exists = (REPO_ROOT / item.asset_rel_path).is_file()
        shuffled_nodes.append(
            {
                "node_id": f"shuf_{idx}_{item.object_id}",
                "index": idx,
                "object_id": item.object_id,
                "object_type": item.object_type,
                "content_kind": item.domain_group,
                "title": item.label,
                "subtitle": f"{item.object_type} · Shortcut [{item.shortcut_key}] · Heavy={item.heavy_unit}",
                "body": f"Asset: {item.asset_rel_path} (OnDisk={asset_exists}). Ruleset {ruleset_id} step {idx + 1}/{draw_count}.",
                "cta_label": f"Trigger [{item.shortcut_key}]",
                "badge": f"{item.object_type.replace('TYPE_', '')} · HP {VITAL_MAX_HP}/{VITAL_MAX_HP}",
                "evidence_status": "SUPPORTED_WITH_SCOPE",
                "shortcut_key": item.shortcut_key,
                "asset_rel_path": item.asset_rel_path,
                "asset_exists_on_disk": asset_exists,
                "heavy_unit": item.heavy_unit,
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

    seq_str = " -> ".join(shortcut_keys)
    if emit_telemetry_log and shuffled_nodes:
        emit_purposeful_taxonomy_log(
            purpose_id="PURPOSE_DISTRIBUTION_GATE",
            taxonomy_kernel="mem_stream",
            source_domain=f"ShuffleMod.{ruleset_id}",
            target_domain=f"Loop.{loop_id}",
            grid_coord=(shuffled_nodes[-1]["geometry"]["hex_q"], shuffled_nodes[-1]["geometry"]["hex_r"]),
            uma_utilization=uma_utilization,
            temp_celsius=ambient_temp_c,
            evidence_class="SUPPORTED_WITH_SCOPE",
            payload_summary={"seed": seed, "draw_count": draw_count, "sequence": seq_str},
        )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "projection_invariant": "Render(S) != S",
        "ruleset": {
            **asdict(ruleset),
            "preferred_type_cycle": list(ruleset.preferred_type_cycle) if ruleset.preferred_type_cycle else None,
        },
        "seed": seed,
        "draw_count": len(shuffled_nodes),
        "generated_shortcut_sequence": seq_str,
        "rule_audit": rule_audit,
        "geometry_audit": geometry_audit,
        "shuffled_nodes": shuffled_nodes,
    }
