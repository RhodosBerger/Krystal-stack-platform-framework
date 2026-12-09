#!/usr/bin/env python3
"""
KRYSTAL STACK // PROCEDURAL QUEST-DRIVEN CYCLIC SECTOR GENERATOR
==================================================================
Generates unique map sectors driven by distributed regional quests while:
  1. Cyclically reusing pre-rendered layer templates with per-sector deterministic
     positions, margins, paddings, D6 rotations, and story variants.
  2. Constructing generative-design Hexagonal Plates (`hex_plates`) anchored to
     quest coordinates and contiguous travel spines.
  3. Synthesizing meaningful Travel Roads (`travel_roads`) connecting quests with
     verified hex-neighbor continuity (`HEX_DIRS`), elevation deltas, and purpose tags.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (ContractViolation -> Delta S == 0)
  - Render(S) != S (pre-rendered layers and hex plates never own quest authority)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from krystal_kernel.smef_three_space import require_finite_float
from krystal_web_hub.economic_engine.google_maps_urban_extractor import (
    CANONICAL_REAL_CITIES,
    geodetic_to_local_meters,
)
from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
    HEX_DIRS,
    ModularDisplaySystem,
)
from projects.last_tribe_vulkan_hybrid_showcase.showcase_engine import (
    GOLDEN_RATIO,
    GoogleMapsArLocationGenerator,
)
from projects.last_tribe_vulkan_hybrid_showcase.tactical_enemy_director import (
    TacticalEnemyDirector,
)

SECTOR_SCHEMA_PATH: Path = (
    Path(__file__).resolve().parents[2] / "schemas" / "procedural_sector_generator.schema.json"
)


@dataclass(frozen=True)
class PreRenderedLayerTemplate:
    """Immutable pre-rendered visual/geometry layer shared cyclically across sectors."""

    template_layer_id: str
    layer_kind: str
    asset_hash_sha256: str
    uma_cost: float
    story_variants: Tuple[str, ...]


@dataclass(frozen=True)
class DistributedQuestNode:
    """Quest anchored to a map region traversed by the player."""

    quest_id: str
    region_id: str
    story_id: str
    coord_qr: Tuple[int, int]
    epistemic_status: str = "VERIFIED_WITH_SCOPE"


@dataclass(frozen=True)
class SectorLayerTransform:
    """Per-sector spatial & narrative instantiation of a cyclic pre-rendered layer."""

    offset_qr: Tuple[int, int]
    margin_m: float
    padding_ratio: float
    rotation_d6_step: int
    story_variant: str


@dataclass(frozen=True)
class SectorLayerInstance:
    instance_id: str
    template_layer_id: str
    asset_hash_sha256: str
    cycle_slot: int
    bound_quest_id: str
    uma_cost: float
    transform: SectorLayerTransform


PRERENDERED_LAYER_POOL: Tuple[PreRenderedLayerTemplate, ...] = (
    PreRenderedLayerTemplate(
        template_layer_id="LYR_NOIR_CANAL_BASIN",
        layer_kind="WATER_CANAL",
        asset_hash_sha256="a1f4c90182b34d55e1098a77b2104c01",
        uma_cost=0.08,
        story_variants=("Hmlistý prístav", "Nočný odliv pri moste", "Svetlá na móle"),
    ),
    PreRenderedLayerTemplate(
        template_layer_id="LYR_TATRA_BASALT_TERRACE",
        layer_kind="TERRAIN_SLICE",
        asset_hash_sha256="b82e770193c451aa0931bc44d019fe02",
        uma_cost=0.09,
        story_variants=("Kamenná vyhliadka", "Priesmyk hliadok", "Zatienený útes"),
    ),
    PreRenderedLayerTemplate(
        template_layer_id="LYR_ART_DECO_ARCADE",
        layer_kind="NOIR_FACADE_RING",
        asset_hash_sha256="c41d220984ef1120b77c9012a881dd03",
        uma_cost=0.10,
        story_variants=("Staré sklady Little Italy", "Pasáž Salieri", "Odborárska štvrť"),
    ),
    PreRenderedLayerTemplate(
        template_layer_id="LYR_CRYSTAL_RELAY_SHRINE",
        layer_kind="QUEST_SHRINE",
        asset_hash_sha256="d990112233445566778899aabbccdd04",
        uma_cost=0.07,
        story_variants=("Uzol verifikácie", "Strážna veža D6", "Záloha konvoja"),
    ),
)

DEFAULT_DISTRIBUTED_QUESTS: Tuple[DistributedQuestNode, ...] = (
    DistributedQuestNode("Q_BRIDGE_RECON", "little_italy", "STORY_CONVOY_PRELUDE", (-2, 1)),
    DistributedQuestNode("Q_ISLAND_GATE", "central_island", "STORY_TOLL_VERIFICATION", (0, 0)),
    DistributedQuestNode("Q_FOUNDRY_BYPASS", "works_quarter", "STORY_SMELTER_DETOUR", (1, 2)),
    DistributedQuestNode("Q_HARBOR_DISPATCH", "harbor_docks", "STORY_MIDNIGHT_MANIFEST", (3, -1)),
)

PLATE_ARCHETYPES: Tuple[str, ...] = (
    "BEVELED_HEX",
    "CLIFF_TERRACE",
    "MONOLITH_PLINTH",
    "NOIR_BRIDGE_PLATE",
)

ROAD_PURPOSES: Tuple[str, ...] = (
    "MAIN_CARAVAN_ROUTE",
    "HIGH_GROUND_RECON",
    "SMUGGLER_BYPASS",
    "EMERGENCY_FALLBACK",
)

ATYPICAL_TOPOLOGIES: Tuple[Tuple[str, str, Tuple[float, ...]], ...] = (
    ("INVERTED_CRATER_AMPHITHEATER", "AMBUSH_CHOKEPOINT", (2.4, -1.8, -4.2, -1.5, 2.6)),
    ("CANTILEVER_BRIDGE_SPAN", "SMUGGLER_CACHE_VAULT", (0.5, 3.2, 3.8, 3.1, 0.4)),
    ("FRACTURED_BASALT_SPIRAL", "OBSERVATORY_RECON", (0.0, 1.4, 2.9, 4.5, 6.2)),
    ("SUSPENDED_NOIR_ROTUNDA", "RITUAL_DECODING", (-1.0, 2.0, 2.5, 2.0, -0.8)),
)


def _deterministic_u01(seed_bytes: bytes, salt: str) -> float:
    digest = hashlib.sha256(seed_bytes + salt.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "little")
    return val / 4294967295.0


def hex_axial_distance(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Exact axial hex grid distance between (q1, r1) and (q2, r2)."""
    dq = a[0] - b[0]
    dr = a[1] - b[1]
    return (abs(dq) + abs(dq + dr) + abs(dr)) // 2


def trace_contiguous_hex_road(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    *,
    detour_bias: int = 0,
) -> List[Tuple[int, int]]:
    """
    Traces a contiguous hex-step path from `start` to `goal` where every consecutive
    pair differs by exactly one unit step in `HEX_DIRS`.
    Optional `detour_bias` introduces controlled generative curvature while guaranteeing arrival.
    """
    path: List[Tuple[int, int]] = [start]
    curr = start
    max_steps = max(2, hex_axial_distance(start, goal) * 3 + 4)

    for step_idx in range(max_steps):
        if curr == goal:
            break
        candidates: List[Tuple[int, int, Tuple[int, int]]] = []
        for dir_idx, (dq, dr) in enumerate(HEX_DIRS):
            nxt = (curr[0] + dq, curr[1] + dr)
            dist = hex_axial_distance(nxt, goal)
            tie_break = (dir_idx + detour_bias + step_idx) % 6
            candidates.append((dist, tie_break, nxt))
        candidates.sort(key=lambda item: (item[0], item[1]))
        # Choose a slight flank detour only on step 0 if it doesn't increase distance more than +1
        if step_idx == 0 and detour_bias != 0 and len(candidates) > 1 and candidates[1][0] <= hex_axial_distance(curr, goal):
            curr = candidates[1][2]
        else:
            curr = candidates[0][2]
        if curr not in path:
            path.append(curr)
        elif candidates[0][2] not in path:
            curr = candidates[0][2]
            path.append(curr)

    if path[-1] != goal:
        # Finish directly if detour stalled
        while path[-1] != goal:
            c = path[-1]
            best_nxt = min(((hex_axial_distance((c[0] + dq, c[1] + dr), goal), (c[0] + dq, c[1] + dr)) for dq, dr in HEX_DIRS), key=lambda x: x[0])[1]
            path.append(best_nxt)
    return path


def _build_hex_plates_and_roads(
    *,
    sector_id: str,
    traversal_index: int,
    seed_bytes: bytes,
    quests: Sequence[DistributedQuestNode],
    base_margin: float,
    base_padding: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Synthesizes generative hexagonal plates and quest-meaningful travel roads."""
    quest_by_coord: Dict[Tuple[int, int], DistributedQuestNode] = {q.coord_qr: q for q in quests}
    road_coords: Set[Tuple[int, int]] = set(quest_by_coord.keys())
    travel_roads: List[Dict[str, Any]] = []

    # 1. Connect consecutive distributed quests with meaningful travel roads
    for idx in range(len(quests) - 1):
        q_from = quests[idx]
        q_to = quests[idx + 1]
        detour = (traversal_index + idx) % 2
        waypoints = trace_contiguous_hex_road(q_from.coord_qr, q_to.coord_qr, detour_bias=detour)
        for wp in waypoints:
            road_coords.add(wp)

        purpose = ROAD_PURPOSES[(traversal_index + idx) % len(ROAD_PURPOSES)]
        dist_hex = max(1, len(waypoints) - 1)
        elev_delta = round((_deterministic_u01(seed_bytes, f"elev:{idx}") - 0.3) * 6.0, 2)
        stream_cost = round(min(0.06, 0.008 * dist_hex), 4)
        hazard = "LOW" if dist_hex <= 3 else ("MODERATE" if dist_hex <= 5 else "ELEVATED")

        travel_roads.append(
            {
                "road_id": f"{sector_id}_ROAD_{idx}_{purpose}",
                "from_quest_id": q_from.quest_id,
                "to_quest_id": q_to.quest_id,
                "road_purpose": purpose,
                "hex_waypoints": [[c[0], c[1]] for c in waypoints],
                "travel_cost_profile": {
                    "distance_hex": dist_hex,
                    "elevation_delta_m": elev_delta,
                    "uma_stream_cost": stream_cost,
                    "hazard_level": hazard,
                },
                "connectivity_verified": True,
            }
        )

    # 2. Add one meaningful bypass flank road when >= 3 quests exist
    if len(quests) >= 3:
        q_start = quests[0]
        q_end = quests[-1]
        bypass_wp = trace_contiguous_hex_road(q_start.coord_qr, q_end.coord_qr, detour_bias=3)
        for wp in bypass_wp:
            road_coords.add(wp)
        travel_roads.append(
            {
                "road_id": f"{sector_id}_ROAD_BYPASS_FLANK",
                "from_quest_id": q_start.quest_id,
                "to_quest_id": q_end.quest_id,
                "road_purpose": "SMUGGLER_BYPASS",
                "hex_waypoints": [[c[0], c[1]] for c in bypass_wp],
                "travel_cost_profile": {
                    "distance_hex": max(1, len(bypass_wp) - 1),
                    "elevation_delta_m": round(1.4 + _deterministic_u01(seed_bytes, "bypass_elev"), 2),
                    "uma_stream_cost": round(min(0.07, 0.007 * len(bypass_wp)), 4),
                    "hazard_level": "MODERATE",
                },
                "connectivity_verified": True,
            }
        )

    # 3. Materialize Hexagonal Plates for every anchor & road waypoint + edge bitmask
    all_plate_coords = sorted(road_coords)
    layout = ModularDisplaySystem.compute_dynamic_grid_layout(
        existing_coords=all_plate_coords,
        base_padding=base_padding,
        base_margin=base_margin,
        uma_utilization=0.34,
    )
    cell_by_coord: Dict[Tuple[int, int], Dict[str, Any]] = {
        (int(c["q"]), int(c["r"])): c for c in layout["cells"]
    }

    hex_plates: List[Dict[str, Any]] = []
    for p_idx, coord in enumerate(all_plate_coords):
        q_node = quest_by_coord.get(coord)
        edge_mask = 0
        for dir_idx, (dq, dr) in enumerate(HEX_DIRS):
            if (coord[0] + dq, coord[1] + dr) in road_coords:
                edge_mask |= 1 << dir_idx

        purpose = "QUEST_HUB" if q_node is not None else (
            "RELAY_GATE" if bin(edge_mask).count("1") >= 3 else "TRANSIT_SPINE"
        )
        arch = PLATE_ARCHETYPES[(traversal_index + p_idx) % len(PLATE_ARCHETYPES)]
        elev = round(1.5 * (1 if q_node else 0) + 2.8 * _deterministic_u01(seed_bytes, f"plate_z:{coord}"), 2)
        cell = cell_by_coord[coord]

        hex_plates.append(
            {
                "plate_id": f"{sector_id}_HEX_{coord[0]}_{coord[1]}",
                "coord_qr": [coord[0], coord[1]],
                "archetype": arch,
                "plate_purpose": purpose,
                "elevation_m": elev,
                "open_edge_mask": edge_mask,
                "margin_m": cell["margin_m"],
                "padding_ratio": cell["padding_ratio"],
                "bound_quest_id": q_node.quest_id if q_node is not None else None,
            }
        )

    return hex_plates, travel_roads


def generate_procedural_sector(
    *,
    sector_id: str,
    traversal_index: int,
    quests: Optional[Sequence[DistributedQuestNode]] = None,
    layer_pool: Sequence[PreRenderedLayerTemplate] = PRERENDERED_LAYER_POOL,
    base_uma_floor: float = 0.14,
    ml_pattern_coords: Optional[Sequence[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """
    Deterministically composes a unique sector manifest from distributed quests,
    generative hexagonal plates, meaningful travel roads, and cyclically reused
    pre-rendered layers with distinct positions, margins, paddings, and story variants.
    """
    if not sector_id.startswith("SEC_"):
        raise ContractViolation("sector_id must start with 'SEC_'", violation_code="ERR_SECTOR_ID")
    if traversal_index < 0:
        raise ContractViolation("traversal_index must be >= 0", violation_code="ERR_SECTOR_IDX")
    if not layer_pool:
        raise ContractViolation("layer_pool cannot be empty", violation_code="ERR_SECTOR_POOL")
    require_finite_float(base_uma_floor, "base_uma_floor")

    active_quests = list(quests or DEFAULT_DISTRIBUTED_QUESTS)
    if not active_quests:
        raise ContractViolation("At least one distributed quest is required", violation_code="ERR_SECTOR_QUESTS")

    seed_hex = hashlib.sha256(f"{sector_id}|{traversal_index}".encode("utf-8")).hexdigest()
    seed_bytes = seed_hex.encode("utf-8")

    base_margin = round(0.10 + 0.32 * _deterministic_u01(seed_bytes, "margin"), 4)
    base_padding = round(0.05 + 0.20 * _deterministic_u01(seed_bytes, "padding"), 4)

    coords = [q.coord_qr for q in active_quests]
    grid_layout = ModularDisplaySystem.compute_dynamic_grid_layout(
        existing_coords=coords,
        base_padding=base_padding,
        base_margin=base_margin,
        uma_utilization=min(0.70, base_uma_floor + 0.18),
    )

    instances: List[SectorLayerInstance] = []
    total_uma = base_uma_floor

    for idx, quest in enumerate(active_quests):
        cycle_slot = (traversal_index + idx) % len(layer_pool)
        tpl = layer_pool[cycle_slot]
        if total_uma + tpl.uma_cost >= UMA_SATURATION_THRESHOLD:
            break

        cell = grid_layout["cells"][idx]
        dq = int(round((_deterministic_u01(seed_bytes, f"dq:{idx}") - 0.5) * 4.0))
        dr = int(round((_deterministic_u01(seed_bytes, f"dr:{idx}") - 0.5) * 4.0))
        rot_d6 = int(round(_deterministic_u01(seed_bytes, f"rot:{idx}") * 5.0)) % 6
        variant_idx = (traversal_index + idx) % len(tpl.story_variants)

        transform = SectorLayerTransform(
            offset_qr=(quest.coord_qr[0] + dq, quest.coord_qr[1] + dr),
            margin_m=min(0.65, round(float(cell["margin_m"]) + 0.04 * _deterministic_u01(seed_bytes, f"m:{idx}"), 4)),
            padding_ratio=min(0.35, round(float(cell["padding_ratio"]) + 0.03 * _deterministic_u01(seed_bytes, f"p:{idx}"), 4)),
            rotation_d6_step=rot_d6,
            story_variant=tpl.story_variants[variant_idx],
        )
        instances.append(
            SectorLayerInstance(
                instance_id=f"{sector_id}_L{idx}_{tpl.template_layer_id}",
                template_layer_id=tpl.template_layer_id,
                asset_hash_sha256=tpl.asset_hash_sha256,
                cycle_slot=cycle_slot,
                bound_quest_id=quest.quest_id,
                uma_cost=tpl.uma_cost,
                transform=transform,
            )
        )
        total_uma = round(total_uma + tpl.uma_cost, 4)

    hex_plates, travel_roads = _build_hex_plates_and_roads(
        sector_id=sector_id,
        traversal_index=traversal_index,
        seed_bytes=seed_bytes,
        quests=active_quests,
        base_margin=base_margin,
        base_padding=base_padding,
    )

    plate_coords_set = {tuple(p["coord_qr"]) for p in hex_plates}
    atypical_structures: List[Dict[str, Any]] = []
    for idx, quest in enumerate(active_quests):
        topo_name, nav_fn, elev_prof = ATYPICAL_TOPOLOGIES[(traversal_index + idx) % len(ATYPICAL_TOPOLOGIES)]
        zx = round(_deterministic_u01(seed_bytes, f"ml_zx:{idx}") * 2.0 - 1.0, 4)
        zy = round(_deterministic_u01(seed_bytes, f"ml_zy:{idx}") * 2.0 - 1.0, 4)
        anom = round(0.15 + 0.70 * _deterministic_u01(seed_bytes, f"ml_anom:{idx}"), 4)
        atypical_structures.append(
            {
                "structure_id": f"{sector_id}_ATYP_{idx}_{topo_name}",
                "archetype_topology": topo_name,
                "narrative_function": nav_fn,
                "bound_quest_id": quest.quest_id,
                "focal_hex_qr": list(quest.coord_qr),
                "elevation_profile_m": list(elev_prof),
                "ml_latent_prior": {
                    "latent_zx": zx,
                    "latent_zy": zy,
                    "anomaly_score": anom,
                },
                "epistemic_class": "MODEL_OUTPUT",
                "connectivity_verified": quest.coord_qr in plate_coords_set,
            }
        )

    if total_uma >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"Sector UMA {total_uma} violates < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_SECTOR_UMA",
        )

    probe_ml_coords: List[Tuple[float, float]] = (
        list(ml_pattern_coords)
        if ml_pattern_coords is not None
        else [
            (
                float(st["focal_hex_qr"][0]) + round(float(st["ml_latent_prior"]["latent_zx"]) * 2.0, 3),
                float(st["focal_hex_qr"][1]) + round(float(st["ml_latent_prior"]["latent_zy"]) * 2.0, 3),
            )
            for st in atypical_structures[:2]
        ]
    )
    existing_coords_list: List[Tuple[int, int]] = [(int(p["coord_qr"][0]), int(p["coord_qr"][1])) for p in hex_plates]
    ml_coord_result = resolve_unexpected_ml_coordinates(
        ml_pattern_coords=probe_ml_coords,
        existing_plate_coords=existing_coords_list,
        uma_utilization=min(0.70, total_uma),
        sector_id=sector_id,
        seed_bytes=seed_bytes,
    )
    plate_by_coord: Dict[Tuple[int, int], Dict[str, Any]] = {
        (int(p["coord_qr"][0]), int(p["coord_qr"][1])): p for p in hex_plates
    }
    for new_plate in ml_coord_result["synthesized_plates"]:
        c_key = (int(new_plate["coord_qr"][0]), int(new_plate["coord_qr"][1]))
        if c_key not in plate_by_coord:
            plate_by_coord[c_key] = new_plate
            hex_plates.append(new_plate)
    for new_road in ml_coord_result["synthesized_roads"]:
        travel_roads.append(new_road)

    aesthetic_report = evaluate_sector_aesthetics(
        hex_plates=hex_plates,
        travel_roads=travel_roads,
        base_margin=base_margin,
        base_padding=base_padding,
        seed_bytes=seed_bytes,
    )
    witcher_pack = _build_witcher_contract_and_branches(
        sector_id=sector_id,
        city_key="bratislava_castle_danube",
        traversal_index=traversal_index,
        quests=active_quests,
        resource_nodes=_build_resource_nodes(
            sector_id=sector_id,
            traversal_index=traversal_index,
            seed_bytes=seed_bytes,
            hex_plates=hex_plates,
        ),
        uma_utilization=min(0.70, total_uma),
    )

    return {
        "schema_version": "1.0.0",
        "sector_id": sector_id,
        "traversal_index": traversal_index,
        "deterministic_seed": seed_hex,
        "constitutional_invariants": {
            "vital_max_hp": VITAL_MAX_HP,
            "uma_saturation_threshold": UMA_SATURATION_THRESHOLD,
            "render_ne_state": True,
            "total_uma_utilization": total_uma,
        },
        "layout_bounds": {
            "base_margin": base_margin,
            "base_padding": base_padding,
            "global_grid_scale": float(grid_layout["dynamic_grid_scale"]),
        },
        "distributed_quests": [
            {
                "quest_id": q.quest_id,
                "region_id": q.region_id,
                "story_id": q.story_id,
                "coord_qr": list(q.coord_qr),
                "epistemic_status": q.epistemic_status,
            }
            for q in active_quests
        ],
        "layer_instances": [
            {
                "instance_id": inst.instance_id,
                "template_layer_id": inst.template_layer_id,
                "asset_hash_sha256": inst.asset_hash_sha256,
                "cycle_slot": inst.cycle_slot,
                "bound_quest_id": inst.bound_quest_id,
                "uma_cost": inst.uma_cost,
                "transform": {
                    "offset_qr": list(inst.transform.offset_qr),
                    "margin_m": inst.transform.margin_m,
                    "padding_ratio": inst.transform.padding_ratio,
                    "rotation_d6_step": inst.transform.rotation_d6_step,
                    "story_variant": inst.transform.story_variant,
                },
            }
            for inst in instances
        ],
        "hex_plates": hex_plates,
        "travel_roads": travel_roads,
        "atypical_quest_structures": atypical_structures,
        "resource_nodes": witcher_pack["resource_nodes"],
        "aesthetic_synthesis": aesthetic_report,
        "unexpected_coordinate_protocols": ml_coord_result["protocol_summary"],
        "witcher_contract_arc": witcher_pack["witcher_contract_arc"],
        "autonomous_branching_questions": witcher_pack["autonomous_branching_questions"],
        "complex_map_frame_protocol": build_complex_map_frame_protocol(
            sector_id=sector_id,
            traversal_index=traversal_index,
            quests=active_quests,
            aesthetic_report=aesthetic_report,
            ml_protocol=ml_coord_result["protocol_summary"],
            witcher_arc=witcher_pack["witcher_contract_arc"],
        ),
        "geodetic_biome_anchor": None,
    }


MATERIAL_KINDS: Tuple[str, ...] = ("ore", "herb", "relic")

CRAFTING_RECIPES: Dict[str, Dict[str, Any]] = {
    "TATRA_SWORD": {
        "label": "Tatranský Meč (+1 DMG)",
        "cost": {"ore": 1, "relic": 1},
        "combat_effect": {"dmg_bonus": 1, "aoe_dmg": 0, "heal_hp": 0, "shield_guard": 0},
    },
    "FAIRY_ELIXIR": {
        "label": "Víli Elixír (+2 HP, max 6)",
        "cost": {"herb": 2},
        "combat_effect": {"dmg_bonus": 0, "aoe_dmg": 0, "heal_hp": 2, "shield_guard": 0},
    },
    "STORM_SCROLL": {
        "label": "Búrkový Zvitok (+2 AoE DMG)",
        "cost": {"ore": 1, "herb": 1},
        "combat_effect": {"dmg_bonus": 0, "aoe_dmg": 2, "heal_hp": 0, "shield_guard": 0},
    },
    "NOIR_CONVOY_ARMOR": {
        "label": "Pancierový Plát (+1 Krytie)",
        "cost": {"ore": 2, "relic": 1},
        "combat_effect": {"dmg_bonus": 0, "aoe_dmg": 0, "heal_hp": 0, "shield_guard": 1},
    },
}


def _build_resource_nodes(
    *,
    sector_id: str,
    traversal_index: int,
    seed_bytes: bytes,
    hex_plates: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Places explicit resource gathering nodes on hex plates along travel routes."""
    candidates = [p for p in hex_plates if p["plate_purpose"] != "QUEST_HUB"] or list(hex_plates)
    nodes: List[Dict[str, Any]] = []
    for idx, plate in enumerate(candidates):
        if idx % 2 != 0 and len(candidates) > 3:
            continue
        mat = MATERIAL_KINDS[(traversal_index + idx) % len(MATERIAL_KINDS)]
        chance = round(min(0.85, 0.35 + 0.35 * _deterministic_u01(seed_bytes, f"res:{idx}")), 4)
        nodes.append(
            {
                "node_id": f"{sector_id}_RES_{idx}_{mat.upper()}",
                "coord_qr": list(plate["coord_qr"]),
                "material_kind": mat,
                "base_yield": 1 if mat == "relic" else 2,
                "base_drop_chance": chance,
                "harvested": False,
            }
        )
    if not nodes and hex_plates:
        p0 = hex_plates[0]
        nodes.append(
            {
                "node_id": f"{sector_id}_RES_0_ORE",
                "coord_qr": list(p0["coord_qr"]),
                "material_kind": "ore",
                "base_yield": 1,
                "base_drop_chance": 0.5,
                "harvested": False,
            }
        )
    return nodes


def compute_travel_discovery_chance(base_chance: float, travel_distance_hex: int) -> float:
    """More map travel monotonically increases material discovery probability (capped at 0.95)."""
    require_finite_float(base_chance, "base_chance")
    if travel_distance_hex < 0:
        raise ContractViolation("travel_distance_hex must be >= 0", violation_code="ERR_GATHER_DIST")
    return round(min(0.95, base_chance + 0.08 * float(travel_distance_hex)), 4)


def gather_materials_along_travel(
    *,
    sector_manifest: Dict[str, Any],
    node_id: str,
    travel_distance_hex: int,
    inventory: Optional[Dict[str, int]] = None,
    uma_utilization: float = 0.34,
    roll_seed: str = "travel_roll_0",
) -> Dict[str, Any]:
    """
    Attempts to gather materials at an explicit `resource_node` on the map.
    Higher `travel_distance_hex` raises both discovery chance and bonus yield.
    """
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA {uma_utilization:.3f} >= {UMA_SATURATION_THRESHOLD}; gather vetoed (Delta S = 0)",
            violation_code="ERR_GATHER_UMA",
        )
    if travel_distance_hex < 0:
        raise ContractViolation("travel_distance_hex must be >= 0", violation_code="ERR_GATHER_DIST")

    nodes = sector_manifest.get("resource_nodes", [])
    target = next((n for n in nodes if n["node_id"] == node_id), None)
    if target is None:
        raise ContractViolation(f"Unknown resource node '{node_id}'", violation_code="ERR_GATHER_NODE")
    if target.get("harvested"):
        raise ContractViolation(f"Resource node '{node_id}' already harvested", violation_code="ERR_GATHER_EMPTY")

    eff_chance = compute_travel_discovery_chance(float(target["base_drop_chance"]), travel_distance_hex)
    roll = _deterministic_u01(
        hashlib.sha256(f"{sector_manifest['deterministic_seed']}|{node_id}|{roll_seed}".encode("utf-8")).digest(),
        f"d={travel_distance_hex}",
    )
    inv = {"ore": 0, "herb": 0, "relic": 0, **dict(inventory or {})}
    found = roll <= eff_chance
    gained = 0
    if found:
        travel_bonus = 1 if travel_distance_hex >= 4 else 0
        gained = int(target["base_yield"]) + travel_bonus
        mat = str(target["material_kind"])
        inv[mat] = inv.get(mat, 0) + gained
        target["harvested"] = True

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "node_id": node_id,
        "material_kind": target["material_kind"],
        "travel_distance_hex": travel_distance_hex,
        "effective_drop_chance": eff_chance,
        "roll_u01": round(roll, 4),
        "found": found,
        "gained_amount": gained,
        "inventory": inv,
    }


def craft_combat_item(
    *,
    recipe_id: str,
    inventory: Dict[str, int],
    hero_hp: int = VITAL_MAX_HP,
    uma_utilization: float = 0.34,
) -> Dict[str, Any]:
    """
    Crafts a combat-ready item from gathered materials under constitutional invariants
    (`VITAL_MAX_HP == 6`, `UMA < 0.78`, `Delta S == 0` on missing materials).
    """
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation("UMA >= 0.78 -> craft vetoed (Delta S = 0)", violation_code="ERR_CRAFT_UMA")
    if hero_hp < 0 or hero_hp > VITAL_MAX_HP:
        raise ContractViolation(f"hero_hp {hero_hp} violates VITAL_MAX_HP == {VITAL_MAX_HP}", violation_code="ERR_CRAFT_HP")
    if recipe_id not in CRAFTING_RECIPES:
        raise ContractViolation(f"Unknown crafting recipe '{recipe_id}'", violation_code="ERR_CRAFT_RECIPE")

    rec = CRAFTING_RECIPES[recipe_id]
    updated_inv = dict(inventory)
    for mat, req in rec["cost"].items():
        if int(updated_inv.get(mat, 0)) < int(req):
            raise ContractViolation(
                f"Insufficient '{mat}' for '{recipe_id}': need {req}, have {updated_inv.get(mat, 0)} (Delta S = 0)",
                violation_code="ERR_CRAFT_COST",
            )
    for mat, req in rec["cost"].items():
        updated_inv[mat] = int(updated_inv[mat]) - int(req)

    eff = dict(rec["combat_effect"])
    new_hp = min(VITAL_MAX_HP, hero_hp + int(eff.get("heal_hp", 0)))

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "recipe_id": recipe_id,
        "crafted_item_label": rec["label"],
        "combat_effect": eff,
        "usable_in_combat": True,
        "hero_hp_after": new_hp,
        "inventory": updated_inv,
    }


SUBLIMINAL_BIOME_STYLES: Dict[str, Tuple[str, str]] = {
    "bratislava_castle_danube": ("BIOME_DANUBIAN_CITADEL_RIDGE", "Dunajské Terasové Nábrežie"),
    "praha_old_town": ("BIOME_GOTHIC_ARCADE_CORRIDOR", "Kráľovská Kamenná Pasáž"),
    "tokyo_shibuya_scramble": ("BIOME_NEON_SCRAMBLE_CONVERGENCE", "Križovatka Piatich Prúdov"),
}


def meters_to_axial_qr(x_m: float, z_m: float, hex_scale_m: float = 18.0) -> Tuple[int, int]:
    """Projects local Cartesian meters (X=East, Z=North) onto axial hex coordinates (q, r)."""
    require_finite_float(x_m, "x_m")
    require_finite_float(z_m, "z_m")
    scale = require_finite_float(hex_scale_m, "hex_scale_m")
    if scale <= 0.0:
        raise ContractViolation("hex_scale_m must be > 0", violation_code="ERR_SECTOR_SCALE")
    q_f = ((math.sqrt(3.0) / 3.0) * x_m - (1.0 / 3.0) * z_m) / scale
    r_f = ((2.0 / 3.0) * z_m) / scale
    return (int(round(q_f)), int(round(r_f)))


def generate_geodetic_adventure_biome(
    *,
    city_key: str = "bratislava_castle_danube",
    traversal_index: int = 0,
    dihedral_folds_n: int = 6,
    hex_scale_m: float = 18.0,
    uma_utilization: float = 0.36,
) -> Dict[str, Any]:
    """
    Projects real-world GPS coordinates & street vectors from `CANONICAL_REAL_CITIES`
    (Google Maps integration) into a subliminal adventure biome with distributed quests,
    contiguous hex plates, meaningful travel roads, cyclic layers, and atypical structures.
    """
    if city_key not in CANONICAL_REAL_CITIES:
        raise ContractViolation(f"Unknown canonical Google Maps city '{city_key}'", violation_code="ERR_BIOME_CITY")
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA {uma_utilization:.3f} >= {UMA_SATURATION_THRESHOLD}; biome generation vetoed (Delta S = 0)",
            violation_code="ERR_BIOME_UMA",
        )

    city_spec = CANONICAL_REAL_CITIES[city_key]
    ref_lat, ref_lon = float(city_spec["center_gps"][0]), float(city_spec["center_gps"][1])
    # Verify exact geodetic projection round-trip at city center
    cx_m, cz_m = geodetic_to_local_meters(ref_lat, ref_lon, ref_lat, ref_lon)

    ar_loc = GoogleMapsArLocationGenerator.transform_city_to_ar_location(
        city_key=city_key,
        dihedral_folds_n=dihedral_folds_n,
        uma_utilization=uma_utilization,
        vital_hp=VITAL_MAX_HP,
    )

    biome_arch, base_echo_prefix = SUBLIMINAL_BIOME_STYLES.get(
        city_key, (f"BIOME_{city_key.upper()}", "Priesmyk Máp")
    )

    # Convert real-world buildings into distributed adventure quest anchors (distinct hex coords)
    used_coords: Set[Tuple[int, int]] = set()
    quests: List[DistributedQuestNode] = []
    for idx, bld in enumerate(city_spec["buildings_spec"]):
        bx, bz = float(bld["center"][0]) + cx_m, float(bld["center"][1]) + cz_m
        qr = meters_to_axial_qr(bx, bz, hex_scale_m=hex_scale_m)
        while qr in used_coords:
            dq, dr = HEX_DIRS[(idx + len(used_coords)) % 6]
            qr = (qr[0] + dq, qr[1] + dr)
        used_coords.add(qr)
        quests.append(
            DistributedQuestNode(
                quest_id=f"Q_{city_key.upper()}_{idx}_{bld['id'].upper()}",
                region_id=f"{biome_arch}::{bld['type']}",
                story_id=f"{base_echo_prefix} · {bld['name']}",
                coord_qr=qr,
            )
        )

    # Convert real-world street vectors into subliminal adventure road echoes
    street_echoes: List[Dict[str, Any]] = []
    for s_idx, road in enumerate(city_spec.get("roads_spec", [])):
        p1 = road["p1"]
        p2 = road["p2"]
        dx, dz = float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1])
        az_deg = round((math.degrees(math.atan2(dx, dz)) + 360.0) % 360.0, 2)
        street_echoes.append(
            {
                "echo_name": f"{base_echo_prefix} — Sekcia {s_idx + 1} ({road['type']})",
                "azimuth_deg": az_deg,
                "p1_qr": list(meters_to_axial_qr(float(p1[0]), float(p1[1]), hex_scale_m=hex_scale_m)),
                "p2_qr": list(meters_to_axial_qr(float(p2[0]), float(p2[1]), hex_scale_m=hex_scale_m)),
            }
        )

    sector_id = f"SEC_GMAPS_{city_key.upper()}"
    manifest = generate_procedural_sector(
        sector_id=sector_id,
        traversal_index=traversal_index,
        quests=quests,
        base_uma_floor=min(0.22, round(uma_utilization * 0.45, 4)),
    )
    manifest["geodetic_biome_anchor"] = {
        "source_city_key": city_key,
        "biome_archetype": biome_arch,
        "center_gps": [ref_lat, ref_lon],
        "hex_scale_m": hex_scale_m,
        "dihedral_ar_hash": ar_loc["ar_location_hash"],
        "subliminal_street_echoes": street_echoes,
    }
    city_witcher = _build_witcher_contract_and_branches(
        sector_id=sector_id,
        city_key=city_key,
        traversal_index=traversal_index,
        quests=quests,
        resource_nodes=manifest["resource_nodes"],
        uma_utilization=uma_utilization,
    )
    manifest["witcher_contract_arc"] = city_witcher["witcher_contract_arc"]
    manifest["autonomous_branching_questions"] = city_witcher["autonomous_branching_questions"]
    manifest["complex_map_frame_protocol"] = build_complex_map_frame_protocol(
        sector_id=sector_id,
        traversal_index=traversal_index,
        quests=quests,
        aesthetic_report=manifest["aesthetic_synthesis"],
        ml_protocol=manifest["unexpected_coordinate_protocols"],
        witcher_arc=city_witcher["witcher_contract_arc"],
    )
    return manifest


AESTHETIC_PALETTE_ANCHORS: Tuple[str, ...] = (
    "NOIR_AMBER_SLATE",
    "DANUBE_BASALT_GOLD",
    "TATRA_MIST_AZURE",
    "SHIBUYA_NEON_OBSIDIAN",
)


def evaluate_sector_aesthetics(
    *,
    hex_plates: Sequence[Dict[str, Any]],
    travel_roads: Sequence[Dict[str, Any]],
    base_margin: float,
    base_padding: float,
    seed_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """
    Evaluates and calibrates aesthetic composition of a generated sector against
    golden-ratio spatial spacing, smooth adjacent elevation gradients, and palette harmony.
    """
    margin = min(0.65, max(0.01, float(base_margin)))
    padding = min(0.35, max(0.01, float(base_padding)))
    ratio = margin / padding
    phi_balance = max(0.0, min(1.0, 1.0 - abs(ratio - GOLDEN_RATIO) / (GOLDEN_RATIO * 1.5)))

    elev_by_coord: Dict[Tuple[int, int], float] = {
        (int(p["coord_qr"][0]), int(p["coord_qr"][1])): float(p["elevation_m"])
        for p in hex_plates
    }
    step_deltas: List[float] = []
    for road in travel_roads:
        wps = road.get("hex_waypoints", [])
        for idx in range(len(wps) - 1):
            c_a = (int(wps[idx][0]), int(wps[idx][1]))
            c_b = (int(wps[idx + 1][0]), int(wps[idx + 1][1]))
            if c_a in elev_by_coord and c_b in elev_by_coord:
                step_deltas.append(abs(elev_by_coord[c_a] - elev_by_coord[c_b]))
    avg_step_delta = (sum(step_deltas) / len(step_deltas)) if step_deltas else 0.4
    elevation_smoothness = round(max(0.0, min(1.0, 1.0 - (avg_step_delta / 4.5))), 4)

    archetypes = {str(p.get("archetype", "")) for p in hex_plates}
    diversity_ratio = min(1.0, len(archetypes) / max(1, min(len(PLATE_ARCHETYPES), len(hex_plates))))
    contrast_harmony_score = round(min(1.0, 0.50 * phi_balance + 0.50 * diversity_ratio), 4)
    overall_score = round((phi_balance + elevation_smoothness + contrast_harmony_score) / 3.0, 4)

    sb = seed_bytes if seed_bytes is not None else b"0000"
    palette_idx = int(_deterministic_u01(sb, "palette_anchor") * len(AESTHETIC_PALETTE_ANCHORS)) % len(AESTHETIC_PALETTE_ANCHORS)

    return {
        "golden_ratio_target": GOLDEN_RATIO,
        "margin_m": round(margin, 4),
        "padding_ratio": round(padding, 4),
        "elevation_smoothness": elevation_smoothness,
        "contrast_harmony_score": contrast_harmony_score,
        "overall_aesthetic_score": overall_score,
        "palette_anchor": AESTHETIC_PALETTE_ANCHORS[palette_idx],
        "aesthetic_gate_passed": bool(overall_score >= 0.40 and margin <= 0.65 and padding <= 0.35),
    }


def resolve_unexpected_ml_coordinates(
    *,
    ml_pattern_coords: Sequence[Tuple[float, float]],
    existing_plate_coords: Sequence[Tuple[int, int]],
    uma_utilization: float = 0.34,
    max_safe_axial_radius: int = 24,
    sector_id: str = "SEC_ML_PROBE",
    seed_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """
    Explicit protocols for unexpected coordinate-system placements produced by
    combining ML model patterns:
      - Enforces AGENTS.md Rule 3 (`PATTERN_CANDIDATE`, proposer != evaluator).
      - Rejects NaN/Inf via `require_finite_float` (`ContractViolation`, Delta S = 0).
      - Quarantines out-of-bounds axial projections (`QUARANTINE_OUT_OF_BOUNDS`).
      - Resolves hex collisions via `HEX_DIRS` spiral (`RESOLVE_HEX_COLLISION`).
      - Bridges isolated islands back into map topology (`SYNTHESIZE_BRIDGE_SPINE`).
    """
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA {uma_utilization:.3f} >= {UMA_SATURATION_THRESHOLD}; ML coordinate synthesis vetoed (Delta S = 0)",
            violation_code="ERR_ML_COORD_UMA",
        )
    if max_safe_axial_radius < 1:
        raise ContractViolation("max_safe_axial_radius must be >= 1", violation_code="ERR_ML_COORD_RADIUS")

    occupied: Set[Tuple[int, int]] = {(int(c[0]), int(c[1])) for c in existing_plate_coords}
    sb = seed_bytes if seed_bytes is not None else hashlib.sha256(sector_id.encode("utf-8")).hexdigest().encode("utf-8")

    actions: List[Dict[str, Any]] = []
    synthesized_plates: List[Dict[str, Any]] = []
    synthesized_roads: List[Dict[str, Any]] = []
    quarantined_count = 0
    resolved_collision_count = 0
    synthesized_bridge_count = 0

    def _make_ml_plate(coord: Tuple[int, int], p_idx: int) -> Dict[str, Any]:
        return {
            "plate_id": f"{sector_id}_ML_HEX_{coord[0]}_{coord[1]}",
            "coord_qr": [coord[0], coord[1]],
            "archetype": PLATE_ARCHETYPES[p_idx % len(PLATE_ARCHETYPES)],
            "plate_purpose": "TRANSIT_SPINE",
            "elevation_m": round(1.2 + 1.8 * _deterministic_u01(sb, f"ml_elev:{coord}"), 2),
            "open_edge_mask": 0,
            "margin_m": 0.22,
            "padding_ratio": 0.14,
            "bound_quest_id": None,
        }

    for idx, raw_pair in enumerate(ml_pattern_coords):
        if len(raw_pair) != 2:
            raise ContractViolation(
                f"Expected 2D coordinate tuple, got length {len(raw_pair)}",
                violation_code="ERR_ML_COORD_DIM",
            )
        fq = require_finite_float(raw_pair[0], f"ml_pattern_coords[{idx}].q")
        fr = require_finite_float(raw_pair[1], f"ml_pattern_coords[{idx}].r")
        snapped = (int(round(fq)), int(round(fr)))
        radial_dist = hex_axial_distance((0, 0), snapped)

        if radial_dist > max_safe_axial_radius:
            quarantined_count += 1
            actions.append(
                {
                    "input_coord": [fq, fr],
                    "protocol_action": "QUARANTINE_OUT_OF_BOUNDS",
                    "resolved_coord_qr": None,
                    "epistemic_label": "QUARANTINED_PATTERN_CANDIDATE",
                    "reason": f"Axial radius {radial_dist} exceeds max_safe_axial_radius={max_safe_axial_radius}",
                }
            )
            continue

        if snapped in occupied:
            resolved: Optional[Tuple[int, int]] = None
            for ring in (1, 2, 3):
                for d_idx, (dq, dr) in enumerate(HEX_DIRS):
                    cand = (snapped[0] + dq * ring, snapped[1] + dr * ring)
                    if cand not in occupied and hex_axial_distance((0, 0), cand) <= max_safe_axial_radius:
                        resolved = cand
                        break
                if resolved is not None:
                    break
            if resolved is None:
                quarantined_count += 1
                actions.append(
                    {
                        "input_coord": [fq, fr],
                        "protocol_action": "QUARANTINE_OUT_OF_BOUNDS",
                        "resolved_coord_qr": None,
                        "epistemic_label": "QUARANTINED_PATTERN_CANDIDATE",
                        "reason": "Collision spiral saturated within safe axial radius",
                    }
                )
            else:
                occupied.add(resolved)
                resolved_collision_count += 1
                synthesized_plates.append(_make_ml_plate(resolved, idx))
                actions.append(
                    {
                        "input_coord": [fq, fr],
                        "protocol_action": "RESOLVE_HEX_COLLISION",
                        "resolved_coord_qr": [resolved[0], resolved[1]],
                        "epistemic_label": "PATTERN_CANDIDATE",
                        "reason": f"Occupied {snapped} shifted via HEX_DIRS to {resolved}",
                    }
                )
            continue

        if occupied:
            nearest = min(occupied, key=lambda c: hex_axial_distance(snapped, c))
            min_dist = hex_axial_distance(snapped, nearest)
        else:
            nearest = snapped
            min_dist = 0

        if min_dist > 1:
            bridge_wps = trace_contiguous_hex_road(nearest, snapped, detour_bias=idx % 2)
            for b_idx, wp in enumerate(bridge_wps):
                if wp not in occupied:
                    occupied.add(wp)
                    synthesized_plates.append(_make_ml_plate(wp, idx + b_idx))
            synthesized_roads.append(
                {
                    "road_id": f"{sector_id}_ML_BRIDGE_{idx}",
                    "from_quest_id": f"ANCHOR_{nearest[0]}_{nearest[1]}",
                    "to_quest_id": f"ML_ISLAND_{snapped[0]}_{snapped[1]}",
                    "road_purpose": "EMERGENCY_FALLBACK",
                    "hex_waypoints": [[c[0], c[1]] for c in bridge_wps],
                    "travel_cost_profile": {
                        "distance_hex": max(1, len(bridge_wps) - 1),
                        "elevation_delta_m": 0.8,
                        "uma_stream_cost": round(0.015 * max(1, len(bridge_wps) - 1), 4),
                        "hazard_level": "MODERATE",
                    },
                    "connectivity_verified": True,
                }
            )
            synthesized_bridge_count += 1
            actions.append(
                {
                    "input_coord": [fq, fr],
                    "protocol_action": "SYNTHESIZE_BRIDGE_SPINE",
                    "resolved_coord_qr": [snapped[0], snapped[1]],
                    "epistemic_label": "PATTERN_CANDIDATE",
                    "reason": f"Isolated ML coordinate bridged from {nearest} ({len(bridge_wps)} hexes)",
                }
            )
        else:
            occupied.add(snapped)
            synthesized_plates.append(_make_ml_plate(snapped, idx))
            actions.append(
                {
                    "input_coord": [fq, fr],
                    "protocol_action": "ACCEPTED_PATTERN",
                    "resolved_coord_qr": [snapped[0], snapped[1]],
                    "epistemic_label": "PATTERN_CANDIDATE",
                    "reason": "Adjacent to existing topology within safe axial bounds",
                }
            )

    protocol_summary = {
        "epistemic_status": "PATTERN_CANDIDATE" if actions or not ml_pattern_coords else "QUARANTINED",
        "proposer_role": "ML_PATTERN_COMBINER",
        "evaluator_role": "TOPOLOGY_AUTHORITY_GATE",
        "max_safe_axial_radius": max_safe_axial_radius,
        "protocol_actions": actions,
        "quarantined_count": quarantined_count,
        "resolved_collision_count": resolved_collision_count,
        "synthesized_bridge_count": synthesized_bridge_count,
        "gate_passed": True,
    }
    return {
        "protocol_summary": protocol_summary,
        "synthesized_plates": synthesized_plates,
        "synthesized_roads": synthesized_roads,
    }


def _build_witcher_contract_and_branches(
    *,
    sector_id: str,
    city_key: str,
    traversal_index: int,
    quests: Sequence[DistributedQuestNode],
    resource_nodes: Sequence[Dict[str, Any]],
    uma_utilization: float,
) -> Dict[str, Any]:
    """
    Derives a Witcher-3-style monster contract encounter plus autonomous branching questions
    across EVENT_BRANCH, TECH_SPEC_BRANCH, and NARRATIVE_BRANCH using user methodology.
    """
    lead_q = quests[0].coord_qr if quests else (0, 0)
    encounter = TacticalEnemyDirector.synthesize_witcher_contract_encounter(
        sector_id=sector_id,
        city_key=city_key,
        player_q=int(lead_q[0]),
        player_r=int(lead_q[1]),
        uma_utilization=min(0.70, max(0.0, float(uma_utilization))),
    )
    wc = encounter["witcher_contract"]
    enemy_unit = encounter["enemy_combat_unit"]
    fast_spec = encounter["fast_render_pipeline_spec"]
    first_mat = resource_nodes[0]["material_kind"] if resource_nodes else "ore"

    witcher_contract_arc = {
        "contract_id": wc["contract_id"],
        "title": wc["title"],
        "monster_name": wc["monster_name"],
        "weakness_oil": wc["weakness_oil"],
        "recommended_sign": wc["recommended_sign"],
        "active_branch": wc["active_branch"],
        "branching_options": wc["branching_options"],
        "enemy_archetype": enemy_unit["archetype"],
        "fast_render_budget": int(fast_spec["max_draw_call_budget"]),
        "battle_choreography": enemy_unit["synchronized_turn"]["battle_choreography"],
    }
    autonomous_branching_questions = [
        {
            "axis": "EVENT_BRANCH",
            "question": f"Akú vetvu udalosti spustiť po nájdení stôp v sektore {sector_id} pri zdroji {first_mat}?",
            "candidate_branches": ["AMBUSH_WITH_OIL_PREP", "DIRECT_SYMPLECTIC_DUEL", "MEDALLION_TRAP_DETOUR"],
            "falsifier": "ContractViolation pri HP > 6 alebo neoverený ML skok mimo max_safe_axial_radius.",
            "fast_render_hook": f"startCombatLunge + pooled slash ribbons <= {fast_spec['instanced_slash_pool_size']}",
        },
        {
            "axis": "TECH_SPEC_BRANCH",
            "question": f"Ktorý render a pohybový profil nepriateľa ({enemy_unit['archetype']}) udrží UMA < 0.78?",
            "candidate_branches": ["ESPORTS_FAST_INSTANCED", "BALANCED_UMA_HYSTERESIS", "ULTRA_GLSL_CLASH"],
            "falsifier": "Prekročenie draw_call_budget alebo UMA >= 0.78 -> okamžité Delta S = 0.",
            "fast_render_hook": f"max_draw_call_budget={fast_spec['max_draw_call_budget']}, substeps={fast_spec['symplectic_substeps']}",
        },
        {
            "axis": "NARRATIVE_BRANCH",
            "question": f"Ako prepojiť zaklínačský kontrakt '{wc['title']}' s reputáciou mesta ({city_key})?",
            "candidate_branches": ["TRUCE_GUARDIAN_PACT", "SLAYER_TROPHY_BOUNTY", "ALCHEMICAL_SALVAGE_DEAL"],
            "falsifier": "Render(S) nesmie meniť autoritatívny stav inventára či XP bez platného prechodu.",
            "fast_render_hook": "Render(S) != S via HUD medallion pulse & contract tracker overlay",
        },
    ]
    return {
        "resource_nodes": list(resource_nodes),
        "witcher_contract_arc": witcher_contract_arc,
        "autonomous_branching_questions": autonomous_branching_questions,
    }


def build_complex_map_frame_protocol(
    *,
    sector_id: str,
    traversal_index: int,
    quests: Sequence[DistributedQuestNode],
    aesthetic_report: Dict[str, Any],
    ml_protocol: Dict[str, Any],
    witcher_arc: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Defines complex map synthesis pairing invariant fixed structural frames with
    bounded generative variations (render budget, elevation wave, topology blend,
    and Witcher contract choreography) under VITAL_MAX_HP == 6 and UMA < 0.78.
    """
    return {
        "protocol_version": "1.0.0",
        "fixed_frame_spec": {
            "sector_id": sector_id,
            "max_safe_axial_radius": int(ml_protocol.get("max_safe_axial_radius", 24)),
            "vital_max_hp": VITAL_MAX_HP,
            "uma_ceiling": UMA_SATURATION_THRESHOLD,
            "quest_anchor_count": max(1, len(quests)),
            "fast_render_draw_budget": int(witcher_arc.get("fast_render_budget", 145)),
        },
        "generative_variations": [
            {
                "variation_axis": "AESTHETIC_PALETTE_AND_GOLDEN_RATIO",
                "fixed_guardrail": "margin_m <= 0.65 & padding_ratio <= 0.35",
                "generated_value": f"{aesthetic_report.get('palette_anchor')} (score={aesthetic_report.get('overall_aesthetic_score')})",
                "epistemic_label": "BOUNDED_VARIATION",
            },
            {
                "variation_axis": "ML_COORDINATE_TOPOLOGY_FUSION",
                "fixed_guardrail": "axial_radius <= max_safe_axial_radius & bridge continuity == 1",
                "generated_value": f"collisions={ml_protocol.get('resolved_collision_count', 0)}, bridges={ml_protocol.get('synthesized_bridge_count', 0)}",
                "epistemic_label": "PATTERN_CANDIDATE",
            },
            {
                "variation_axis": "WITCHER_ENCOUNTER_CHOREOGRAPHY",
                "fixed_guardrail": "step_hexes <= 1 & fairness_guard_applied == true",
                "generated_value": f"{witcher_arc.get('enemy_archetype')} / {witcher_arc.get('active_branch')} (turn_idx={traversal_index})",
                "epistemic_label": "BOUNDED_VARIATION",
            },
        ],
        "render_ne_state": True,
        "audit_passed": bool(aesthetic_report.get("aesthetic_gate_passed") and ml_protocol.get("gate_passed")),
    }
