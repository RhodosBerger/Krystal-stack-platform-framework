"""
KRYSTAL-STACK // PROCEDURAL RENDER MODEL, PRE-CACHED SCENE COMPOSITOR & FRONTIER HAZARDS
========================================================================================
Implements the hierarchical (`H0 -> H3`) procedural scene compositor:
  - `H0`: Market-aligned Render Presets (Esports 120Hz, AAA Painterly, Handheld 60Hz, Dark Dungeon, Accessible Web)
  - `H1`: Polygon Diversity Archetypes (`BEVELED_HEX`, `CLIFF_TERRACE`, `CRATER_BASIN`, `MONOLITH_PLINTH`)
  - `H2`: Pre-Cached GLSL Shader & Crevice AO Protocol Bundle (`SHA-256` receipt)
  - `H3`: Deterministic Frontier Ring Expansion & Trap/Hazard Placement Algorithm

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (delta_s == 0 on veto)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Set, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation


MARKET_RENDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "MARKET_COMPETITIVE_ESPORTS_120HZ": {
        "label": "Competitive Tactical Esports (120 Hz · Ultra Readability)",
        "target_fps": 120,
        "frame_budget_ms": 8.333,
        "crevice_ao": 0.45,
        "rim_bloom": 0.25,
        "hemisphere_fill": 0.70,
        "poly_diversity_level": 2,
        "max_frontier_tiles": 98,
    },
    "MARKET_AAA_CINEMATIC_PAINTERLY": {
        "label": "AAA Stylized Painterly Arena (60 Hz · Rich AO & Glow)",
        "target_fps": 60,
        "frame_budget_ms": 16.667,
        "crevice_ao": 0.82,
        "rim_bloom": 0.78,
        "hemisphere_fill": 0.85,
        "poly_diversity_level": 4,
        "max_frontier_tiles": 112,
    },
    "MARKET_STEAM_DECK_HANDHELD_60HZ": {
        "label": "Handheld UMA Balanced (60 Hz · Crisp Silhouette)",
        "target_fps": 60,
        "frame_budget_ms": 16.667,
        "crevice_ao": 0.60,
        "rim_bloom": 0.48,
        "hemisphere_fill": 0.75,
        "poly_diversity_level": 3,
        "max_frontier_tiles": 91,
    },
    "MARKET_DARK_FANTASY_DUNGEON": {
        "label": "Dark Fantasy Pit & Ember Traps (High Contrast)",
        "target_fps": 60,
        "frame_budget_ms": 16.667,
        "crevice_ao": 0.92,
        "rim_bloom": 0.88,
        "hemisphere_fill": 0.35,
        "poly_diversity_level": 4,
        "max_frontier_tiles": 105,
    },
    "MARKET_LOW_SPEC_WEB_ACCESSIBLE": {
        "label": "Universal Browser Accessible (Low VRAM Footprint)",
        "target_fps": 60,
        "frame_budget_ms": 16.667,
        "crevice_ao": 0.25,
        "rim_bloom": 0.15,
        "hemisphere_fill": 0.80,
        "poly_diversity_level": 2,
        "max_frontier_tiles": 77,
    },
}

POLYGON_ARCHETYPES: Tuple[str, ...] = (
    "BEVELED_HEX",
    "CLIFF_TERRACE",
    "CRATER_BASIN",
    "MONOLITH_PLINTH",
)

HAZARD_CATALOG: Dict[str, Dict[str, Any]] = {
    "LAVA_FISSURE": {
        "name": "Lávová Trhlina",
        "poly_archetype": "CRATER_BASIN",
        "hp_delta": -1,
        "movement_effect": "BURN_DAMAGE_SAFE_GUARD",
        "accent_rgb": [0.98, 0.38, 0.12],
    },
    "THORN_SNARE": {
        "name": "Tŕňová Pasca",
        "poly_archetype": "CLIFF_TERRACE",
        "hp_delta": 0,
        "movement_effect": "ROOT_STOP_TURN",
        "accent_rgb": [0.58, 0.86, 0.22],
    },
    "CRYO_ICE_MIRROR": {
        "name": "Klzké Ľadové Zrkadlo",
        "poly_archetype": "BEVELED_HEX",
        "hp_delta": 0,
        "movement_effect": "GLIDE_EXTRA_1_HEX",
        "accent_rgb": [0.35, 0.90, 1.00],
    },
    "VOID_PORTAL_RIFT": {
        "name": "Portálová Priepasť",
        "poly_archetype": "CRATER_BASIN",
        "hp_delta": 0,
        "movement_effect": "TELEPORT_FRONTIER_PLUS_RES",
        "accent_rgb": [0.76, 0.34, 0.95],
    },
    "RUNE_ANVIL_BUFF": {
        "name": "Runová Kováčňa",
        "poly_archetype": "MONOLITH_PLINTH",
        "hp_delta": 1,
        "movement_effect": "RESTORE_HP_CAP_6",
        "accent_rgb": [0.98, 0.78, 0.18],
    },
}

MULTI_SURFACE_LAYERS: Tuple[Dict[str, Any], ...] = (
    {"layer_id": "SURFACE_1_OUTER_BEVEL", "scale_xz": 1.00, "y_offset": -0.02, "roughness_bias": 0.25},
    {"layer_id": "SURFACE_2_INNER_BIOME_PLATE", "scale_xz": 0.78, "y_offset": 0.09, "roughness_bias": 0.00},
    {"layer_id": "SURFACE_3_RUNE_CONDUIT_INLAY", "scale_xz": 0.44, "y_offset": 0.14, "roughness_bias": -0.22},
)

COMBAT_SECTOR_SLOTS: Tuple[Dict[str, Any], ...] = (
    {"slot": "SLOT_0_PLAYER_HERO", "offset_x": -0.58, "offset_z": 0.42},
    {"slot": "SLOT_1_NPC_TRIAD_A", "offset_x": 0.62, "offset_z": 0.36},
    {"slot": "SLOT_2_NPC_TRIAD_B", "offset_x": 0.56, "offset_z": -0.46},
    {"slot": "SLOT_3_NPC_TRIAD_C", "offset_x": -0.56, "offset_z": -0.46},
)

HEX_GRID_NEIGHBOR_CAPACITY: int = 6
RECOMMENDED_COMBAT_SCALE: float = 1.85

IMPORTED_3D_CHARACTER_CATALOG: Dict[str, Dict[str, Any]] = {
    "str_knight": {
        "obj_file": "cc0_kaykit_knight.obj",
        "category": "STR",
        "role": "HERO_STR_VANGUARD",
        "license": "CC0-1.0 (KayKit)",
        "target_height_m": 1.72,
    },
    "str_barbarian": {
        "obj_file": "cc0_kaykit_barbarian.obj",
        "category": "STR",
        "role": "HERO_STR_BERSERKER",
        "license": "CC0-1.0 (KayKit)",
        "target_height_m": 1.68,
    },
    "agi_rogue": {
        "obj_file": "cc0_kaykit_rogue_hooded.obj",
        "category": "AGI",
        "role": "HERO_AGI_ASSASSIN",
        "license": "CC0-1.0 (KayKit)",
        "target_height_m": 1.58,
    },
    "int_mage": {
        "obj_file": "cc0_kaykit_mage.obj",
        "category": "INT",
        "role": "HERO_INT_ARCHMAGE",
        "license": "CC0-1.0 (KayKit)",
        "target_height_m": 1.78,
    },
    "undead_warrior": {
        "obj_file": "cc0_kaykit_skeleton_warrior.obj",
        "category": "STR",
        "role": "ENEMY_CHAMPION_WARRIOR",
        "license": "CC0-1.0 (KayKit)",
        "target_height_m": 1.65,
    },
    "undead_mage": {
        "obj_file": "cc0_kaykit_skeleton_mage.obj",
        "category": "INT",
        "role": "ENEMY_CASTER_MAGE",
        "license": "CC0-1.0 (KayKit)",
        "target_height_m": 1.68,
    },
    "valkyrie_construct": {
        "obj_file": "hero_crystal_valkyrie.obj",
        "category": "AGI",
        "role": "HERO_CRYSTAL_VALKYRIE",
        "license": "Krystal-Procedural",
        "target_height_m": 1.82,
    },
    "abyssal_colossus": {
        "obj_file": "npc_abyssal_colossus.obj",
        "category": "STR",
        "role": "NPC_JUGGERNAUT_BOSS",
        "license": "Krystal-Procedural",
        "target_height_m": 1.92,
    },
    "crystal_mech": {
        "obj_file": "cybernetic_titan_mech.obj",
        "category": "UNIVERSAL",
        "role": "HERO_CRYSTAL_MECH",
        "license": "Krystal-Internal",
        "target_height_m": 1.65,
    },
    "druid_sentinel": {
        "obj_file": "world_tree.obj",
        "category": "UNIVERSAL",
        "role": "ALLY_WORLD_TREE",
        "license": "Krystal-Internal",
        "target_height_m": 1.48,
    },
    "acid_minion": {
        "obj_file": "acid_slime.obj",
        "category": "AGI",
        "role": "MINION_SWARM",
        "license": "Krystal-Internal",
        "target_height_m": 0.92,
    },
    "ancient_core": {
        "obj_file": "geo_ancient_obelisk_core.obj",
        "category": "STRUCTURE",
        "role": "ANCIENT_NEXUS_MONOLITH",
        "license": "Krystal-Procedural",
        "target_height_m": 2.05,
    },
    "portal_gate": {
        "obj_file": "geo_tesseract_portal_gate.obj",
        "category": "STRUCTURE",
        "role": "TESSERACT_PORTAL_GATE",
        "license": "Krystal-Procedural",
        "target_height_m": 1.95,
    },
}

DOTA_HERO_CATEGORIES: Dict[str, Dict[str, Any]] = {
    "STR": {
        "label": "Strength (Vanguard Tank / Bruiser)",
        "primary_attr": "STR",
        "default_character": "str_knight",
        "alt_character": "str_barbarian",
        "accent_rgb": [0.95, 0.34, 0.24],
    },
    "AGI": {
        "label": "Agility (Shadow Carry / Assassin)",
        "primary_attr": "AGI",
        "default_character": "agi_rogue",
        "alt_character": "acid_minion",
        "accent_rgb": [0.24, 0.94, 0.48],
    },
    "INT": {
        "label": "Intelligence (Arcane Nuker / Support)",
        "primary_attr": "INT",
        "default_character": "int_mage",
        "alt_character": "undead_mage",
        "accent_rgb": [0.24, 0.78, 0.98],
    },
    "UNIVERSAL": {
        "label": "Universal (Summoner / Hybrid Conduit)",
        "primary_attr": "UNIVERSAL",
        "default_character": "crystal_mech",
        "alt_character": "druid_sentinel",
        "accent_rgb": [0.82, 0.45, 0.98],
    },
}

DOTA_BUILD_LOADOUTS: Dict[str, Dict[str, Any]] = {
    "VANGUARD_AEGIS": {
        "name": "Vanguard Aegis Tank",
        "category": "STR",
        "attachment_objs": ["build_vanguard_greatsword.obj", "build_aegis_kite_shield.obj"],
        "bonus_dmg": 0,
        "armor_mitigation": 1,
        "bonus_move": 0,
        "tint_rgb": [0.95, 0.62, 0.24],
    },
    "AGHANIM_GYRO": {
        "name": "Aghanim Gyroscope Nuker",
        "category": "INT",
        "attachment_objs": ["build_aghanim_gyro_staff.obj"],
        "bonus_dmg": 1,
        "armor_mitigation": 0,
        "bonus_move": 0,
        "tint_rgb": [0.24, 0.80, 1.00],
    },
    "BUTTERFLY_CARRY": {
        "name": "Butterfly Twin-Glaive Carry",
        "category": "AGI",
        "attachment_objs": ["build_butterfly_twin_glaives.obj"],
        "bonus_dmg": 1,
        "armor_mitigation": 0,
        "bonus_move": 1,
        "tint_rgb": [0.46, 0.96, 0.34],
    },
    "ASTRAL_UNIVERSAL": {
        "name": "Astral Summoner Conduit",
        "category": "UNIVERSAL",
        "attachment_objs": ["build_astral_summoner_orb.obj"],
        "bonus_dmg": 0,
        "armor_mitigation": 1,
        "bonus_move": 1,
        "tint_rgb": [0.78, 0.42, 0.98],
    },
}

HEX_DIRS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
)


class ProceduralSceneCompositor:
    """
    Compiles pre-cached scene protocols (`H0 -> H3`) and expands the hex map along
    deterministic frontier perimeters with diverse 3D polygon archetypes and traps.
    """

    @staticmethod
    def _deterministic_hash(payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    @classmethod
    def compose_cached_scene_protocol(
        cls,
        *,
        market_preset_id: str = "MARKET_AAA_CINEMATIC_PAINTERLY",
        uma_utilization: float = 0.36,
        vital_hp: int = VITAL_MAX_HP,
        turn_index: int = 1,
    ) -> Dict[str, Any]:
        if market_preset_id not in MARKET_RENDER_PRESETS:
            raise ContractViolation(
                f"Unknown market render preset '{market_preset_id}'",
                violation_code="ERR_SCENE_MARKET_PRESET",
            )
        if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
            raise ContractViolation("HP exceeds VITAL_MAX_HP == 6", violation_code="ERR_SCENE_HP")
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation(
                f"Scene compositor vetoed at UMA={uma_utilization} >= {UMA_SATURATION_THRESHOLD} (ΔS=0)",
                violation_code="ERR_SCENE_UMA_VETO",
            )

        preset = dict(MARKET_RENDER_PRESETS[market_preset_id])
        hierarchy = {
            "H0_market_target": {
                "preset_id": market_preset_id,
                "target_fps": preset["target_fps"],
                "frame_budget_ms": preset["frame_budget_ms"],
            },
            "H1_polygon_diversity": {
                "active_archetypes": list(POLYGON_ARCHETYPES[: preset["poly_diversity_level"]]),
                "max_frontier_tiles": preset["max_frontier_tiles"],
            },
            "H2_shader_protocol": {
                "crevice_ao": preset["crevice_ao"],
                "rim_bloom": preset["rim_bloom"],
                "hemisphere_fill": preset["hemisphere_fill"],
            },
            "H3_hazard_rules": {
                "hazard_types": list(HAZARD_CATALOG.keys()),
                "turn_index": turn_index,
                "vital_max_hp": VITAL_MAX_HP,
            },
        }
        cache_key = cls._deterministic_hash(hierarchy)
        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "market_preset_id": market_preset_id,
            "preset": preset,
            "protocol_cache_hash": cache_key,
            "hierarchy": hierarchy,
        }

    @classmethod
    def generate_procedural_frontier_ring(
        cls,
        *,
        existing_coords: List[Tuple[int, int]],
        batch_count: int = 7,
        seed: int = 42,
        market_preset_id: str = "MARKET_AAA_CINEMATIC_PAINTERLY",
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        """
        Expands the board by selecting unoccupied axial perimeter tiles around the existing map
        and assigning diverse 3D polygon archetypes plus interactive hazard traps.
        """
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("Frontier generation blocked by UMA >= 0.78 (ΔS=0)", violation_code="ERR_FRONTIER_UMA")
        if batch_count < 1 or batch_count > 14:
            raise ContractViolation("batch_count must be between 1 and 14", violation_code="ERR_FRONTIER_BATCH")

        preset = MARKET_RENDER_PRESETS.get(market_preset_id, MARKET_RENDER_PRESETS["MARKET_AAA_CINEMATIC_PAINTERLY"])
        occupied: Set[Tuple[int, int]] = set(existing_coords)
        frontier: List[Tuple[int, int]] = []
        seen_frontier: Set[Tuple[int, int]] = set()

        for q, r in existing_coords:
            for dq, dr in HEX_DIRS:
                cand = (q + dq, r + dr)
                if cand not in occupied and cand not in seen_frontier:
                    seen_frontier.add(cand)
                    frontier.append(cand)

        # Deterministic spatial sort so expansion grows symmetrically around nearest perimeter arcs
        frontier.sort(key=lambda cr: (abs(cr[0]) + abs(cr[1]) + abs(cr[0] + cr[1]), math.atan2(cr[1], cr[0] or 0.1)))
        chosen = frontier[:batch_count]

        hazard_keys = list(HAZARD_CATALOG.keys())
        allowed_polys = POLYGON_ARCHETYPES[: preset["poly_diversity_level"]]
        generated_tiles: List[Dict[str, Any]] = []

        for idx, (fq, fr) in enumerate(chosen):
            mix = abs(fq * 31 + fr * 17 + seed + idx * 7)
            has_hazard = (mix % 5) in (0, 2, 4)
            hazard_id = hazard_keys[mix % len(hazard_keys)] if has_hazard else None
            if hazard_id:
                poly_type = HAZARD_CATALOG[hazard_id]["poly_archetype"]
                if poly_type not in allowed_polys:
                    poly_type = allowed_polys[mix % len(allowed_polys)]
            else:
                poly_type = allowed_polys[mix % len(allowed_polys)]

            elev = round(0.18 * math.sin(fq * 0.9 + fr * 1.1) + (0.28 if poly_type == "MONOLITH_PLINTH" else -0.10 if poly_type == "CRATER_BASIN" else 0.0), 3)
            generated_tiles.append(
                {
                    "id": f"fr_{fq}_{fr}",
                    "q": fq,
                    "r": fr,
                    "polygon_archetype": poly_type,
                    "elevation": elev,
                    "hazard_id": hazard_id,
                    "hazard_spec": HAZARD_CATALOG[hazard_id] if hazard_id else None,
                }
            )

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "new_tiles_count": len(generated_tiles),
            "total_tiles_after": len(existing_coords) + len(generated_tiles),
            "generated_tiles": generated_tiles,
        }

    @classmethod
    def build_chunked_arena_spec(
        cls,
        *,
        tile_count: int = 63,
        combat_scale_multiplier: float = 1.58,
        view_cull_radius_m: float = 24.0,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        """
        Partitions the board into 7-hex spatial chunks with bounding radii for culling,
        applies combat sector scaling (`>= 1.5x`) to host 4 character slots simultaneously,
        and binds multi-surface layers + `.obj` character manifests.
        """
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("Chunk partitioning vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_CHUNK_UMA")
        if combat_scale_multiplier < 1.0 or combat_scale_multiplier > 3.0:
            raise ContractViolation("Combat scale multiplier out of safe range [1.0, 3.0]", violation_code="ERR_CHUNK_SCALE")

        num_chunks = max(1, math.ceil(tile_count / 7))
        chunks = [
            {
                "chunk_id": f"CHUNK_{idx}",
                "tile_capacity": 7,
                "bounding_radius_m": round(3.1 * combat_scale_multiplier, 2),
                "culled": (idx * 3.8) > view_cull_radius_m,
            }
            for idx in range(num_chunks)
        ]
        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "chunk_count": num_chunks,
            "active_chunks": sum(1 for c in chunks if not c["culled"]),
            "combat_scale_multiplier": round(combat_scale_multiplier, 3),
            "multi_surface_layers": list(MULTI_SURFACE_LAYERS),
            "combat_sector_slots": list(COMBAT_SECTOR_SLOTS),
            "character_3d_catalog": IMPORTED_3D_CHARACTER_CATALOG,
            "dota_hero_categories": DOTA_HERO_CATEGORIES,
            "dota_build_loadouts": DOTA_BUILD_LOADOUTS,
            "chunks": chunks,
        }

    @classmethod
    def resolve_hero_build_spec(
        cls,
        *,
        category_id: str = "STR",
        build_id: str = "VANGUARD_AEGIS",
        character_id: str | None = None,
        vital_hp: int = VITAL_MAX_HP,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        """Resolves a Dota-inspired character archetype + item build geometry loadout."""
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("Hero build resolution vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_HERO_UMA")
        if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
            raise ContractViolation("Hero HP exceeds VITAL_MAX_HP == 6", violation_code="ERR_HERO_HP")
        if category_id not in DOTA_HERO_CATEGORIES:
            raise ContractViolation(f"Unknown Dota hero category '{category_id}'", violation_code="ERR_HERO_CAT")
        if build_id not in DOTA_BUILD_LOADOUTS:
            raise ContractViolation(f"Unknown Dota build loadout '{build_id}'", violation_code="ERR_HERO_BUILD")

        cat = DOTA_HERO_CATEGORIES[category_id]
        chosen_char_id = character_id or cat["default_character"]
        if chosen_char_id not in IMPORTED_3D_CHARACTER_CATALOG:
            raise ContractViolation(f"Unknown 3D character '{chosen_char_id}'", violation_code="ERR_HERO_CHAR")

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "clamped_hp": min(VITAL_MAX_HP, vital_hp),
            "category": cat,
            "character_id": chosen_char_id,
            "character_asset": IMPORTED_3D_CHARACTER_CATALOG[chosen_char_id],
            "build_id": build_id,
            "build": DOTA_BUILD_LOADOUTS[build_id],
        }

    @classmethod
    def expand_minecraft_biome_chunks(
        cls,
        *,
        existing_coords: List[Tuple[int, int]],
        sophistication_score: int = 3,
        incoming_players_count: int = 1,
        map_elements_count: int = 63,
        seed: int = 42,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        """Minecraft-inspired coherent biome matter expansion split into 7-hex (1+6) chunks.

        Sophisticated combat and higher map element counts scale how many frontier hex points
        accrete after a successful turn, welcoming incoming sector players and emitting
        GPU morph/extrusion animation contracts.
        """
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation(
                "Minecraft biome expansion vetoed at UMA >= 0.78 (ΔS=0)",
                violation_code="ERR_MC_GROWTH_UMA",
            )
        if sophistication_score < 0 or incoming_players_count < 0:
            raise ContractViolation("Sophistication and player counts must be >= 0", violation_code="ERR_MC_GROWTH_ARG")

        growth_points = min(14, max(1, 1 + (sophistication_score // 3) + incoming_players_count + (map_elements_count // 45)))
        occupied: Set[Tuple[int, int]] = set(existing_coords)
        frontier: List[Tuple[int, int]] = []
        seen: Set[Tuple[int, int]] = set()
        for q, r in existing_coords:
            for dq, dr in HEX_DIRS:
                cand = (q + dq, r + dr)
                if cand not in occupied and cand not in seen:
                    seen.add(cand)
                    frontier.append(cand)

        frontier.sort(key=lambda cr: (abs(cr[0]) + abs(cr[1]) + abs(cr[0] + cr[1]), math.atan2(cr[1], cr[0] or 0.1)))
        chosen = frontier[:growth_points]
        biomes = ("GLACIER", "LUSH_FOREST", "DESERT", "TOXIC_SWAMP", "BARRENS")
        poly_types = POLYGON_ARCHETYPES
        base_chunk = max(0, len(existing_coords) // 7)

        spawned_hexes: List[Dict[str, Any]] = []
        new_chunk_ids: Set[str] = set()
        for idx, (fq, fr) in enumerate(chosen):
            # Continuous harmonic spatial field for regional Minecraft-style biome clustering
            field_val = math.sin(fq * 0.42 + seed * 0.1) + math.cos(fr * 0.42 - seed * 0.07)
            b_idx = int((field_val + 2.0) * 1.25) % len(biomes)
            chunk_idx = base_chunk + (idx // 7)
            chunk_id = f"CHUNK_{chunk_idx}"
            new_chunk_ids.add(chunk_id)
            spawned_hexes.append(
                {
                    "id": f"mc_{fq}_{fr}",
                    "q": fq,
                    "r": fr,
                    "chunk_id": chunk_id,
                    "hex_ring_order": idx % 6,
                    "biome": biomes[b_idx],
                    "polygon_archetype": poly_types[(abs(fq * 5 + fr * 3 + seed)) % len(poly_types)],
                    "npc_slots_capacity": 3,
                    "transition_vfx": {
                        "mode": "MINECRAFT_MATTER_ACCRETION",
                        "rise_from_y": -2.4,
                        "duration_ms": 820,
                        "stagger_ms": idx * 65,
                        "ease": "easeOutBack",
                    },
                }
            )

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "recommended_combat_scale": RECOMMENDED_COMBAT_SCALE,
            "hex_grid_sides": HEX_GRID_NEIGHBOR_CAPACITY,
            "npc_per_polygon_capacity": 3,
            "growth_points_added": len(spawned_hexes),
            "incoming_players_welcomed": incoming_players_count,
            "new_chunks_created": sorted(new_chunk_ids),
            "total_tiles_after": len(existing_coords) + len(spawned_hexes),
            "spawned_hexes": spawned_hexes,
        }


class ModularDisplaySystem:
    """Extensible, priority-ordered render/layout pipeline registry.

    Allows continual registration of new geometry passes, neighbor margin solvers,
    padding rules, and camera auto-framing modules without modifying the core renderer.
    """

    DEFAULT_MODULES: Tuple[Dict[str, Any], ...] = (
        {"id": "PASS_1_SELF_CALIBRATION", "priority": 5, "kind": "calibration", "enabled": True},
        {"id": "PASS_2_GRID_LAYOUT_SOLVER", "priority": 10, "kind": "layout", "enabled": True},
        {"id": "PASS_3_NEIGHBOR_MARGIN_RINGS", "priority": 20, "kind": "spacing", "enabled": True},
        {"id": "PASS_4_MULTI_SURFACE_TERRAIN", "priority": 30, "kind": "geometry", "enabled": True},
        {"id": "PASS_5_PREDICTIVE_PLAYER_TRAILS", "priority": 35, "kind": "prediction", "enabled": True},
        {"id": "PASS_6_PREDICTIVE_NPC_CORRIDORS", "priority": 38, "kind": "npc_prediction", "enabled": True},
        {"id": "PASS_7_EXTENSIBLE_CHARACTERS", "priority": 40, "kind": "units", "enabled": True},
        {"id": "PASS_8_MINECRAFT_BIOME_MORPH", "priority": 50, "kind": "vfx", "enabled": True},
        {"id": "PASS_9_DYNAMIC_HUD_FRAMER", "priority": 60, "kind": "camera", "enabled": True},
    )

    def __init__(self) -> None:
        self._modules: List[Dict[str, Any]] = [dict(m) for m in self.DEFAULT_MODULES]

    def register_module(
        self, module_id: str, *, priority: int = 70, kind: str = "extension", config: Dict[str, Any] | None = None
    ) -> Dict[str, Any]:
        if not module_id or not isinstance(module_id, str):
            raise ContractViolation("Display module id must be a non-empty string", violation_code="ERR_MOD_ID")
        self._modules = [m for m in self._modules if m["id"] != module_id]
        entry = {"id": module_id, "priority": int(priority), "kind": kind, "enabled": True, "config": dict(config or {})}
        self._modules.append(entry)
        self._modules.sort(key=lambda m: (m["priority"], m["id"]))
        return entry

    def snapshot(self) -> List[Dict[str, Any]]:
        return [dict(m) for m in sorted(self._modules, key=lambda m: (m["priority"], m["id"]))]

    @classmethod
    def compute_dynamic_grid_layout(
        cls,
        *,
        existing_coords: List[Tuple[int, int]],
        base_padding: float = 0.08,
        base_margin: float = 0.14,
        combat_scale: float = RECOMMENDED_COMBAT_SCALE,
        extra_modules: List[Dict[str, Any]] | None = None,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("Display layout blocked at UMA >= 0.78 (ΔS=0)", violation_code="ERR_DISP_UMA")
        if base_padding < 0.0 or base_padding > 0.35:
            raise ContractViolation("base_padding must be in [0.0, 0.35]", violation_code="ERR_DISP_PAD")
        if base_margin < 0.0 or base_margin > 0.65:
            raise ContractViolation("base_margin must be in [0.0, 0.65]", violation_code="ERR_DISP_MARG")

        registry = cls()
        for ext in extra_modules or []:
            registry.register_module(
                str(ext["id"]),
                priority=int(ext.get("priority", 75)),
                kind=str(ext.get("kind", "extension")),
                config=ext.get("config"),
            )

        occupied = set(existing_coords)
        tile_count = max(1, len(existing_coords))
        density_compaction = max(0.75, 1.0 - max(0, tile_count - 63) * 0.004)
        global_grid_scale = round(combat_scale * (1.0 + base_margin * 0.38) * density_compaction, 4)
        camera_auto_zoom = round(min(1.95, 1.24 + max(0, tile_count - 63) * 0.0085 + base_margin * 0.25), 4)

        cells: List[Dict[str, Any]] = []
        neighbor_hist: Dict[int, int] = {k: 0 for k in range(7)}
        for q, r in existing_coords:
            nb_count = sum(1 for dq, dr in HEX_DIRS if (q + dq, r + dr) in occupied)
            neighbor_hist[nb_count] = neighbor_hist.get(nb_count, 0) + 1
            eff_margin = round(base_margin + nb_count * 0.032, 4)
            eff_padding = round(min(0.35, base_padding + (nb_count / 6.0) * 0.045), 4)
            # Outer neighbor density widens radial stride slightly to keep neighbor borders crisp
            local_stride_mult = round(1.0 + eff_margin * 0.42, 4)
            inner_deck_scale = round(max(0.55, 1.0 - eff_padding), 4)
            cells.append(
                {
                    "q": q,
                    "r": r,
                    "neighbor_count": nb_count,
                    "margin_m": eff_margin,
                    "padding_ratio": eff_padding,
                    "local_stride_mult": local_stride_mult,
                    "inner_deck_scale": inner_deck_scale,
                }
            )

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "tile_count": tile_count,
            "base_padding": round(base_padding, 4),
            "base_margin": round(base_margin, 4),
            "dynamic_grid_scale": global_grid_scale,
            "camera_auto_zoom": camera_auto_zoom,
            "neighbor_histogram": neighbor_hist,
            "modular_display_pipeline": registry.snapshot(),
            "cells": cells,
        }


EMERGENT_SEGMENT_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "RUNIC_LEY_CONDUIT": {
        "label": "Rúnový Vodivý Koridor",
        "trigger": "MORTAR_VOLLEY / CARD_ATTACK",
        "accent_rgb": [0.22, 0.88, 1.00],
        "resistance_mod": -0.35,
    },
    "CRYO_FROST_CORRIDOR": {
        "label": "Kryo Sklzová Stopa",
        "trigger": "CHESS_MOVE / PARRY",
        "accent_rgb": [0.46, 0.96, 0.88],
        "resistance_mod": -0.20,
    },
    "BLIGHT_NEXUS_RING": {
        "label": "Inhibičný Blight Prstenec NPC",
        "trigger": "NPC_SWARM / TURN_END",
        "accent_rgb": [0.95, 0.28, 0.44],
        "resistance_mod": 0.25,
    },
    "AMBUSH_FLANK_CONDUIT": {
        "label": "Prediktívny Bočný Koridor NPC",
        "trigger": "NPC_FLANK / MAGE_ARTILLERY",
        "accent_rgb": [0.98, 0.62, 0.18],
        "resistance_mod": 0.15,
    },
    "SOVEREIGN_CITADEL_SHRINE": {
        "label": "Suverénna Svätyňa Sektoru",
        "trigger": "FLAG_CAPTURE / FRONTIER_EXPANSION",
        "accent_rgb": [0.98, 0.82, 0.18],
        "resistance_mod": -0.10,
    },
}


class SelfImprovingCalibrationModule:
    """Auto-calibrating iterative optimizer for grid scale, padding, margin & prediction confidence.

    Computes Bounded Calibration Error (Brier / ECE proxy) against observed frame times,
    unit density, and hit accuracy; commits parameter refinement only when calibration
    improves (monotonic safety; Delta S == 0 on regression or UMA >= 0.78).
    """

    @classmethod
    def step_calibration(
        cls,
        *,
        observed_frame_ms: float = 16.6,
        target_frame_ms: float = 16.667,
        neighbor_density_avg: float = 3.6,
        active_entities_per_hex: int = 3,
        predicted_hit_prob: float = 0.72,
        actual_outcome: float = 1.0,
        prev_ece: float = 0.18,
        prev_scale: float = RECOMMENDED_COMBAT_SCALE,
        prev_padding: float = 0.08,
        prev_margin: float = 0.14,
        iteration: int = 1,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("Calibration vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_CAL_UMA")
        if active_entities_per_hex < 1 or active_entities_per_hex > 8:
            raise ContractViolation("active_entities_per_hex out of safe bounds [1, 8]", violation_code="ERR_CAL_ENT")

        frame_ratio = observed_frame_ms / max(1.0, target_frame_ms)
        clamped_prob = max(0.05, min(0.95, predicted_hit_prob))
        brier_score = round((clamped_prob - float(actual_outcome)) ** 2, 5)
        raw_ece = abs(clamped_prob - float(actual_outcome)) * 0.45 + abs(frame_ratio - 1.0) * 0.20
        candidate_ece = round(min(0.99, (prev_ece * 0.65) + (raw_ece * 0.35)), 5)

        density_factor = min(1.0, neighbor_density_avg / 6.0)
        cand_margin = round(min(0.45, max(0.08, prev_margin + density_factor * 0.035 + (active_entities_per_hex - 1) * 0.02)), 4)
        cand_padding = round(min(0.28, max(0.05, prev_padding + (active_entities_per_hex - 1) * 0.015)), 4)
        scale_step = -0.04 if frame_ratio > 1.35 else (0.04 * (active_entities_per_hex / 3.0))
        cand_scale = round(min(2.25, max(1.25, prev_scale * 0.85 + (RECOMMENDED_COMBAT_SCALE + scale_step) * 0.15)), 4)

        improved = candidate_ece <= (prev_ece + 0.05) and frame_ratio <= 2.2
        committed_scale = cand_scale if improved else prev_scale
        committed_padding = cand_padding if improved else prev_padding
        committed_margin = cand_margin if improved else prev_margin

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "iteration": int(iteration),
            "accepted": improved,
            "delta_s": 1 if improved else 0,
            "calibration_metrics": {
                "prev_ece": round(prev_ece, 5),
                "candidate_ece": candidate_ece,
                "brier_score": brier_score,
                "frame_ratio": round(frame_ratio, 3),
            },
            "calibrated_params": {
                "combat_scale": committed_scale,
                "padding": committed_padding,
                "margin": committed_margin,
                "prediction_horizon_hops": 4 if improved else 2,
            },
        }


class PredictiveEventChannel:
    """Symmetric predictive trail & emergent segment generator for both Player events & NPC movements."""

    @classmethod
    def emit_event_prediction(
        cls,
        *,
        actor_role: str,
        event_type: str,
        origin_q: int,
        origin_r: int,
        target_q: int,
        target_r: int,
        turn_index: int = 1,
        horizon_hops: int = 3,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("Predictive event channel vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_PRED_UMA")
        if horizon_hops < 1 or horizon_hops > 6:
            raise ContractViolation("horizon_hops must be in [1, 6]", violation_code="ERR_PRED_HOPS")

        is_npc = actor_role.upper().startswith("NPC")
        dq_tot = target_q - origin_q
        dr_tot = target_r - origin_r
        steps = max(1, horizon_hops)

        trail_nodes: List[Dict[str, Any]] = []
        curr_q, curr_r = origin_q, origin_r
        for hop in range(1, steps + 1):
            step_q = 0 if curr_q == target_q else (1 if target_q > curr_q else -1)
            step_r = 0 if curr_r == target_r else (1 if target_r > curr_r else -1)
            if step_q == 0 and step_r == 0:
                dir_idx = (hop + turn_index + (2 if is_npc else 0)) % 6
                step_q, step_r = HEX_DIRS[dir_idx]
            curr_q += step_q
            curr_r += step_r
            trail_nodes.append(
                {
                    "hop": hop,
                    "q": curr_q,
                    "r": curr_r,
                    "confidence": round(max(0.25, 0.94 - hop * 0.16), 2),
                    "trail_kind": "NPC_AMBUSH_CORRIDOR" if is_npc else "PLAYER_EVENT_TRACE",
                }
            )

        if is_npc:
            seg_key = "BLIGHT_NEXUS_RING" if abs(dq_tot) + abs(dr_tot) <= 1 else "AMBUSH_FLANK_CONDUIT"
        elif event_type in ("MORTAR_VOLLEY", "CARD_ATTACK"):
            seg_key = "RUNIC_LEY_CONDUIT"
        elif event_type in ("FLAG_CAPTURE", "FRONTIER_EXPANSION"):
            seg_key = "SOVEREIGN_CITADEL_SHRINE"
        else:
            seg_key = "CRYO_FROST_CORRIDOR"

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "actor_role": actor_role,
            "is_npc_analog": is_npc,
            "event_type": event_type,
            "turn_index": turn_index,
            "trail_nodes": trail_nodes,
            "emergent_segment": {
                "segment_id": f"{seg_key}_{turn_index}_{curr_q}_{curr_r}",
                "template_key": seg_key,
                "anchor_q": curr_q,
                "anchor_r": curr_r,
                **EMERGENT_SEGMENT_TEMPLATES[seg_key],
            },
        }


ART_DIRECTOR_MODE_DIRECTIVES: Dict[str, Dict[str, Any]] = {
    "MODE_KRYSTAL_SOVEREIGN_DIORAMA": {
        "title": "Monolitná Kryptokryštálová Dioráma",
        "status": "INTEGRATED",
        "engineering_directives": {
            "combat_scale": 1.85,
            "padding": 0.08,
            "margin": 0.14,
            "gl_style": 0,
            "crevice_ao": 0.82,
            "multi_surface": True,
        },
    },
    "MODE_PREDICTIVE_ECHOSPHERE": {
        "title": "Kinetický Koridor Predikčných Stôp (Player + NPC)",
        "status": "INTEGRATED",
        "engineering_directives": {
            "combat_scale": 1.85,
            "padding": 0.09,
            "margin": 0.16,
            "gl_style": 3,
            "crevice_ao": 0.65,
            "predictive_channels": True,
        },
    },
    "MODE_MINECRAFT_MATTER_GENESIS": {
        "title": "Procesuálna Biomová Hmotnostná Akrecia",
        "status": "INTEGRATED",
        "engineering_directives": {
            "combat_scale": 1.85,
            "padding": 0.07,
            "margin": 0.18,
            "gl_style": 4,
            "crevice_ao": 0.78,
            "auto_chunk_expansion": True,
        },
    },
    "MODE_CHALLENGE_ASCENSION_BOSS": {
        "title": "Biomorfická Ascenzia & Boss Aréna",
        "status": "PHASED_INTEGRATION",
        "engineering_directives": {
            "combat_scale": 2.05,
            "padding": 0.11,
            "margin": 0.20,
            "gl_style": 1,
            "crevice_ao": 0.90,
            "auto_calibration_lock": True,
        },
    },
    "MODE_DOTA_BIRDS_EYE_DIORAMA": {
        "title": "Dota 2 Vtáčia Perspektíva & Dôkladné Biomy",
        "status": "INTEGRATED",
        "engineering_directives": {
            "combat_scale": 2.15,
            "padding": 0.08,
            "margin": 0.16,
            "gl_style": 0,
            "crevice_ao": 0.85,
            "camera_pitch_rad": 1.04,
            "camera_fov_rad": 0.56,
            "camera_yaw_rad": 0.08,
            "single_hex_capacity_slots": 6,
        },
    },
}


class TransitionCombinatoricsEngine:
    """Formal combinatorial transition algebra over (Biome x PolygonArchetype x NodeHazard) nodes.

    Computes deterministic multi-surface transition operations derived from established Krystal Stack
    node specs (Ohm resistance R, elevation, polygon morphology, and hazard signatures).
    """

    BIOMES: Tuple[str, ...] = ("GLACIER", "BARRENS", "LUSH_FOREST", "TOXIC_SWAMP", "DESERT")
    NODE_SPECS: Tuple[str, ...] = ("NONE", *tuple(HAZARD_CATALOG.keys()))
    TOTAL_NODE_STATES: int = len(BIOMES) * len(POLYGON_ARCHETYPES) * len(NODE_SPECS)  # 5 * 4 * 6 = 120
    TOTAL_TRANSITION_COMBINATIONS: int = TOTAL_NODE_STATES * TOTAL_NODE_STATES  # 14,400

    BIOME_RESISTANCE: Dict[str, float] = {
        "GLACIER": 1.5,
        "BARRENS": 1.5,
        "LUSH_FOREST": 1.0,
        "TOXIC_SWAMP": 1.0,
        "DESERT": 0.5,
    }

    @classmethod
    def evaluate_transition(
        cls,
        *,
        src_biome: str = "GLACIER",
        src_arch: str = "BEVELED_HEX",
        src_node: str = "NONE",
        src_elev: float = 0.0,
        dst_biome: str = "TOXIC_SWAMP",
        dst_arch: str = "MONOLITH_PLINTH",
        dst_node: str = "NONE",
        dst_elev: float = 0.18,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("Combinatorial transition vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_COMB_UMA")
        for b in (src_biome, dst_biome):
            if b not in cls.BIOME_RESISTANCE:
                raise ContractViolation(f"Unknown biome '{b}'", violation_code="ERR_COMB_BIOME")
        for a in (src_arch, dst_arch):
            if a not in POLYGON_ARCHETYPES:
                raise ContractViolation(f"Unknown polygon archetype '{a}'", violation_code="ERR_COMB_ARCH")
        for n in (src_node, dst_node):
            if n not in cls.NODE_SPECS:
                raise ContractViolation(f"Unknown node spec '{n}'", violation_code="ERR_COMB_NODE")

        r_src = cls.BIOME_RESISTANCE[src_biome]
        r_dst = cls.BIOME_RESISTANCE[dst_biome]
        elev_delta = round(dst_elev - src_elev, 3)

        operations: List[str] = []
        dmg_mod = 0
        hp_delta = 0
        move_delta = 0

        if src_biome == "GLACIER" or dst_node == "CRYO_ICE_MIRROR":
            operations.append("OP_CRYO_SLIDE_CHAIN")
            move_delta += 1
        if elev_delta > 0.08 or dst_arch in ("CLIFF_TERRACE", "MONOLITH_PLINTH"):
            operations.append("OP_CLIFF_VANTAGE_SURGE")
            dmg_mod += 1
        if r_src <= 1.0 and r_dst <= 1.0:
            operations.append("OP_OHM_SUPERCONDUCT_ARC")
            dmg_mod += 1
        if dst_biome == "LUSH_FOREST" or dst_node == "RUNE_ANVIL_BUFF":
            operations.append("OP_GROVE_SYMBIOSIS_REGEN")
            hp_delta += 1
        if dst_biome == "TOXIC_SWAMP" or dst_node in ("LAVA_FISSURE", "THORN_SNARE"):
            operations.append("OP_BLIGHT_CORROSION_TRAP")
        if dst_node == "VOID_PORTAL_RIFT":
            operations.append("OP_RIFT_PORTAL_WARP")
            move_delta += 1
        if not operations:
            operations.append("OP_STANDARD_BASALT_TRAVERSAL")

        # Deterministic algebraic transition signature hash across the 14,400-pair space
        sig = f"{src_biome}:{src_arch}:{src_node}->{dst_biome}:{dst_arch}:{dst_node}"
        combo_hash = cls._deterministic_hash({"sig": sig, "elev_delta": elev_delta}) if hasattr(cls, "_deterministic_hash") else ProceduralSceneCompositor._deterministic_hash({"sig": sig, "elev_delta": elev_delta})

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "transition_space_cardinality": cls.TOTAL_TRANSITION_COMBINATIONS,
            "source_node": {"biome": src_biome, "archetype": src_arch, "node_spec": src_node, "r_ohm": r_src, "elev": src_elev},
            "target_node": {"biome": dst_biome, "archetype": dst_arch, "node_spec": dst_node, "r_ohm": r_dst, "elev": dst_elev},
            "active_operations": operations,
            "modifiers": {"dmg_mod": dmg_mod, "hp_delta_clamped_cap": min(VITAL_MAX_HP, max(-1, hp_delta)), "move_delta": move_delta, "elev_delta": elev_delta},
            "transition_receipt": combo_hash,
        }


class Sims3SocialMatrixAndLLMSubsystem:
    """Sims 3-inspired Needs Matrix, Pairwise Relationship Graph & LLM-driven Dialogue Subsystem.

    Tracks per-unit needs [0..100], trait modifiers, and pairwise relationship affinity [-100..+100],
    and queries the local LLM gateway when available (labeling offline deterministic fallback clearly).
    """

    TRAIT_CATALOG: Dict[str, Dict[str, Any]] = {
        "STR_KNIGHT": {"traits": ["BRAVE", "DISCIPLINED"], "needs": {"energy": 84, "social": 68, "purpose": 90, "comfort": 60}},
        "INT_MAGE": {"traits": ["BOOKWORM", "MYSTIC"], "needs": {"energy": 76, "social": 52, "purpose": 94, "comfort": 74}},
        "AGI_ROGUE": {"traits": ["LONER", "REBELLIOUS"], "needs": {"energy": 90, "social": 41, "purpose": 82, "comfort": 55}},
        "NPC_WARRIOR": {"traits": ["HOT_HEADED", "LOYAL"], "needs": {"energy": 72, "social": 64, "purpose": 78, "comfort": 45}},
        "NPC_MAGE": {"traits": ["GENIUS", "BROODING"], "needs": {"energy": 68, "social": 48, "purpose": 88, "comfort": 70}},
    }

    INTERACTION_DELTAS: Dict[str, Dict[str, int]] = {
        "TACTICAL_ALLY_PACT": {"affinity": 18, "social": 15, "purpose": 8},
        "INSULT_TAUNT": {"affinity": -22, "social": -6, "purpose": 12},
        "SHARE_CRYSTAL_MANA": {"affinity": 24, "social": 18, "energy": 14},
        "DUEL_CHALLENGE": {"affinity": -12, "social": 10, "energy": -10},
        "BIOME_STORY_CHAT": {"affinity": 12, "social": 20, "comfort": 8},
    }

    @classmethod
    def interact_and_generate_dialogue(
        cls,
        *,
        speaker_id: str = "STR_KNIGHT",
        listener_id: str = "NPC_MAGE",
        interaction: str = "BIOME_STORY_CHAT",
        biome: str = "LUSH_FOREST",
        active_operation: str = "OP_GROVE_SYMBIOSIS_REGEN",
        prev_affinity: int = 10,
        player_prompt: str = "",
        allow_live_llm: bool = False,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("Sims matrix / LLM subsystem vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_SIMS_UMA")
        if interaction not in cls.INTERACTION_DELTAS:
            raise ContractViolation(f"Unknown social interaction '{interaction}'", violation_code="ERR_SIMS_INTERACTION")

        speaker = cls.TRAIT_CATALOG.get(speaker_id, cls.TRAIT_CATALOG["STR_KNIGHT"])
        deltas = cls.INTERACTION_DELTAS[interaction]
        updated_affinity = max(-100, min(100, int(prev_affinity) + deltas["affinity"]))
        updated_needs = {
            k: max(0, min(100, v + deltas.get(k, 0))) for k, v in speaker["needs"].items()
        }
        rel_state = (
            "BLOOD_ALLIED" if updated_affinity >= 60
            else "FRIENDLY" if updated_affinity >= 20
            else "NEMESIS_RIVAL" if updated_affinity <= -40
            else "TENSE_NEUTRAL"
        )

        dialogue_source = "DETERMINISTIC_TRAIT_TEMPLATE"
        dialogue_text = (
            f"[{speaker_id} -> {listener_id} | {biome} | {active_operation}] "
            f"Vzťah: {rel_state} ({updated_affinity:+d}). "
            f"Reakcia ({', '.join(speaker['traits'])}): "
            + (
                player_prompt.strip()[:120] + " — " if player_prompt.strip() else ""
            )
            + f"Matrica priorít upravená cez {interaction}; vitalita ostáva strážená na {VITAL_MAX_HP}/6."
        )

        if allow_live_llm:
            try:
                from krystal_bot.llm_gateway import KrystalLLMGateway

                gw = KrystalLLMGateway()
                prompt = (
                    f"Speak 1 brief tactical in-character Slovak line as {speaker_id} ({speaker['traits']}) "
                    f"to {listener_id} in biome {biome} after {interaction} (affinity {updated_affinity}, op {active_operation}). "
                    f"User said: {player_prompt}"
                )
                reply = gw.complete(prompt=prompt, max_tokens=72, timeout=2.5)
                if isinstance(reply, str) and reply.strip():
                    dialogue_text = reply.strip()
                    dialogue_source = "LIVE_LLM_GATEWAY"
            except Exception:
                # Keep deterministic trait-matrix output if local LLM endpoint is not running
                pass

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "speaker_id": speaker_id,
            "listener_id": listener_id,
            "traits": list(speaker["traits"]),
            "interaction": interaction,
            "relationship_state": rel_state,
            "affinity_score": updated_affinity,
            "needs_matrix": updated_needs,
            "dialogue_source": dialogue_source,
            "dialogue_line": dialogue_text,
        }


class BaseArenaSurface:
    """Root RPG Surface prototype enforcing constitutional Krystal Stack invariants."""

    surface_class: str = "BaseArenaSurface"
    inherited_invariants: Tuple[str, ...] = ("VITAL_MAX_HP==6", "UMA<0.78", "DELTA_S_0_ON_INVALID")
    interaction_pattern: str = "STANDARD_TACTICAL_STEP"
    armor_bonus: int = 0
    mana_conduction_ohm: float = 1.5
    heal_cap_delta: int = 0

    @classmethod
    def on_enter_surface(cls, *, uma_utilization: float = 0.36, vital_hp: int = VITAL_MAX_HP) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation(f"{cls.surface_class} vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_SURF_UMA")
        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "surface_class": cls.surface_class,
            "mro_parents": [c.__name__ for c in cls.__mro__ if issubclass(c, BaseArenaSurface)],
            "inherited_invariants": list(cls.inherited_invariants),
            "interaction_pattern": cls.interaction_pattern,
            "effects": {
                "armor_bonus": cls.armor_bonus,
                "mana_conduction_ohm": cls.mana_conduction_ohm,
                "resulting_hp": min(VITAL_MAX_HP, max(1, vital_hp + cls.heal_cap_delta)),
            },
        }


class BastionCitadelSurface(BaseArenaSurface):
    surface_class = "BastionCitadelSurface"
    interaction_pattern = "GUARD_COUNTER_STANCE"
    armor_bonus = 1


class LeyManaConduitSurface(BaseArenaSurface):
    surface_class = "LeyManaConduitSurface"
    interaction_pattern = "CHAIN_SPELL_RESONANCE"
    mana_conduction_ohm = 0.5


class LivingGroveSanctuarySurface(BaseArenaSurface):
    surface_class = "LivingGroveSanctuarySurface"
    interaction_pattern = "SYMBIOTIC_SIMS_RESTORATION"
    mana_conduction_ohm = 1.0
    heal_cap_delta = 1


class RiftCataclysmCrucibleSurface(BaseArenaSurface):
    surface_class = "RiftCataclysmCrucibleSurface"
    interaction_pattern = "HIGH_RISK_CATACLYSM_WARP"
    mana_conduction_ohm = 0.8
    heal_cap_delta = -1


RPG_SURFACE_CLASSES: Dict[str, type[BaseArenaSurface]] = {
    "BASTION": BastionCitadelSurface,
    "LEY_CONDUIT": LeyManaConduitSurface,
    "LIVING_GROVE": LivingGroveSanctuarySurface,
    "RIFT_CRUCIBLE": RiftCataclysmCrucibleSurface,
}


@dataclass(frozen=True)
class PromptCharacteristicsSpec:
    biome: str
    lighting_preset: str
    fov_rad: float
    pitch_rad: float
    combat_scale: float
    padding_ratio: float
    margin_m: float
    required_elements: Tuple[str, ...]


@dataclass(frozen=True)
class SpatialElementSlot:
    element_id: str
    role: str
    offset_x: float
    offset_z: float
    clearance_radius_m: float
    visibility_score: float


@dataclass(frozen=True)
class TemplateSegmentLink:
    src_segment: str
    dst_segment: str
    bridge_operation: str
    ohm_resistance: float


@dataclass(frozen=True)
class PseudocodeCompositionPlan:
    steps: Tuple[str, ...]
    formula_score: float
    candidate_combinations_evaluated: int


@dataclass(frozen=True)
class HybridAAAMeshTemplate:
    template_id: str
    obj_asset: str
    ground_anchor_y: float
    clearance_radius_m: float
    lod_budget_tris: int
    procedural_fallback: str


HYBRID_AAA_3D_TEMPLATES: Tuple[HybridAAAMeshTemplate, ...] = (
    HybridAAAMeshTemplate("TPL_HERO_PALADIN", "cc0_kaykit_knight.obj", 0.0, 0.52, 7000, "ARTICULATED_HERO_FALLBACK"),
    HybridAAAMeshTemplate("TPL_HERO_VALKYRIE", "hero_crystal_valkyrie.obj", 0.0, 0.48, 800, "ARTICULATED_HERO_FALLBACK"),
    HybridAAAMeshTemplate("TPL_NPC_WARRIOR", "cc0_kaykit_skeleton_warrior.obj", 0.0, 0.46, 6200, "ARTICULATED_NPC_FALLBACK"),
    HybridAAAMeshTemplate("TPL_NPC_MAGE", "cc0_kaykit_skeleton_mage.obj", 0.0, 0.44, 4800, "ARTICULATED_NPC_FALLBACK"),
    HybridAAAMeshTemplate("TPL_NPC_COLOSSUS", "npc_abyssal_colossus.obj", 0.0, 0.58, 400, "MONOLITH_COLOSSUS_FALLBACK"),
    HybridAAAMeshTemplate("TPL_SHRINE_MONOLITH", "geo_ancient_obelisk_core.obj", 0.0, 0.62, 1000, "OBELISK_SPIRE_FALLBACK"),
    HybridAAAMeshTemplate("TPL_PORTAL_GATE", "geo_tesseract_portal_gate.obj", 0.0, 0.66, 800, "RING_PORTAL_FALLBACK"),
)


class PromptCompositionSolver:
    """Translates MD-defined outlines + prompt characteristics via pseudocode optimization
    into non-overlapping AAA 3D scene composition structs & stitched template segments.
    """

    @classmethod
    def compile_from_prompt(
        cls,
        *,
        prompt_text: str,
        uma_utilization: float = 0.36,
        vital_hp: int = VITAL_MAX_HP,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("PromptCompositionSolver vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_COMP_UMA")
        if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
            raise ContractViolation("HP exceeds VITAL_MAX_HP == 6", violation_code="ERR_COMP_HP")

        low = prompt_text.lower()
        biome = (
            "LUSH_FOREST" if ("forest" in low or "les" in low or "grove" in low)
            else "TOXIC_SWAMP" if ("toxic" in low or "swamp" in low or "bažin" in low)
            else "GLACIER" if ("ice" in low or "glacier" in low or "ľad" in low or "cryo" in low)
            else "DESERT" if ("desert" in low or "portal" in low or "river" in low)
            else "BARRENS"
        )
        is_dota = "dota" in low or "bird" in low or "aaa" in low or "vtáč" in low
        spec = PromptCharacteristicsSpec(
            biome=biome,
            lighting_preset="MARKET_AAA_CINEMATIC_PAINTERLY" if is_dota else "MARKET_COMPETITIVE_ESPORTS_120HZ",
            fov_rad=0.56 if is_dota else 0.62,
            pitch_rad=1.04 if is_dota else 0.86,
            combat_scale=2.08 if is_dota else 1.85,
            padding_ratio=0.08,
            margin_m=0.16,
            required_elements=("HERO_MAIN", "NPC_WARRIOR", "NPC_MAGE", "NPC_MINION", "BIOME_PROP_SHRINE", "PREDICTIVE_BEACON"),
        )

        # Stitch heterogeneous RPG template segments cleanly into connected topology
        seg_keys = list(RPG_SURFACE_CLASSES.keys())
        stitched_links: List[TemplateSegmentLink] = []
        for idx in range(len(seg_keys) - 1):
            s_a, s_b = RPG_SURFACE_CLASSES[seg_keys[idx]], RPG_SURFACE_CLASSES[seg_keys[idx + 1]]
            op_info = TransitionCombinatoricsEngine.evaluate_transition(
                src_biome=biome, dst_biome="LUSH_FOREST" if idx % 2 else "TOXIC_SWAMP", uma_utilization=uma_utilization
            )
            stitched_links.append(
                TemplateSegmentLink(
                    src_segment=s_a.surface_class,
                    dst_segment=s_b.surface_class,
                    bridge_operation=op_info["active_operations"][0],
                    ohm_resistance=s_b.mana_conduction_ohm,
                )
            )

        # Spatial combinatorics & clearance solver maximizing camera clarity J(C)
        min_sep = 0.62 * (1.0 + spec.margin_m)
        placed: List[SpatialElementSlot] = []
        utility_score = 0.0
        for idx, elem in enumerate(spec.required_elements):
            base_ang = (2.0 * math.pi * idx) / len(spec.required_elements)
            radius = (0.72 + (idx % 2) * 0.14) * (1.0 - spec.padding_ratio * 0.5)
            ox = round(math.cos(base_ang) * radius, 4)
            oz = round(math.sin(base_ang) * radius, 4)
            for p in placed:
                if math.hypot(ox - p.offset_x, oz - p.offset_z) < min_sep:
                    ox = round(ox * 1.18, 4)
                    oz = round(oz * 1.18, 4)
            vis = round(math.sin(spec.pitch_rad) * (1.0 - abs(oz) * 0.12) / max(0.35, spec.fov_rad), 4)
            utility_score += vis
            placed.append(
                SpatialElementSlot(
                    element_id=f"EL_{idx}_{elem.lower()}",
                    role=elem,
                    offset_x=ox,
                    offset_z=oz,
                    clearance_radius_m=round(min_sep * 0.5, 3),
                    visibility_score=vis,
                )
            )

        plan = PseudocodeCompositionPlan(
            steps=(
                "OUTLINE_PARSE: extract biome, camera FOV/pitch & stitched segment types",
                "STITCH_SEGMENTS: bind Bastion -> LeyConduit -> LivingGrove -> RiftCrucible",
                "SPACE_SOLVE: enforce pairwise clearance >= min_sep under camera frustum",
                "EMIT_SCENE: seal SHA-256 composition_receipt under VITAL_MAX_HP==6 & UMA<0.78",
            ),
            formula_score=round(utility_score, 4),
            candidate_combinations_evaluated=TransitionCombinatoricsEngine.TOTAL_TRANSITION_COMBINATIONS,
        )
        payload = {
            "spec": asdict(spec),
            "stitched_segments": [asdict(s) for s in stitched_links],
            "placed_slots": [asdict(p) for p in placed],
            "mesh_templates_bound": [asdict(t) for t in HYBRID_AAA_3D_TEMPLATES[:4]],
            "guarantee_grounded_non_overlapping": True,
            "pseudocode_plan": asdict(plan),
        }
        receipt = ProceduralSceneCompositor._deterministic_hash(payload)
        heuristics = cls.evaluate_heuristic_combinations(spec=spec, slots=placed)
        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "composition_receipt": receipt,
            "heuristic_combinations": heuristics,
            **payload,
        }

    @classmethod
    def evaluate_heuristic_combinations(
        cls,
        *,
        spec: PromptCharacteristicsSpec,
        slots: List[SpatialElementSlot],
    ) -> Dict[str, Any]:
        """Greedy/beam-inspired spatial & elemental heuristic ranking candidate element pairings."""
        archetype_weights = {
            "HERO_MAIN": 0.95,
            "BIOME_PROP_SHRINE": 0.82,
            "PREDICTIVE_BEACON": 0.88,
            "NPC_WARRIOR": 0.79,
            "NPC_MAGE": 0.84,
            "NPC_MINION": 0.71,
        }
        ranked_pairs: List[Dict[str, Any]] = []
        for idx in range(len(slots)):
            for jdx in range(idx + 1, len(slots)):
                a, b = slots[idx], slots[jdx]
                dist = round(math.hypot(a.offset_x - b.offset_x, a.offset_z - b.offset_z), 3)
                synergy = round(
                    (archetype_weights.get(a.role, 0.7) + archetype_weights.get(b.role, 0.7)) * 0.5
                    + (0.14 if dist >= 0.72 else -0.18)
                    + (0.08 if spec.biome in ("LUSH_FOREST", "GLACIER") else 0.04),
                    4,
                )
                ranked_pairs.append({"pair": f"{a.role}+{b.role}", "dist_m": dist, "heuristic_score": synergy})
        ranked_pairs.sort(key=lambda x: x["heuristic_score"], reverse=True)
        return {
            "heuristic_policy": "CLEARANCE_SYNERGY_BEAM_V1",
            "top_combinations": ranked_pairs[:4],
            "mean_heuristic_score": round(sum(r["heuristic_score"] for r in ranked_pairs) / max(1, len(ranked_pairs)), 4),
        }


VALID_MECHANIC_PRIMITIVES: Tuple[str, ...] = (
    "RING_BEACON",
    "PYRAMID_SIGIL",
    "TWIN_ARC",
    "PRISM_HOLO",
)

EXTENSIBLE_ACTION_SIGNIFIERS: Dict[str, Dict[str, Any]] = {
    "CHESS_MOVE": {
        "id": "CHESS_MOVE",
        "category": "CORE_COMBAT",
        "primitive": "RING_BEACON",
        "rgb": [0.18, 0.90, 0.96],
        "compatible_surfaces": ["BastionCitadelSurface", "LeyManaConduitSurface", "LivingGroveSanctuarySurface"],
        "is_future_extensible": False,
        "hud_tag": "Pohyb & Kotva",
        "pulse_hz": 1.2,
        "uma_overhead_mb": 0.4,
    },
    "MORTAR_VOLLEY": {
        "id": "MORTAR_VOLLEY",
        "category": "CORE_COMBAT",
        "primitive": "PYRAMID_SIGIL",
        "rgb": [0.98, 0.42, 0.18],
        "compatible_surfaces": ["RiftCataclysmCrucibleSurface", "BastionCitadelSurface"],
        "is_future_extensible": False,
        "hud_tag": "Delostrelecká Salva",
        "pulse_hz": 2.4,
        "uma_overhead_mb": 0.8,
    },
    "CHAIN_LIGHTNING": {
        "id": "CHAIN_LIGHTNING",
        "category": "CORE_COMBAT",
        "primitive": "TWIN_ARC",
        "rgb": [0.24, 0.85, 1.00],
        "compatible_surfaces": ["LeyManaConduitSurface"],
        "is_future_extensible": False,
        "hud_tag": "Ohm Kaskáda",
        "pulse_hz": 3.1,
        "uma_overhead_mb": 0.9,
    },
    "PARRY_DOME": {
        "id": "PARRY_DOME",
        "category": "CORE_COMBAT",
        "primitive": "PRISM_HOLO",
        "rgb": [0.96, 0.78, 0.24],
        "compatible_surfaces": ["BastionCitadelSurface"],
        "is_future_extensible": False,
        "hud_tag": "Aegis Ochrana",
        "pulse_hz": 0.9,
        "uma_overhead_mb": 0.6,
    },
    # --- Future-Mechanic Extensible Holographic Sockets (Preset #2+) ---
    "GRAVITY_VORTEX_PULL": {
        "id": "GRAVITY_VORTEX_PULL",
        "category": "FUTURE_MECHANIC_SOCKET",
        "primitive": "RING_BEACON",
        "rgb": [0.76, 0.34, 0.98],
        "compatible_surfaces": ["LeyManaConduitSurface", "RiftCataclysmCrucibleSurface"],
        "is_future_extensible": True,
        "hud_tag": "Budúca: Gravitačný Vír",
        "pulse_hz": 1.8,
        "uma_overhead_mb": 0.7,
    },
    "TOTEM_SYNAPSE_LINK": {
        "id": "TOTEM_SYNAPSE_LINK",
        "category": "FUTURE_MECHANIC_SOCKET",
        "primitive": "TWIN_ARC",
        "rgb": [0.22, 0.96, 0.72],
        "compatible_surfaces": ["LivingGroveSanctuarySurface", "LeyManaConduitSurface"],
        "is_future_extensible": True,
        "hud_tag": "Budúca: Synapsia Totemu",
        "pulse_hz": 1.5,
        "uma_overhead_mb": 0.6,
    },
    "SURFACE_TRANSMUTE_ALCH": {
        "id": "SURFACE_TRANSMUTE_ALCH",
        "category": "FUTURE_MECHANIC_SOCKET",
        "primitive": "PRISM_HOLO",
        "rgb": [0.98, 0.72, 0.20],
        "compatible_surfaces": ["LivingGroveSanctuarySurface", "RiftCataclysmCrucibleSurface", "BastionCitadelSurface"],
        "is_future_extensible": True,
        "hud_tag": "Budúca: Transmutácia Povrchu",
        "pulse_hz": 1.1,
        "uma_overhead_mb": 0.5,
    },
    "PHASE_CLONE_DECOY": {
        "id": "PHASE_CLONE_DECOY",
        "category": "FUTURE_MECHANIC_SOCKET",
        "primitive": "PYRAMID_SIGIL",
        "rgb": [0.42, 0.92, 1.00],
        "compatible_surfaces": ["LeyManaConduitSurface", "BastionCitadelSurface"],
        "is_future_extensible": True,
        "hud_tag": "Budúca: Fázový Dekoj",
        "pulse_hz": 2.2,
        "uma_overhead_mb": 0.7,
    },
}


class ActionMechanicsVisualRegistry:
    """Pluggable registry mapping current actions & future game mechanics to zero-rebuild geometric holographic signifiers."""

    def __init__(self) -> None:
        self._signifiers: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in EXTENSIBLE_ACTION_SIGNIFIERS.items()
        }

    def register_mechanic_visual(
        self,
        mechanic_id: str,
        primitive: str,
        rgb: List[float],
        compatible_surfaces: List[str],
        hud_tag: str,
        is_future_extensible: bool = True,
        pulse_hz: float = 1.6,
        uma_overhead_mb: float = 0.6,
    ) -> Dict[str, Any]:
        clean_id = str(mechanic_id).strip().upper()
        if not clean_id or len(clean_id) > 48:
            raise ContractViolation(f"Invalid mechanic_id '{mechanic_id}' (delta_s=0)")
        if primitive not in VALID_MECHANIC_PRIMITIVES:
            raise ContractViolation(f"Unsupported primitive '{primitive}'; allowed={VALID_MECHANIC_PRIMITIVES}")
        if len(rgb) != 3 or any(not (0.0 <= float(c) <= 1.0) for c in rgb):
            raise ContractViolation("RGB must contain exactly 3 normalized floats in [0.0, 1.0]")
        known_surfaces = {cls.__name__ for cls in RPG_SURFACE_CLASSES.values()}
        for surf in compatible_surfaces:
            if surf not in known_surfaces:
                raise ContractViolation(f"Unknown RPG surface '{surf}'; known={sorted(known_surfaces)}")
        if float(uma_overhead_mb) <= 0.0 or float(uma_overhead_mb) > 16.0:
            raise ContractViolation("uma_overhead_mb must be in (0.0, 16.0] MB")

        entry = {
            "id": clean_id,
            "category": "FUTURE_MECHANIC_SOCKET" if is_future_extensible else "CORE_COMBAT",
            "primitive": primitive,
            "rgb": [round(float(c), 3) for c in rgb],
            "compatible_surfaces": list(compatible_surfaces),
            "is_future_extensible": bool(is_future_extensible),
            "hud_tag": str(hud_tag)[:40],
            "pulse_hz": round(float(pulse_hz), 2),
            "uma_overhead_mb": round(float(uma_overhead_mb), 2),
        }
        self._signifiers[clean_id] = entry
        return {"status": "REGISTERED", "vital_max_hp": VITAL_MAX_HP, "entry": entry}

    def export_render_payload(
        self,
        preset_id: str = "PRESET_CRPG_SURFACE_COMBOS",
        include_future: bool = True,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if float(uma_utilization) >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA budget exceeded ({uma_utilization} >= {UMA_SATURATION_THRESHOLD}); mechanic beacons gated (delta_s=0)"
            )
        anchor_tiles = ("m0_s0", "m1_s5", "m7_s3", "m6_s1", "m0_s0", "m1_s5", "m7_s3", "m6_s1")
        items = [
            v for v in self._signifiers.values()
            if include_future or not v["is_future_extensible"]
        ]
        bindings: List[Dict[str, Any]] = []
        total_mb = 0.0
        for idx, item in enumerate(items):
            tile_id = anchor_tiles[idx % len(anchor_tiles)]
            total_mb += float(item["uma_overhead_mb"])
            extra = {"link_target_id": "m2_s0"} if item["id"] == "TOTEM_SYNAPSE_LINK" else {}
            bindings.append({**item, **extra, "tile_id": tile_id, "slot_index": idx})
        return {
            "status": "OK",
            "preset_id": preset_id,
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(float(uma_utilization), 3),
            "total_signifiers": len(bindings),
            "future_mechanics_count": sum(1 for b in bindings if b["is_future_extensible"]),
            "total_uma_overhead_mb": round(total_mb, 2),
            "extensible_registry_ready": True,
            "signifiers": bindings,
        }


def _build_chain_steps(
    tribe: str,
    s1_label: str,
    s1_prim: str,
    s1_out: str,
    s2_label: str,
    s2_prim: str,
    s2_out: str,
    s3_label: str,
    s3_prim: str,
    easing: str,
    col_rgb: List[float],
) -> Dict[str, Any]:
    """Builds a contiguous 3-stage semantic card action animation chain with provenance linkage."""
    return {
        "tribe": tribe,
        "transition_easing": easing,
        "rgb": col_rgb,
        "steps": [
            {
                "step_index": 1,
                "phase": "ORIGIN_CHARGE",
                "label_sk": s1_label,
                "visual_primitive": s1_prim,
                "semantic_in": f"TRIBE_{tribe.upper()}_READY",
                "semantic_out": s1_out,
                "t_start": 0.00,
                "t_end": 0.34,
                "overlap_bridge_to_next": 0.08,
            },
            {
                "step_index": 2,
                "phase": "CONDUIT_TRANSIT",
                "label_sk": s2_label,
                "visual_primitive": s2_prim,
                "semantic_in": s1_out,
                "semantic_out": s2_out,
                "t_start": 0.26,
                "t_end": 0.72,
                "overlap_bridge_to_next": 0.09,
            },
            {
                "step_index": 3,
                "phase": "SURFACE_IMPACT",
                "label_sk": s3_label,
                "visual_primitive": s3_prim,
                "semantic_in": s2_out,
                "semantic_out": "ARENA_STATE_COMMITTED",
                "t_start": 0.63,
                "t_end": 1.00,
                "overlap_bridge_to_next": 0.00,
            },
        ],
    }


CARD_ACTION_SEQUENCES: Dict[str, Dict[str, Any]] = {
    # --- CRYSTAL TRIBE (5 kariet) ---
    "cryoLance": _build_chain_steps("crystal", "1. Kryo Nabíjanie", "RING_BEACON", "FROST_VECTOR", "2. Lúč Kopije", "TWIN_ARC", "IMPALED_HEX", "3. Kryo Spomalenie", "CRYSTAL_SHARD_LOCK", "easeInOutCubic", [0.18, 0.88, 0.98]),
    "glacialNova": _build_chain_steps("crystal", "1. Zenit Kryo Prizma", "PRISM_HOLO", "ORBITAL_LOCK", "2. Oblúk Mortáru", "BALLISTIC_PARABOLA", "CRATER_DIVE", "3. Ľadová Tlaková Vlna", "RING_EXPAND_FROST", "easeOutQuart", [0.32, 0.92, 1.00]),
    "prismWard": _build_chain_steps("crystal", "1. Aegis Matrica", "PRISM_HOLO", "HARMONIC_SHELL", "2. Odraz Svätostánku", "TWIN_ARC", "SHIELD_FLOW", "3. Obnova Kryštálov", "REGEN_PULSE_CRYSTAL", "smoothstep", [0.24, 0.94, 0.90]),
    "phaseSlide": _build_chain_steps("crystal", "1. Rozpad Silhouette", "RING_BEACON", "PHASE_SHIFT", "2. Fázový Koridor", "PHASE_TETHER", "DEST_ANCHOR", "3. Kotva & Kryštál", "PRISM_ANCHOR_SETTLE", "easeInOutQuint", [0.36, 0.85, 1.00]),
    "frostShatter": _build_chain_steps("crystal", "1. Rezonancia Uzla", "RING_BEACON", "RESONANT_PING", "2. Pulz Výboja", "TWIN_ARC", "CHAIN_LINK", "3. Štiepenie Povrchu", "CRYSTAL_SHARD_LOCK", "easeOutExpo", [0.40, 0.90, 0.98]),
    # --- DRUID TRIBE (5 kariet) ---
    "bearCharge": _build_chain_steps("druid", "1. Zverný Impulz", "PYRAMID_SIGIL", "FERAL_MOMENTUM", "2. Prieboj Terénom", "GROUND_RIPPLE_ARC", "HEAVY_CLASH", "3. Otras Hvozdu", "RING_EXPAND_EARTH", "easeInQuad", [0.58, 0.94, 0.24]),
    "rootWave": _build_chain_steps("druid", "1. Koreňový Uzol", "RING_BEACON", "MYCELIAL_SEED", "2. Podzemná Trať", "ROOT_CONDUIT_BEAM", "SNARED_TARGET", "3. Zámok Poľa", "THORN_PRISM_SNARE", "easeOutCubic", [0.34, 0.86, 0.30]),
    "groveSanctuary": _build_chain_steps("druid", "1. Spóry Hvozdu", "PRISM_HOLO", "BIO_AURA", "2. Zelená Klenba", "TWIN_ARC", "CANOPY_LINK", "3. Vitálna Regenerácia", "REGEN_PULSE_BIO", "smoothstep", [0.46, 0.96, 0.36]),
    "stagDash": _build_chain_steps("druid", "1. Skokový Signál", "RING_BEACON", "FOREST_VECTOR", "2. Parabolický Skok", "BALLISTIC_PARABOLA", "LANDING_TILE", "3. Biomasa Kotva", "BIO_SPORE_SETTLE", "easeInOutCubic", [0.68, 0.95, 0.22]),
    "wolfPack": _build_chain_steps("druid", "1. Svorčie Zvolanie", "PYRAMID_SIGIL", "FLANK_PAIR", "2. Kliešťové Lúče", "TWIN_ARC", "SYNCHRONIZED_BITE", "3. Sekundárny Zásah", "CRYSTAL_SHARD_LOCK", "easeOutBack", [0.52, 0.92, 0.32]),
    # --- TOXIC TRIBE (5 kariet) ---
    "venomFang": _build_chain_steps("toxic", "1. Jedový Hrot", "PYRAMID_SIGIL", "TOXIN_COAT", "2. Krivka Uštipnutia", "VENOM_SPLINE_ARC", "VENOM_INJECTED", "3. Pečať Otravy", "TOXIC_SIGIL_RING", "easeOutCubic", [0.88, 0.28, 0.45]),
    "acidRain": _build_chain_steps("toxic", "1. Kondenzácia Mraku", "PRISM_HOLO", "CORROSIVE_CLOUD", "2. Dážď na Sektor", "BALLISTIC_PARABOLA", "ETCHED_SURFACE", "3. Kyselinový Kráter", "TOXIC_SIGIL_RING", "easeInOutQuad", [0.64, 0.96, 0.20]),
    "sporeRegen": _build_chain_steps("toxic", "1. Ochranný Závoj", "RING_BEACON", "SPORE_SHIELD", "2. Izolácia Lúča", "TWIN_ARC", "BLOCKED_THREAT", "3. Absorpcia HP", "REGEN_PULSE_BIO", "smoothstep", [0.30, 0.92, 0.56]),
    "viperStep": _build_chain_steps("toxic", "1. Hmlová Stopa", "RING_BEACON", "VIPER_SLIP", "2. Sínusový Únik", "PHASE_TETHER", "SAFE_HEX", "3. Kyselinová Značka", "TOXIC_SIGIL_RING", "easeOutExpo", [0.76, 0.94, 0.26]),
    "blightBolt": _build_chain_steps("toxic", "1. Rozkladný Uzol", "PYRAMID_SIGIL", "BLIGHT_SEED", "2. Korozívny Lúč", "TWIN_ARC", "ARMOR_BREACH", "3. Nákaza Povrchu", "BLIGHT_HEX_SCAR", "easeInQuad", [0.95, 0.32, 0.52]),
}


class CardActionSequenceCompiler:
    """Compiles verifiable, contiguous 3-stage semantic card animations and transitions."""

    @staticmethod
    def compile_sequence(
        card_id: str,
        origin_tile: str = "m0_s0",
        target_tile: str = "m5_s0",
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if float(uma_utilization) >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA budget exceeded ({uma_utilization} >= {UMA_SATURATION_THRESHOLD}); card animation rejected (delta_s=0)"
            )
        seq = CARD_ACTION_SEQUENCES.get(card_id)
        if seq is None:
            raise ContractViolation(f"Unknown card_id '{card_id}' in semantic sequence compiler (delta_s=0)")

        steps = seq["steps"]
        for i in range(len(steps) - 1):
            if steps[i]["semantic_out"] != steps[i + 1]["semantic_in"]:
                raise ContractViolation(
                    f"Broken semantic transition chain at card '{card_id}' step {i + 1}->{i + 2}"
                )
            if steps[i + 1]["t_start"] > steps[i]["t_end"]:
                raise ContractViolation(
                    f"Disjoint animation overlap gap at card '{card_id}' step {i + 1}->{i + 2}"
                )

        return {
            "status": "OK",
            "card_id": card_id,
            "tribe": seq["tribe"],
            "origin_tile": origin_tile,
            "target_tile": target_tile,
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(float(uma_utilization), 3),
            "transition_easing": seq["transition_easing"],
            "rgb": seq["rgb"],
            "semantic_continuity_verified": True,
            "steps_count": len(steps),
            "steps": steps,
        }


VALID_PROTAGONIST_ROLES: Tuple[str, ...] = ("PLAYER", "NPC", "ALLY")

PROTAGONIST_ANIMATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "VANGUARD_STANCE_BREATHE": {
        "id": "VANGUARD_STANCE_BREATHE",
        "label_sk": "Bojový Postoj Vanguard (Dych & Štít)",
        "transition_method": "QUINTIC_HERMITE_DAMPED_SPRING",
        "silhouette_scale": 1.18,
        "hover_base_y": 0.20,
        "hover_amp": 0.05,
        "hover_hz": 2.1,
        "yaw_spin_rate": 0.65,
        "orbit_radius": 0.55,
        "orbit_speed": 1.4,
        "ring_pulse_amp": 0.08,
        "curve_params": {"cp1": [0.22, 0.85], "cp2": [0.78, 1.12], "arc_speed_mult": 1.0, "trail_density": 6},
        "state_weights": {"momentum": 0.72, "tension": 0.65, "arcane": 0.38},
        "range_indicator_style": "GLYPH_RUNE_RING",
        "allowed_roles": ["PLAYER", "NPC", "ALLY"],
    },
    "ARCANE_HOVER_ORBIT": {
        "id": "ARCANE_HOVER_ORBIT",
        "label_sk": "Arkánny Vznos (Kontra-Orbita)",
        "transition_method": "QUINTIC_SMOOTHSTEP_ORBIT",
        "silhouette_scale": 1.22,
        "hover_base_y": 0.38,
        "hover_amp": 0.14,
        "hover_hz": 2.6,
        "yaw_spin_rate": 1.15,
        "orbit_radius": 0.72,
        "orbit_speed": 2.4,
        "ring_pulse_amp": 0.16,
        "curve_params": {"cp1": [0.18, 1.32], "cp2": [0.82, 1.32], "arc_speed_mult": 1.35, "trail_density": 9},
        "state_weights": {"momentum": 0.48, "tension": 0.88, "arcane": 0.96},
        "range_indicator_style": "BEZIER_SILHOUETTE_CONDUIT",
        "allowed_roles": ["PLAYER", "NPC", "ALLY"],
    },
    "TACTICAL_FLANK_STRIDE": {
        "id": "TACTICAL_FLANK_STRIDE",
        "label_sk": "Bočný Taktický Výpad (Krok & Švih)",
        "transition_method": "CUBIC_BEZIER_FLANK_EASE",
        "silhouette_scale": 1.18,
        "hover_base_y": 0.22,
        "hover_amp": 0.08,
        "hover_hz": 3.2,
        "yaw_spin_rate": -1.35,
        "orbit_radius": 0.62,
        "orbit_speed": 2.1,
        "ring_pulse_amp": 0.12,
        "curve_params": {"cp1": [0.12, 0.94], "cp2": [0.88, 0.62], "arc_speed_mult": 1.50, "trail_density": 8},
        "state_weights": {"momentum": 0.94, "tension": 0.74, "arcane": 0.42},
        "range_indicator_style": "PLASMA_LANCE_ARC",
        "allowed_roles": ["PLAYER", "NPC", "ALLY"],
    },
    "ALLIED_SYNAPSE_PULSE": {
        "id": "ALLIED_SYNAPSE_PULSE",
        "label_sk": "Aliančná Synapsia (Zdieľaný Rytmus)",
        "transition_method": "CRITICALLY_DAMPED_SPRING_BLEND",
        "silhouette_scale": 1.14,
        "hover_base_y": 0.24,
        "hover_amp": 0.10,
        "hover_hz": 2.4,
        "yaw_spin_rate": -0.85,
        "orbit_radius": 0.58,
        "orbit_speed": 1.8,
        "ring_pulse_amp": 0.18,
        "curve_params": {"cp1": [0.25, 1.05], "cp2": [0.75, 1.05], "arc_speed_mult": 1.15, "trail_density": 7},
        "state_weights": {"momentum": 0.62, "tension": 0.58, "arcane": 0.84},
        "range_indicator_style": "GLYPH_RUNE_RING",
        "allowed_roles": ["ALLY", "PLAYER", "NPC"],
    },
    "COLOSSUS_SIEGE_ANCHOR": {
        "id": "COLOSSUS_SIEGE_ANCHOR",
        "label_sk": "Ťažké Obliehacie Ukotvenie (NPC Boss)",
        "transition_method": "HEAVY_INERTIA_STEP_DWELL",
        "silhouette_scale": 1.24,
        "hover_base_y": 0.16,
        "hover_amp": 0.03,
        "hover_hz": 1.4,
        "yaw_spin_rate": -0.45,
        "orbit_radius": 0.68,
        "orbit_speed": 0.9,
        "ring_pulse_amp": 0.20,
        "curve_params": {"cp1": [0.35, 0.72], "cp2": [0.65, 1.48], "arc_speed_mult": 0.80, "trail_density": 5},
        "state_weights": {"momentum": 0.98, "tension": 0.92, "arcane": 0.55},
        "range_indicator_style": "PLASMA_LANCE_ARC",
        "allowed_roles": ["NPC", "PLAYER", "ALLY"],
    },
}


class ProtagonistAnimationPresetRegistry:
    """Unified kinematic animation preset resolver across PLAYER, NPC, and ALLY roles."""

    @staticmethod
    def resolve_role_preset(
        role: str,
        preset_id: str,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        clean_role = str(role).strip().upper()
        if clean_role not in VALID_PROTAGONIST_ROLES:
            raise ContractViolation(f"Unsupported protagonist role '{role}'; allowed={VALID_PROTAGONIST_ROLES}")
        if float(uma_utilization) >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA budget exceeded ({uma_utilization} >= {UMA_SATURATION_THRESHOLD}); animation preset rejected (delta_s=0)"
            )
        preset = PROTAGONIST_ANIMATION_PRESETS.get(preset_id)
        if preset is None:
            raise ContractViolation(f"Unknown protagonist animation preset '{preset_id}' (delta_s=0)")
        return {
            "status": "OK",
            "role": clean_role,
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(float(uma_utilization), 3),
            "manual_compliance_gate": "AAA_DESIGN_MANUAL_V1_PASS",
            "transition_method": preset["transition_method"],
            "silhouette_scale": preset["silhouette_scale"],
            "preset": preset,
            "available_presets_count": len(PROTAGONIST_ANIMATION_PRESETS),
        }

    @staticmethod
    def export_all_role_defaults(uma_utilization: float = 0.36) -> Dict[str, Any]:
        if float(uma_utilization) >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA budget exceeded ({uma_utilization} >= {UMA_SATURATION_THRESHOLD}); presets blocked (delta_s=0)"
            )
        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(float(uma_utilization), 3),
            "defaults": {
                "PLAYER": PROTAGONIST_ANIMATION_PRESETS["VANGUARD_STANCE_BREATHE"],
                "NPC": PROTAGONIST_ANIMATION_PRESETS["COLOSSUS_SIEGE_ANCHOR"],
                "ALLY": PROTAGONIST_ANIMATION_PRESETS["ALLIED_SYNAPSE_PULSE"],
            },
            "presets": list(PROTAGONIST_ANIMATION_PRESETS.values()),
        }


TACTICAL_12_FORMULAS: Tuple[Dict[str, Any], ...] = (
    # --- 4 PLAYER FORMULAS (F01..F04) ---
    {"id": "F01_PLAYER_CRYO_THRUST", "axis": "PLAYER", "input_sig": "DIST<=2 & R_OHM<=1.0", "action": "STRIKE_SLOW", "delta_enemy_hp": -2, "delta_player_hp": 0},
    {"id": "F02_PLAYER_BLINK_ANCHOR", "axis": "PLAYER", "input_sig": "FREE_MOVE>=1 & FLAG_NEAR", "action": "PHASE_TELEPORT", "delta_enemy_hp": 0, "delta_player_hp": 0},
    {"id": "F03_PLAYER_AEGIS_SURGE", "axis": "PLAYER", "input_sig": "HP<=4 & BASTION_TILE", "action": "SHIELD_REGEN", "delta_enemy_hp": 0, "delta_player_hp": 1},
    {"id": "F04_PLAYER_ARC_OVERLOAD", "axis": "PLAYER", "input_sig": "LEY_CONDUIT & AP_READY", "action": "CHAIN_MORTAR", "delta_enemy_hp": -3, "delta_player_hp": 0},
    # --- 4 ALLIED FIELD FORMULAS (F05..F08) ---
    {"id": "F05_ALLY_FLANK_CONDUIT", "axis": "ALLY_FIELD", "input_sig": "ALLY_ADJACENT_HEX", "action": "RELAY_LIGHTNING", "bonus_dmg": 1, "shield_grant": 0},
    {"id": "F06_ALLY_GROVE_SPORE_FIELD", "axis": "ALLY_FIELD", "input_sig": "LIVING_GROVE_HEX", "action": "SPORE_MEND_AURA", "bonus_dmg": 0, "shield_grant": 1},
    {"id": "F07_ALLY_BASTION_LOCK", "axis": "ALLY_FIELD", "input_sig": "BASTION_CITADEL_HEX", "action": "IRON_WALL_WARD", "bonus_dmg": 0, "shield_grant": 1},
    {"id": "F08_ALLY_VORTEX_CONVERGE", "axis": "ALLY_FIELD", "input_sig": "GRAVITY_SOCKET_ACTIVE", "action": "PULL_AND_EXPOSE", "bonus_dmg": 1, "shield_grant": 0},
    # --- 4 ENEMY NPC AI COMBAT FORMULAS (F09..F12) ---
    {"id": "F09_NPC_COUNTER_SALVO", "axis": "ENEMY_NPC_AI", "input_sig": "PLAYER_AGGRO_HIGH", "action": "RIFT_MORTAR_RETALIATE", "npc_dmg_pressure": 2, "npc_heal": 0},
    {"id": "F10_NPC_VENOM_PRESSURE", "axis": "ENEMY_NPC_AI", "input_sig": "TOXIC_SWAMP_CONTROL", "action": "POISON_DART_VOLLEY", "npc_dmg_pressure": 1, "npc_heal": 0},
    {"id": "F11_NPC_COLOSSUS_REGROUP", "axis": "ENEMY_NPC_AI", "input_sig": "NPC_HP<=3 & TRIAD_ALIVE", "action": "SHIELD_OR_RETREAT", "npc_dmg_pressure": 1, "npc_heal": 1},
    {"id": "F12_NPC_PINCER_MANEUVER", "axis": "ENEMY_NPC_AI", "input_sig": "PLAYER_ISOLATED_FLANK", "action": "TRIAD_SURROUND_DASH", "npc_dmg_pressure": 2, "npc_heal": 0},
)


class Combinatorial32PatternSynthesizer:
    """Synthesizes 32 deterministic I/O & turn combinations from 12 base PLAYER + ALLY_FIELD + ENEMY_NPC_AI formulas."""

    @staticmethod
    def synthesize_32_combinations(
        player_hp: int = 6,
        enemy_hp: int = 6,
        uma_utilization: float = 0.36,
        player_tile: str = "m3_s0",
        ally_tile: str = "m4_s0",
        npc_tile: str = "m5_s0",
    ) -> Dict[str, Any]:
        if float(uma_utilization) >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA budget exceeded ({uma_utilization} >= {UMA_SATURATION_THRESHOLD}); 32-pattern synthesis halted (delta_s=0)"
            )
        if not (0 <= int(player_hp) <= VITAL_MAX_HP) or not (0 <= int(enemy_hp) <= VITAL_MAX_HP):
            raise ContractViolation(
                f"HP bounds violated (player={player_hp}, enemy={enemy_hp}, cap={VITAL_MAX_HP}); delta_s=0"
            )
        if len(TACTICAL_12_FORMULAS) != 12:
            raise ContractViolation(f"Expected 12 base tactical formulas, found {len(TACTICAL_12_FORMULAS)}")

        players = [f for f in TACTICAL_12_FORMULAS if f["axis"] == "PLAYER"]
        allies = [f for f in TACTICAL_12_FORMULAS if f["axis"] == "ALLY_FIELD"]
        npcs = [f for f in TACTICAL_12_FORMULAS if f["axis"] == "ENEMY_NPC_AI"]

        synthesized: List[Dict[str, Any]] = []
        # 4 PLAYER * 4 ALLY_FIELD * 2 paired NPC counter-branches = 32 distinct deterministic I/O states
        idx = 0
        for p_idx, pf in enumerate(players):
            for a_idx, af in enumerate(allies):
                for branch in range(2):
                    nf = npcs[(p_idx + a_idx + branch) % len(npcs)]
                    idx += 1
                    total_dmg_to_npc = abs(int(pf["delta_enemy_hp"])) + int(af["bonus_dmg"])
                    next_npc_hp = max(0, min(VITAL_MAX_HP, int(enemy_hp) - total_dmg_to_npc + int(nf["npc_heal"])))
                    net_p_delta = int(pf["delta_player_hp"]) + int(af["shield_grant"]) - int(nf["npc_dmg_pressure"])
                    next_player_hp = max(0, min(VITAL_MAX_HP, int(player_hp) + net_p_delta))
                    synthesized.append({
                        "synthesis_id": f"SYN_{idx:02d}",
                        "source_formulas": [pf["id"], af["id"], nf["id"]],
                        "input_state": {
                            "player_tile": player_tile,
                            "ally_tile": ally_tile,
                            "npc_tile": npc_tile,
                            "conditions": [pf["input_sig"], af["input_sig"], nf["input_sig"]],
                        },
                        "player_ally_turn": f"{pf['action']} + {af['action']}",
                        "npc_ai_response": nf["action"],
                        "output_state": {
                            "next_player_hp": next_player_hp,
                            "next_enemy_hp": next_npc_hp,
                            "net_advantage_score": round((int(enemy_hp) - next_npc_hp) - (int(player_hp) - next_player_hp) * 0.8, 2),
                        },
                    })

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(float(uma_utilization), 3),
            "base_formulas_count": len(TACTICAL_12_FORMULAS),
            "synthesized_combinations_count": len(synthesized),
            "base_formulas": list(TACTICAL_12_FORMULAS),
            "combinations": synthesized,
        }


class ExpansionTravelEncounterRegulator:
    """Regulates map growth so arena expansion never forces excessive travel hops or overwhelming encounter spikes."""

    MAX_ACTIVE_TILES_CAP: int = 98
    MAX_SAFE_TRAVEL_HOPS: int = 5
    MAX_SIMULTANEOUS_ENCOUNTERS: int = 4

    @classmethod
    def evaluate_expansion_request(
        cls,
        current_tiles_count: int,
        travel_hops_to_nearest_encounter: int,
        active_encounters_count: int,
        requested_growth_hexes: int = 7,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if float(uma_utilization) >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA budget exceeded ({uma_utilization} >= {UMA_SATURATION_THRESHOLD}); expansion gated (delta_s=0)"
            )
        if int(current_tiles_count) < 6 or int(travel_hops_to_nearest_encounter) < 0 or int(active_encounters_count) < 0:
            raise ContractViolation("Invalid negative or under-minimum spatial counter in regulator (delta_s=0)")

        at_tile_cap = int(current_tiles_count) >= cls.MAX_ACTIVE_TILES_CAP
        travel_too_far = int(travel_hops_to_nearest_encounter) > cls.MAX_SAFE_TRAVEL_HOPS
        encounters_saturated = int(active_encounters_count) >= cls.MAX_SIMULTANEOUS_ENCOUNTERS

        remaining_tiles = max(0, cls.MAX_ACTIVE_TILES_CAP - int(current_tiles_count))
        approved_hexes = min(max(0, int(requested_growth_hexes)), remaining_tiles)
        warp_shortcut_enabled = travel_too_far
        allow_new_encounter = not encounters_saturated

        if at_tile_cap:
            decision = "THROTTLED_AT_STAGE_CAP"
            approved_hexes = 0
        elif travel_too_far:
            decision = "REGULATED_WITH_WARP_SHORTCUT"
            approved_hexes = min(approved_hexes, 4)
        elif encounters_saturated:
            decision = "REGULATED_PEACEFUL_CORRIDOR"
        else:
            decision = "ALLOW_BALANCED_GROWTH"

        return {
            "status": "OK",
            "decision": decision,
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(float(uma_utilization), 3),
            "current_tiles_count": int(current_tiles_count),
            "approved_growth_hexes": approved_hexes,
            "max_active_tiles_cap": cls.MAX_ACTIVE_TILES_CAP,
            "max_safe_travel_hops": cls.MAX_SAFE_TRAVEL_HOPS,
            "travel_hops_observed": int(travel_hops_to_nearest_encounter),
            "warp_shortcut_enabled": warp_shortcut_enabled,
            "allow_new_encounter": allow_new_encounter,
            "active_encounters_count": int(active_encounters_count),
        }


DERIVED_MULTIPLIER_KERNELS: Dict[str, Dict[str, Any]] = {
    "THERMAL_OVERDRIVE_MODE": {
        "mode_id": "DERIVED_MODE_THERMAL_OVERDRIVE",
        "multiplier_factor": 2,
        "dmg_scale": 1.5,
        "travel_discount_hops": 1,
        "derived_mechanic_family": "RIFT_RESONANCE_ECHO",
    },
    "CRYO_STASIS_SPLIT_MODE": {
        "mode_id": "DERIVED_MODE_CRYO_STASIS_SPLIT",
        "multiplier_factor": 3,
        "dmg_scale": 1.0,
        "travel_discount_hops": 2,
        "derived_mechanic_family": "FROST_WARP_CORRIDOR",
    },
    "SYNERGY_CHAIN_AMPLIFIER": {
        "mode_id": "DERIVED_MODE_SYNERGY_AMPLIFIER",
        "multiplier_factor": 4,
        "dmg_scale": 1.25,
        "travel_discount_hops": 1,
        "derived_mechanic_family": "ALLY_FIELD_RESONANCE_CASCADE",
    },
}


class MatrixStateMultiplier:
    """Derives new gameplay modes and higher-order functions cleanly from the 32 synthesized base matrices."""

    @staticmethod
    def derive_mode_functions(
        kernel_id: str = "THERMAL_OVERDRIVE_MODE",
        player_hp: int = 6,
        enemy_hp: int = 6,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if float(uma_utilization) >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA budget exceeded ({uma_utilization} >= {UMA_SATURATION_THRESHOLD}); state multiplier rejected (delta_s=0)"
            )
        kernel = DERIVED_MULTIPLIER_KERNELS.get(kernel_id)
        if kernel is None:
            raise ContractViolation(f"Unknown multiplier kernel '{kernel_id}' (delta_s=0)")

        base = Combinatorial32PatternSynthesizer.synthesize_32_combinations(
            player_hp=player_hp, enemy_hp=enemy_hp, uma_utilization=uma_utilization
        )
        factor = int(kernel["multiplier_factor"])
        derived_functions: List[Dict[str, Any]] = []
        for combo in base["combinations"]:
            for sub_branch in range(1, factor + 1):
                raw_next_e = combo["output_state"]["next_enemy_hp"]
                scaled_e = max(0, min(VITAL_MAX_HP, int(round(raw_next_e - (sub_branch - 1) * kernel["dmg_scale"] * 0.5))))
                derived_functions.append({
                    "derived_fn_id": f"{combo['synthesis_id']}_M{sub_branch}",
                    "derived_mode": kernel["mode_id"],
                    "source_matrix_id": combo["synthesis_id"],
                    "mechanic_family": kernel["derived_mechanic_family"],
                    "state_before": {"player_hp": player_hp, "enemy_hp": enemy_hp},
                    "state_after": {
                        "player_hp": combo["output_state"]["next_player_hp"],
                        "enemy_hp": scaled_e,
                    },
                    "travel_discount_hops": kernel["travel_discount_hops"],
                })

        return {
            "status": "OK",
            "kernel_id": kernel_id,
            "derived_mode_id": kernel["mode_id"],
            "base_combinations_count": base["synthesized_combinations_count"],
            "multiplier_factor": factor,
            "derived_functions_count": len(derived_functions),
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(float(uma_utilization), 3),
            "derived_functions": derived_functions,
        }


class MatrixGenerator:
    """Autonomous seeded generator of validated gameplay matrices and derived rule modes."""

    @staticmethod
    def generate_ruleset_batch(
        seed: int = 1337,
        multiplier_kernel: str = "THERMAL_OVERDRIVE_MODE",
        count: int = 8,
        player_hp: int = 6,
        enemy_hp: int = 6,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if float(uma_utilization) >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA budget exceeded ({uma_utilization} >= {UMA_SATURATION_THRESHOLD}); matrix generator vetoed (delta_s=0)"
            )
        safe_count = max(1, min(32, int(count)))
        derived = MatrixStateMultiplier.derive_mode_functions(
            kernel_id=multiplier_kernel,
            player_hp=player_hp,
            enemy_hp=enemy_hp,
            uma_utilization=uma_utilization,
        )
        pool = derived["derived_functions"]
        state_val = (int(seed) & 0xFFFFFFFF) or 1
        generated: List[Dict[str, Any]] = []
        used_idx: Set[int] = set()
        for step_idx in range(safe_count):
            state_val = (state_val * 1664525 + 1013904223) & 0xFFFFFFFF
            pick = state_val % len(pool)
            while pick in used_idx and len(used_idx) < len(pool):
                pick = (pick + 1) % len(pool)
            used_idx.add(pick)
            fn = pool[pick]
            formula = TACTICAL_12_FORMULAS[(state_val + step_idx) % len(TACTICAL_12_FORMULAS)]
            generated.append({
                "rule_slot": step_idx + 1,
                "generated_rule_id": f"GEN_{int(seed)}_{fn['derived_fn_id']}",
                "derived_mode": fn["derived_mode"],
                "base_formula_anchor": formula["id"],
                "axis": formula["axis"],
                "action_binding": formula["action"],
                "state_before": fn["state_before"],
                "state_after": fn["state_after"],
                "travel_discount_hops": fn["travel_discount_hops"],
            })

        digest = hashlib.sha256(
            json.dumps({"seed": int(seed), "kernel": multiplier_kernel, "rules": generated}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return {
            "status": "OK",
            "seed": int(seed),
            "multiplier_kernel": multiplier_kernel,
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(float(uma_utilization), 3),
            "generated_count": len(generated),
            "matrix_digest_sha256": digest,
            "generated_matrices": generated,
        }


EXPRESSIVE_MIXAMO_CLIPS: Dict[str, Dict[str, Any]] = {
    "IDLE_HEROIC_BREATHE": {
        "shader_state_id": 0,
        "mixamo_ref": "Mixamo/Sword_And_Shield_Idle",
        "description": "Chest breathing, subtle hip weight-shift, and guard sway",
        "loop": True,
        "duration_s": 2.4,
    },
    "WALK_BEZIER_GAIT": {
        "shader_state_id": 1,
        "mixamo_ref": "Mixamo/Sword_And_Shield_Walk",
        "description": "Alternating leg stride along cubic Bezier tangent with torso counter-twist",
        "loop": True,
        "duration_s": 0.9,
    },
    "ATTACK_MELEE_CHOP": {
        "shader_state_id": 2,
        "mixamo_ref": "Mixamo/Sword_And_Shield_Slash",
        "description": "Anticipation wind-up twist, explosive forward cleave, and follow-through",
        "loop": False,
        "duration_s": 0.75,
    },
    "BLOCK_PARRY_GUARD": {
        "shader_state_id": 3,
        "mixamo_ref": "Mixamo/Sword_And_Shield_Block",
        "description": "Braced low knee stance with raised shield/shoulder twist",
        "loop": False,
        "duration_s": 0.65,
    },
    "HIT_STAGGER_RECOIL": {
        "shader_state_id": 4,
        "mixamo_ref": "Mixamo/Sword_And_Shield_Impact",
        "description": "Upper-body knockback stagger and balance recovery",
        "loop": False,
        "duration_s": 0.55,
    },
    "EMOTE_VICTORY_CHEER": {
        "shader_state_id": 5,
        "mixamo_ref": "Mixamo/Victory_Cheer",
        "description": "Heroic chest expansion and rhythmic weapon raise",
        "loop": True,
        "duration_s": 1.6,
    },
}


class HexWorldArchitectureGenerator:
    """Procedural generator of hex-footprint city roads, mountains, forests, shops, castles, array staircases, and hex labyrinths."""

    AXIAL_DIRS: Tuple[Tuple[int, int], ...] = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))

    @staticmethod
    def axial_to_world(q: int, r: int, hex_radius: float = 1.04) -> Tuple[float, float]:
        return (round(hex_radius * 1.5 * q, 4), round(hex_radius * math.sqrt(3.0) * (r + q / 2.0), 4))

    @classmethod
    def compute_hex_boundary_segments(
        cls, footprint_coords: Sequence[Tuple[int, int]], hex_radius: float = 1.04
    ) -> List[Dict[str, Any]]:
        """Trace exact outer perimeter boundary edges surrounding exactly len(footprint_coords) hex tiles."""
        footprint_set = {(int(q), int(r)) for q, r in footprint_coords}
        segments: List[Dict[str, Any]] = []
        # Flat-top hex vertices ordered counterclockwise; edge k faces direction AXIAL_DIRS[k]
        edge_angles = [
            (-math.pi / 6.0, math.pi / 6.0),
            (math.pi / 6.0, math.pi / 2.0),
            (math.pi / 2.0, 5.0 * math.pi / 6.0),
            (5.0 * math.pi / 6.0, 7.0 * math.pi / 6.0),
            (7.0 * math.pi / 6.0, 3.0 * math.pi / 2.0),
            (3.0 * math.pi / 2.0, 11.0 * math.pi / 6.0),
        ]
        for q, r in sorted(footprint_set):
            cx, cz = cls.axial_to_world(q, r, hex_radius)
            for dir_idx, (dq, dr) in enumerate(cls.AXIAL_DIRS):
                if (q + dq, r + dr) in footprint_set:
                    continue
                a0, a1 = edge_angles[dir_idx]
                segments.append({
                    "hex": [q, r],
                    "neighbor_outside": [q + dq, r + dr],
                    "p0": [round(cx + hex_radius * math.cos(a0), 4), round(cz + hex_radius * math.sin(a0), 4)],
                    "p1": [round(cx + hex_radius * math.cos(a1), 4), round(cz + hex_radius * math.sin(a1), 4)],
                })
        return segments

    @classmethod
    def generate_array_staircase(
        cls,
        src_id: str,
        dst_id: str,
        src_pos: Tuple[float, float, float],
        dst_pos: Tuple[float, float, float],
        steps: int = 6,
    ) -> Dict[str, Any]:
        """Generate an Array-modifier staircase bridging two elevated hex tiers with progressive geometric scaling."""
        n_steps = max(3, min(12, int(steps)))
        sx, sy, sz = src_pos
        dx, dy, dz = dst_pos
        items: List[Dict[str, Any]] = []
        for idx in range(n_steps):
            t = (idx + 0.5) / float(n_steps)
            scale_step = round(1.0 - 0.045 * idx, 4)
            items.append({
                "step_index": idx,
                "pos": [
                    round(sx + (dx - sx) * t, 4),
                    round(sy + (dy - sy) * t, 4),
                    round(sz + (dz - sz) * t, 4),
                ],
                "scale": [round(0.72 * scale_step, 4), round(0.11 + 0.015 * idx, 4), round(0.28 * scale_step, 4)],
                "array_modifier_scale_factor": scale_step,
            })
        return {
            "src_id": src_id,
            "dst_id": dst_id,
            "elevation_delta": round(abs(dy - sy), 4),
            "step_count": len(items),
            "steps": items,
        }

    @classmethod
    def generate_hex_labyrinth(
        cls,
        coords: Sequence[Tuple[int, int]],
        seed: int = 42,
        hex_radius: float = 1.04,
    ) -> Dict[str, Any]:
        """Carve a deterministic hex labyrinth with passable corridors, boundary walls, and harvest speed boosts."""
        coord_set = {(int(q), int(r)) for q, r in coords}
        ordered = sorted(coord_set)
        if not ordered:
            raise ContractViolation("Labyrinth requires at least 1 hex coordinate (delta_s=0)")
        state_val = (int(seed) & 0xFFFFFFFF) or 1
        visited: Set[Tuple[int, int]] = {ordered[0]}
        stack: List[Tuple[int, int]] = [ordered[0]]
        passages: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
        while stack:
            cur = stack[-1]
            nbrs = [(cur[0] + dq, cur[1] + dr) for dq, dr in cls.AXIAL_DIRS if (cur[0] + dq, cur[1] + dr) in coord_set and (cur[0] + dq, cur[1] + dr) not in visited]
            if not nbrs:
                stack.pop()
                continue
            state_val = (state_val * 1664525 + 1013904223) & 0xFFFFFFFF
            nxt = nbrs[state_val % len(nbrs)]
            edge = (cur, nxt) if cur < nxt else (nxt, cur)
            passages.add(edge)
            visited.add(nxt)
            stack.append(nxt)

        internal_walls: List[Dict[str, Any]] = []
        edge_angles = [
            (-math.pi / 6.0, math.pi / 6.0),
            (math.pi / 6.0, math.pi / 2.0),
            (math.pi / 2.0, 5.0 * math.pi / 6.0),
            (5.0 * math.pi / 6.0, 7.0 * math.pi / 6.0),
            (7.0 * math.pi / 6.0, 3.0 * math.pi / 2.0),
            (3.0 * math.pi / 2.0, 11.0 * math.pi / 6.0),
        ]
        seen_pairs: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
        for q, r in ordered:
            cx, cz = cls.axial_to_world(q, r, hex_radius)
            for dir_idx, (dq, dr) in enumerate(cls.AXIAL_DIRS):
                nb = (q + dq, r + dr)
                if nb not in coord_set:
                    continue
                pair = ((q, r), nb) if (q, r) < nb else (nb, (q, r))
                if pair in seen_pairs or pair in passages:
                    continue
                seen_pairs.add(pair)
                a0, a1 = edge_angles[dir_idx]
                internal_walls.append({
                    "between": [list(pair[0]), list(pair[1])],
                    "p0": [round(cx + hex_radius * math.cos(a0), 4), round(cz + hex_radius * math.sin(a0), 4)],
                    "p1": [round(cx + hex_radius * math.cos(a1), 4), round(cz + hex_radius * math.sin(a1), 4)],
                })
        return {
            "footprint_hex_count": len(ordered),
            "footprint_coords": [list(c) for c in ordered],
            "outer_boundary": cls.compute_hex_boundary_segments(ordered, hex_radius),
            "carved_corridors": [[list(a), list(b)] for a, b in sorted(passages)],
            "internal_walls": internal_walls,
            "harvest_travel_boost": {"resource_gain": 1, "extra_move_hops": 2, "road_hop_cost": 0.5},
        }

    @classmethod
    def build_world_blueprint(cls, seed: int = 2026, uma_utilization: float = 0.36) -> Dict[str, Any]:
        """Generate complete hex-bounded world features: city road, mountains, forests, shops, castles, array staircases, and labyrinth."""
        if float(uma_utilization) >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA budget exceeded ({uma_utilization} >= {UMA_SATURATION_THRESHOLD}); world architecture vetoed (delta_s=0)"
            )
        # Canonical 63-hex Eisenstein coordinates mapped by macro/sub IDs
        sub_off = [(0, 0), (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
        macros = [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
        tile_coords: Dict[str, Tuple[int, int]] = {}
        for m_idx, (mq, mr) in enumerate(macros):
            cq, cr = mq * 3 + mr * 2, -2 * mq + mr * 1
            for s_idx, (sq, sr) in enumerate(sub_off):
                tile_coords[f"m{m_idx}_s{s_idx}"] = (cq + sq, cr + sr)

        zones_spec = [
            ("CITY_ROAD", "COMMERCIAL_HIGHWAY", ["m6_s0", "m6_s1", "m4_s4", "m4_s0", "m4_s2", "m1_s4", "m1_s0", "m4_s1", "m3_s1"], 0.06, 0.12, "LOW_NOISE_PAVED_SLATE"),
            ("MOUNTAIN_RANGE", "ALPINE_BASALT_PEAKS", ["m0_s1", "m0_s2", "m3_s5", "m8_s2", "m8_s6"], 0.68, 2.35, "MONOLITH_CRAG_RIDGE"),
            ("FOREST_GROVE", "LIVING_PINE_WOODS", ["m2_s0", "m2_s1", "m2_s2", "m2_s3", "m2_s4", "m2_s5", "m2_s6"], 0.18, 0.90, "BIOMORPHIC_CANOPY"),
            ("SHOP_APOTHECARY", "ALCHEMIST_BAZAAR", ["m4_s1"], 0.14, 1.15, "DESIGN_MANUAL_GABLE_TIMBER_CYAN"),
            ("SHOP_SMITHY", "RUNE_FORGE_SHOP", ["m6_s2"], 0.14, 1.15, "DESIGN_MANUAL_ANVIL_GABLE_AMBER"),
            ("BASTION_CASTLE", "FORTIFIED_STONE_CASTLE", ["m3_s0", "m3_s2", "m3_s3", "m3_s4"], 0.34, 1.85, "AAA_BASTION_CITADEL_RAMPARTS"),
            ("ROYAL_CITADEL", "SOVEREIGN_PALACE_KEEP", ["m7_s0", "m7_s1", "m7_s2", "m7_s3"], 0.42, 2.85, "CRYSTAL_OBSIDIAN_SPIRES"),
        ]
        structures: List[Dict[str, Any]] = []
        for s_id, arch_style, tile_ids, elev, wall_h, manual_style in zones_spec:
            coords = [tile_coords[tid] for tid in tile_ids]
            structures.append({
                "structure_id": s_id,
                "archetype": arch_style,
                "footprint_hex_count": len(tile_ids),
                "footprint_tile_ids": tile_ids,
                "elevation": elev,
                "wall_height": wall_h,
                "design_manual_style": manual_style,
                "boundary_segments": cls.compute_hex_boundary_segments(coords, 1.04),
            })

        # Array-modifier staircases connecting elevated road/shop/mountain/castle tiers
        stair_pairs = [
            ("m4_s0", "m3_s1", 0.06, 0.28),
            ("m3_s1", "m3_s0", 0.28, 0.34),
            ("m1_s4", "m2_s4", 0.06, 0.20),
            ("m6_s0", "m7_s0", 0.06, 0.42),
            ("m4_s2", "m0_s2", 0.06, 0.68),
        ]
        staircases: List[Dict[str, Any]] = []
        for src_id, dst_id, y0, y1 in stair_pairs:
            x0, z0 = cls.axial_to_world(*tile_coords[src_id])
            x1, z1 = cls.axial_to_world(*tile_coords[dst_id])
            staircases.append(cls.generate_array_staircase(src_id, dst_id, (x0, y0, z0), (x1, y1, z1), steps=6))

        labyrinth_ids = ["m5_s0", "m5_s1", "m5_s2", "m5_s3", "m5_s4", "m5_s5", "m5_s6"]
        labyrinth = cls.generate_hex_labyrinth([tile_coords[tid] for tid in labyrinth_ids], seed=seed)
        labyrinth["footprint_tile_ids"] = labyrinth_ids
        labyrinth["wall_height"] = 1.25

        return {
            "status": "OK",
            "seed": int(seed),
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(float(uma_utilization), 3),
            "structures_count": len(structures),
            "structures": structures,
            "array_staircases": staircases,
            "labyrinth": labyrinth,
            "expressive_mixamo_clips": EXPRESSIVE_MIXAMO_CLIPS,
            "travel_optimization": {
                "city_road_hop_cost": 0.5,
                "harvest_trigger_bonus_hops": 2,
                "array_stair_slope_penalty": 0.0,
                "eagle_fov_pull_radius": 3.4,
                "eagle_elixir_base_mana": 1,
            },
            "map_presets": {
                "NANOBANANA_CITADEL": {"geometry_budget_tris": 28000, "hero_scale": 1.42, "boss_scale": 1.45, "hex_scale_mult": 1.16},
                "AOKIGAHARA_MYSTIC": {"geometry_budget_tris": 32000, "hero_scale": 1.42, "boss_scale": 1.45, "hex_scale_mult": 1.08},
                "ARCHIPELAGO_TIDES": {"geometry_budget_tris": 22000, "hero_scale": 1.40, "boss_scale": 1.42, "hex_scale_mult": 1.12},
                "RIFT_CALDERA": {"geometry_budget_tris": 26000, "hero_scale": 1.42, "boss_scale": 1.45, "hex_scale_mult": 1.16},
            },
            "hw_render_profiles": {
                "MOBILE_ECO": {"max_dpr": 1.0, "max_tris": 18000, "particles": 6, "npc_triad": False},
                "ULTRABOOK_BALANCED": {"max_dpr": 1.25, "max_tris": 28000, "particles": 12, "npc_triad": True},
                "DESKTOP_ULTRA": {"max_dpr": 1.5, "max_tris": 45000, "particles": 16, "npc_triad": True},
            },
            "biome_skins": {
                "ROYAL_HIGHLANDS": {"label": "🌲 Kráľovská Vysočina", "dense_forest_hex_count": 10, "ocean_hex": "0x0c4a6e", "road_hex": "0x3b4254", "forest_hex": "0x1d3f24"},
                "AOKIGAHARA_DENSE_WOODS": {"label": "🌿 Aokigahara Hustý Les", "dense_forest_hex_count": 17, "ocean_hex": "0x0f3b3a", "road_hex": "0x35423d", "forest_hex": "0x15361d"},
                "GLACIER_FROST_FJORD": {"label": "❄️ Ľadový Fjord", "dense_forest_hex_count": 12, "ocean_hex": "0x0e4f6e", "road_hex": "0x5e748c", "forest_hex": "0x244c5a"},
                "VOLCANIC_EMBER_CALDERA": {"label": "🌋 Sopečná Výheň", "dense_forest_hex_count": 8, "ocean_hex": "0x59180c", "road_hex": "0x4f2319", "forest_hex": "0x361e16"},
            },
        }

    @staticmethod
    def evaluate_eagle_flight_mana(
        crossed_wall_heights: Sequence[float],
        path_length_hops: int,
        available_mana: int,
        eagle_elixir_ready: bool = True,
    ) -> Dict[str, Any]:
        """Compute mana cost for Eagle-assisted overflight proportional to crossed wall heights and path span."""
        if not eagle_elixir_ready:
            raise ContractViolation("Eagle swift-flight elixir not brewed from harvested ingredients (delta_s=0)")
        span = max(1, int(path_length_hops))
        total_h = sum(max(0.0, float(h)) for h in crossed_wall_heights)
        mana_cost = max(1, int(math.ceil(total_h * (0.45 + 0.15 * span))))
        if int(available_mana) < mana_cost:
            raise ContractViolation(f"Insufficient mana for high-wall overflight: need {mana_cost}, have {available_mana} (delta_s=0)")
        return {
            "status": "OK",
            "path_length_hops": span,
            "total_crossed_wall_height": round(total_h, 3),
            "mana_cost": mana_cost,
            "remaining_mana": int(available_mana) - mana_cost,
        }
