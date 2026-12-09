#!/usr/bin/env python3
"""
CONTENT LIB 2 // GAME BIOME, CC0 MESH & TACTICAL COMBAT LIBRARY
===============================================================
Synthesizes node-aware 3D game world content backed live by KBHA v1
`interpret_biome_environment`, CC0 KayKit/community assets, fair
`TacticalEnemyDirector` waves, and Min-Plus frame latency bounds.
Zero bare `assert` statements.
"""

from __future__ import annotations

from typing import Any, Dict

from krystal_kernel.constants import VITAL_MAX_HP
from krystal_kernel.scene_constructor_presets import ALL_PRESETS
from projects.last_tribe_vulkan_hybrid_showcase.biome_environment_interpreter import (
    BIOME_ARCHITECTURE_PROFILES,
    interpret_biome_environment,
)
from projects.last_tribe_vulkan_hybrid_showcase.tactical_enemy_director import (
    TacticalEnemyDirector,
)
from projects.last_tribe_vulkan_hybrid_showcase.unified_game_theory_poc import (
    BIOME_COMMUNITY_ASSET_BINDING,
    MinPlusNetworkCalculusBus,
)


def synthesize_game_biome_combat_node(
    *,
    index: int,
    context_ring: int,
    context_topic: str,
    hex_q: int,
    hex_r: int,
    uma_utilization: float,
    ambient_temp_c: float,
    vital_hp: int,
    expansion_hint: str,
) -> Dict[str, Any]:
    """Generate a game biome + tactical enemy encounter card for an axial node."""
    biome_keys = tuple(BIOME_ARCHITECTURE_PROFILES.keys())
    preset_keys = tuple(ALL_PRESETS.keys())
    archetype_keys = tuple(TacticalEnemyDirector.MOVEMENT_ARCHETYPES.keys())

    biome_id = biome_keys[index % len(biome_keys)]
    preset_id = preset_keys[index % len(preset_keys)]
    archetype = archetype_keys[index % len(archetype_keys)]

    biome_data = interpret_biome_environment(
        biome_id=biome_id,
        q=hex_q,
        r=hex_r,
        elevation=round(0.20 + (index % 5) * 0.07, 3),
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        vital_hp=vital_hp,
        wave_psi=round(0.14 + (index % 4) * 0.05, 3),
    )
    tactics = TacticalEnemyDirector.evaluate_synchronized_turn(
        player_q=0,
        player_r=0,
        enemy_q=1 if (hex_q == 0 and hex_r == 0) else max(-4, min(4, hex_q)),
        enemy_r=0 if (hex_q == 0 and hex_r == 0) else max(-4, min(4, hex_r)),
        player_hp=vital_hp,
        enemy_hp=VITAL_MAX_HP,
        difficulty="tactical_fair",
        movement_archetype=archetype,
        uma_utilization=uma_utilization,
    )
    net_bounds = MinPlusNetworkCalculusBus.evaluate_frame_bounds(
        arrival_packets_per_tick=max(2, (index % 4) + 2)
    )

    b_ident = biome_data["biome_identity"]
    l2 = biome_data["architecture_planes"]["L2_hardware_placement"]
    l3 = biome_data["architecture_planes"]["L3_logistics_ecology"]
    l5 = biome_data["architecture_planes"]["L5_visual_projection"]
    mesh_file = BIOME_COMMUNITY_ASSET_BINDING.get(biome_id, "cc0_kaykit_knight.obj")

    return {
        "library_id": "game_biome_combat_lib",
        "content_kind": "game",
        "card_archetype": "KBHA 5-Plane Encounter Tile",
        "title": f"{b_ident['lexicon_title']} ({hex_q}, {hex_r})",
        "subtitle": f"{mesh_file} · {archetype} ({tactics['telegraphed_intent']})",
        "body": (
            f"Preset {preset_id} · Device {l2['active_openvino_device']} · "
            f"Corridor {l3['active_corridor_key']} · D_max={net_bounds['worst_case_delay_d_max_ms']} ms · "
            f"Context: {context_topic}."
        ),
        "cta_label": "Spawn Sector & Step Combat",
        "biome_id": biome_id,
        "scene_preset_id": preset_id,
        "badge": f"HP {vital_hp}/{VITAL_MAX_HP} · {l5['kelvin_lighting']}",
        "evidence_status": biome_data["evidence_status"],
        "context_expansion_hook": expansion_hint,
        "structured_fields": {
            "cc0_mesh": mesh_file,
            "enemy_archetype": archetype,
            "telegraphed_intent": tactics["telegraphed_intent"],
            "d_max_ms": net_bounds["worst_case_delay_d_max_ms"],
        },
    }
