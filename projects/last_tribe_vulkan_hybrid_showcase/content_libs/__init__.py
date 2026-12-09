#!/usr/bin/env python3
"""
KRYSTAL STACK // MODULAR NODE-BASED CONTENT LIBRARIES REGISTRY (`content_libs`)
===============================================================================
Aggregates 5 domain-specialized, importable UI content libraries built directly
on top of the geometric layout nodes (`index`, `context_ring`, `hex_q`, `hex_r`,
`phi_ratio`, `z_layer`, `zone_id`):

  1. `affiliate_funnel_lib`: SaaS tiers, Partner RevShare ladders & UTM funnels
  2. `game_biome_combat_lib`: KBHA 5-plane biomes, CC0 KayKit meshes & fair waves
  3. `hardware_telemetry_ui_lib`: UMA hysteresis, Arrhenius thermal & 128B SPSC HUDs
  4. `robotics_mlops_edge_lib`: CBF safety filters, INT8 edge & KATG CNC loops
  5. `editorial_community_kit_lib`: KSPP v1 docs, SK/EN carousel slides & CDTs

Zero bare `assert` statements; invalid library keys raise `ContractViolation`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from krystal_kernel.constants import VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.content_libs.affiliate_funnel_lib import (
    synthesize_affiliate_funnel_node,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs.editorial_community_kit_lib import (
    synthesize_editorial_community_node,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs.game_biome_combat_lib import (
    synthesize_game_biome_combat_node,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs.hardware_telemetry_ui_lib import (
    synthesize_hardware_telemetry_node,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs.robotics_mlops_edge_lib import (
    synthesize_robotics_mlops_node,
)


@dataclass(frozen=True)
class ContentLibrarySpec:
    library_id: str
    title: str
    domain_focus: str
    module_path: str
    default_evidence_tag: str
    description: str


CONTENT_LIBRARY_SPECS: Dict[str, ContentLibrarySpec] = {
    "affiliate_funnel_lib": ContentLibrarySpec(
        library_id="affiliate_funnel_lib",
        title="Affiliate & Partner Funnel Lib",
        domain_focus="Monetization / SaaS Conversion / UTM Slabs",
        module_path="projects.last_tribe_vulkan_hybrid_showcase.content_libs.affiliate_funnel_lib",
        default_evidence_tag="SUPPORTED_WITH_SCOPE",
        description="Generates ROI comparison slabs, verified benchmark proof cards, and tiered partner rev-share CTAs.",
    ),
    "game_biome_combat_lib": ContentLibrarySpec(
        library_id="game_biome_combat_lib",
        title="Game Biome, CC0 Mesh & Combat Lib",
        domain_focus="KBHA Biomes / CC0 KayKit Meshes / Fair Enemy Director",
        module_path="projects.last_tribe_vulkan_hybrid_showcase.content_libs.game_biome_combat_lib",
        default_evidence_tag="PATTERN_CANDIDATE",
        description="Synthesizes live 5-plane biomes, telegraphed combat turns, and Min-Plus delay budgets per hex coordinate.",
    ),
    "hardware_telemetry_ui_lib": ContentLibrarySpec(
        library_id="hardware_telemetry_ui_lib",
        title="Hardware, Thermal & SPIR-V Telemetry Lib",
        domain_focus="UMA < 0.78 / Arrhenius 75 C / 128B SPSC / OpenVINO",
        module_path="projects.last_tribe_vulkan_hybrid_showcase.content_libs.hardware_telemetry_ui_lib",
        default_evidence_tag="DERIVED",
        description="Renders hardware observability widgets with dynamic hysteresis downscale flags and SPIR-V kernel tags.",
    ),
    "robotics_mlops_edge_lib": ContentLibrarySpec(
        library_id="robotics_mlops_edge_lib",
        title="Robotics CBF & MLOps Edge Lib",
        domain_focus="Control Barrier Function h(x) / KATG CNC / INT8 Winograd",
        module_path="projects.last_tribe_vulkan_hybrid_showcase.content_libs.robotics_mlops_edge_lib",
        default_evidence_tag="PATTERN_CANDIDATE",
        description="Projects invariant margins onto robotics kinematics safety filters and edge MLOps rollback checkpoints.",
    ),
    "editorial_community_kit_lib": ContentLibrarySpec(
        library_id="editorial_community_kit_lib",
        title="Editorial, KSPP v1 & Community Carousel Lib",
        domain_focus="Technical Docs / LinkedIn Posts / SK-EN Slides",
        module_path="projects.last_tribe_vulkan_hybrid_showcase.content_libs.editorial_community_kit_lib",
        default_evidence_tag="SUPPORTED_WITH_SCOPE",
        description="Composes structured engineering documentation cards, KSPP principles, and community showcase blocks.",
    ),
}

LIBRARY_ORDER: Tuple[str, ...] = tuple(CONTENT_LIBRARY_SPECS.keys())


def synthesize_node_content(
    *,
    library_id: str,
    index: int,
    context_ring: int,
    context_topic: str,
    hex_q: int,
    hex_r: int,
    phi_ratio: float,
    z_layer: float,
    uma_utilization: float,
    ambient_temp_c: float,
    vital_hp: int,
    expansion_hint: str,
    content_mode: str = "hybrid",
) -> Dict[str, Any]:
    """Dispatch node content synthesis to a specific library or round-robin across all 5."""
    target_lib = library_id
    if library_id in ("all", "auto", "multi_lib_round_robin"):
        if content_mode == "affiliate":
            # Bias toward commercial/editorial/robotics affiliate-friendly libs
            target_lib = ("affiliate_funnel_lib", "editorial_community_kit_lib", "robotics_mlops_edge_lib")[index % 3]
        elif content_mode == "game":
            # Bias toward biome combat and hardware telemetry libs
            target_lib = ("game_biome_combat_lib", "hardware_telemetry_ui_lib")[index % 2]
        else:
            target_lib = LIBRARY_ORDER[index % len(LIBRARY_ORDER)]

    if target_lib not in CONTENT_LIBRARY_SPECS:
        raise ContractViolation(
            f"Unknown content_library='{library_id}'; available={LIBRARY_ORDER}",
            violation_code="ERR_CONTENT_LIBRARY_UNKNOWN",
        )

    if target_lib == "affiliate_funnel_lib":
        return synthesize_affiliate_funnel_node(
            index=index,
            context_ring=context_ring,
            context_topic=context_topic,
            hex_q=hex_q,
            hex_r=hex_r,
            phi_ratio=phi_ratio,
            uma_utilization=uma_utilization,
            vital_hp=vital_hp,
            expansion_hint=expansion_hint,
        )
    if target_lib == "game_biome_combat_lib":
        return synthesize_game_biome_combat_node(
            index=index,
            context_ring=context_ring,
            context_topic=context_topic,
            hex_q=hex_q,
            hex_r=hex_r,
            uma_utilization=uma_utilization,
            ambient_temp_c=ambient_temp_c,
            vital_hp=vital_hp,
            expansion_hint=expansion_hint,
        )
    if target_lib == "hardware_telemetry_ui_lib":
        return synthesize_hardware_telemetry_node(
            index=index,
            context_ring=context_ring,
            context_topic=context_topic,
            hex_q=hex_q,
            hex_r=hex_r,
            z_layer=z_layer,
            uma_utilization=uma_utilization,
            ambient_temp_c=ambient_temp_c,
            vital_hp=vital_hp,
            expansion_hint=expansion_hint,
        )
    if target_lib == "robotics_mlops_edge_lib":
        return synthesize_robotics_mlops_node(
            index=index,
            context_ring=context_ring,
            context_topic=context_topic,
            hex_q=hex_q,
            hex_r=hex_r,
            uma_utilization=uma_utilization,
            ambient_temp_c=ambient_temp_c,
            vital_hp=vital_hp,
            expansion_hint=expansion_hint,
        )
    return synthesize_editorial_community_node(
        index=index,
        context_ring=context_ring,
        context_topic=context_topic,
        hex_q=hex_q,
        hex_r=hex_r,
        phi_ratio=phi_ratio,
        vital_hp=vital_hp,
        expansion_hint=expansion_hint,
    )


def list_content_libraries() -> Dict[str, Any]:
    """List all registered modular node-based content libraries and sample imports."""
    libs_out: List[Dict[str, Any]] = []
    for spec in CONTENT_LIBRARY_SPECS.values():
        libs_out.append(
            {
                "library_id": spec.library_id,
                "title": spec.title,
                "domain_focus": spec.domain_focus,
                "module_path": spec.module_path,
                "default_evidence_tag": spec.default_evidence_tag,
                "description": spec.description,
                "python_import_example": f"from {spec.module_path} import *",
            }
        )
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "library_count": len(libs_out),
        "libraries": libs_out,
        "round_robin_aliases": ["all", "auto", "multi_lib_round_robin"],
    }


__all__ = [
    "CONTENT_LIBRARY_SPECS",
    "ContentLibrarySpec",
    "LIBRARY_ORDER",
    "list_content_libraries",
    "synthesize_affiliate_funnel_node",
    "synthesize_editorial_community_node",
    "synthesize_game_biome_combat_node",
    "synthesize_hardware_telemetry_node",
    "synthesize_node_content",
    "synthesize_robotics_mlops_node",
]
