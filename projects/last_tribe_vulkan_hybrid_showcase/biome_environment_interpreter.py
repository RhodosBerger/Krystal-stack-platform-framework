#!/usr/bin/env python3
"""
KRYSTAL STACK // ADVANCED BIOME ENVIRONMENT INTERPRETER & 5-PLANE ARCHITECTURE
===============================================================================
Transforms static/cataloged biome patterns (`BIOME_CATALOG`, `HexHslSpectrumPatternIO`,
`PRESET_OPENWORLD_BIOME_8K`, `CONVOY_ROUTES`, and SPIR-V taxonomy kernels) into advanced,
physically-grounded multi-plane environment interpretations:

  Plane L1 — Chromatic, Acoustic & Impedance Field (`HexHslSpectrumPatternIO` + Ohm/Thermal slope)
  Plane L2 — Hardware-Coupled Memory & Compute Placement (OpenVINO CPU/GPU, 4-core affinity, 64B slabs)
  Plane L3 — Ecological & Logistics Mutualism Automata (Totem energy loops, convoy routing, crop/relay cadence)
  Plane L4 — Formal Constitutional Guardrail (`VITAL_MAX_HP == 6`, `UMA < 0.78`, `T <= 75.0 C`, `Delta S == 0`)
  Plane L5 — Passive Visual & GraphQL Projection (`Render(S) != S`, shader/fog/kelvin hints)

Epistemic Status:
  Cross-domain biome syntheses are explicitly typed `PATTERN_CANDIDATE` until telemetry-measured;
  zero bare `assert` statements; invalid state transitions raise `ContractViolation`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    FRAME_SIZE_BYTES,
    HYSTERESIS_UPSCALE_RATIO,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from krystal_kernel.scene_constructor_presets import PRESET_OPENWORLD_BIOME_8K
from projects.last_tribe_vulkan_hybrid_showcase.derived_game_pattern_io_modules import (
    HexHslSpectrumPatternIO,
)
from projects.last_tribe_vulkan_hybrid_showcase.lost_heaven_scenarios import CONVOY_ROUTES
from projects.last_tribe_vulkan_hybrid_showcase.ml_decision_tensor_director import (
    ALLOWED_HEURISTIC_NUMERICS,
    BIOME_CATALOG,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)


if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


@dataclass(frozen=True)
class BiomePhysicsSignature:
    """Grounded physical & architectural profile synthesizing a cataloged biome into a runtime world."""

    biome_id: str
    environment_archetype: str
    ohm_impedance_base: float
    thermal_offset_c: float
    humidity_osmotic_index: float
    taxonomy_kernel: str
    preferred_openvino_device: str
    preferred_allocator_mode: str
    recommended_worker_threads: int  # Anchored to measured 4-physical-core optimum
    kelvin_lighting: int
    fog_density: float
    atmospheric_shader_hint: str
    ecological_rule: str
    convoy_corridor_preference: str
    pattern_status: str = "PATTERN_CANDIDATE"


BIOME_ARCHITECTURE_PROFILES: Dict[str, BiomePhysicsSignature] = {
    "TECHNO_MYTHIC_CITADEL": BiomePhysicsSignature(
        biome_id="TECHNO_MYTHIC_CITADEL",
        environment_archetype="Synchronized Phase-Locked Relay Acropolis (60 Hz Scanout Core)",
        ohm_impedance_base=0.65,
        thermal_offset_c=1.5,
        humidity_osmotic_index=0.22,
        taxonomy_kernel="fp32_poly",
        preferred_openvino_device="GPU",
        preferred_allocator_mode="MIMALLOC_THREAD_LOCAL_ARENA",
        recommended_worker_threads=4,
        kelvin_lighting=5800,
        fog_density=0.014,
        atmospheric_shader_hint="BRASS_RAYLEIGH_SPECULAR_VSYNC",
        ecological_rule="Phase relay towers harvest scanout-aligned harmonics; excess UMA > 0.70 sheds background AI towers cleanly.",
        convoy_corridor_preference="PRIMARY_CENTRAL_CORRIDOR",
    ),
    "TATRA_BASALT_RIFT": BiomePhysicsSignature(
        biome_id="TATRA_BASALT_RIFT",
        environment_archetype="Geothermal Fractured Conduit Gorge (High Thermal Gradient)",
        ohm_impedance_base=1.35,
        thermal_offset_c=5.5,
        humidity_osmotic_index=0.18,
        taxonomy_kernel="branch_heavy",
        preferred_openvino_device="CPU",
        preferred_allocator_mode="ARENA_BUMP_ZERO_FREE",
        recommended_worker_threads=4,
        kelvin_lighting=4200,
        fog_density=0.028,
        atmospheric_shader_hint="GEOTHERMAL_HEAT_HAZE_BASALT_SHARD",
        ecological_rule="Geothermal vents boost kinetic conduits but raise baseline thermal pressure (+5.5 C); shifts compute from GPU to CPU below 75 C.",
        convoy_corridor_preference="BACKUP_FOUNDRY_BYPASS",
    ),
    "DANUBE_AMBER_MARSH": BiomePhysicsSignature(
        biome_id="DANUBE_AMBER_MARSH",
        environment_archetype="Osmotic Viscous Wetland Basin (Catalytic Buffering Field)",
        ohm_impedance_base=0.92,
        thermal_offset_c=-2.0,
        humidity_osmotic_index=0.84,
        taxonomy_kernel="int8_dot",
        preferred_openvino_device="CPU",
        preferred_allocator_mode="DEV_SHM_128B_SPSC_THP",
        recommended_worker_threads=4,
        kelvin_lighting=4900,
        fog_density=0.046,
        atmospheric_shader_hint="AMBER_CAUSTIC_REFRACTION_VOLUMETRIC",
        ecological_rule="Dense osmotic mist absorbs thermal spikes (-2.0 C) while capping movement vectors via fluid viscosity and INT8 quantization.",
        convoy_corridor_preference="PRIMARY_CENTRAL_CORRIDOR",
    ),
    "NOIR_NEON_UNDERGROUND": BiomePhysicsSignature(
        biome_id="NOIR_NEON_UNDERGROUND",
        environment_archetype="Inductive Sub-Surface Bus Labyrinth (VBlank Shadow Domain)",
        ohm_impedance_base=0.55,
        thermal_offset_c=2.5,
        humidity_osmotic_index=0.41,
        taxonomy_kernel="mem_stream",
        preferred_openvino_device="GPU",
        preferred_allocator_mode="MIMALLOC_THREAD_LOCAL_ARENA",
        recommended_worker_threads=4,
        kelvin_lighting=6600,
        fog_density=0.038,
        atmospheric_shader_hint="RAIN_SLICK_NEON_SSR_OCCLUSION",
        ecological_rule="Inductive leaks power clandestine stealth channels; telemetry traffic routes through 128B zero-copy conduits in shadow windows.",
        convoy_corridor_preference="BACKUP_FOUNDRY_BYPASS",
    ),
    "FAIRYWOOD_RELAY_GROVE": BiomePhysicsSignature(
        biome_id="FAIRYWOOD_RELAY_GROVE",
        environment_archetype="Bio-Photonic Root Topology Sanctuary (Regenerative Mesh)",
        ohm_impedance_base=0.78,
        thermal_offset_c=-3.0,
        humidity_osmotic_index=0.68,
        taxonomy_kernel="int8_dot",
        preferred_openvino_device="CPU",
        preferred_allocator_mode="ARENA_BUMP_ZERO_FREE",
        recommended_worker_threads=1,  # Lowest jitter (0.0238 ms stdev) for tranquil sanctuary cadence
        kelvin_lighting=5200,
        fog_density=0.024,
        atmospheric_shader_hint="SUBSURFACE_BIOLUM_CANOPY_SCATTER",
        ecological_rule="Root sap stabilizes vital health monotonically within VITAL_MAX_HP == 6 under ultra-low 1-thread jitter.",
        convoy_corridor_preference="PRIMARY_CENTRAL_CORRIDOR",
    ),
    "SOLAR_SHARD_DUNE": BiomePhysicsSignature(
        biome_id="SOLAR_SHARD_DUNE",
        environment_archetype="High-Albedo Capacitor Desert (Strict Scarcity & Thermodynamic Budget)",
        ohm_impedance_base=1.45,
        thermal_offset_c=4.0,
        humidity_osmotic_index=0.07,
        taxonomy_kernel="fp32_poly",
        preferred_openvino_device="GPU",
        preferred_allocator_mode="VIRTUALALLOC_LARGE_PAGES_2MB",
        recommended_worker_threads=4,
        kelvin_lighting=6200,
        fog_density=0.019,
        atmospheric_shader_hint="SOLAR_MIRAGE_CAUSTIC_SPECULAR_CREST",
        ecological_rule="Extreme sparsity (+4.0 C, 1.45 Ohm) triggers endurance capacitor gating and LOD compression when UMA exceeds 0.70.",
        convoy_corridor_preference="BACKUP_FOUNDRY_BYPASS",
    ),
}


def interpret_biome_environment(
    biome_id: str,
    q: int = 0,
    r: int = 0,
    elevation: float = 0.25,
    uma_utilization: float = 0.42,
    ambient_temp_c: float = 64.0,
    vital_hp: int = VITAL_MAX_HP,
    wave_psi: float = 0.18,
) -> Dict[str, Any]:
    """Synthesize a 5-plane advanced architectural environment interpretation from a cataloged biome."""
    catalog_map = {b["biome_id"]: b for b in BIOME_CATALOG}
    if biome_id not in catalog_map or biome_id not in BIOME_ARCHITECTURE_PROFILES:
        raise ContractViolation(
            f"Unknown biome_id={biome_id}; valid biomes={sorted(catalog_map)}",
            violation_code="ERR_BIOME_UNKNOWN",
        )
    if not math.isfinite(uma_utilization) or uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"uma_utilization={uma_utilization} violates < {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
            violation_code="ERR_BIOME_UMA_CEILING",
        )
    if not math.isfinite(ambient_temp_c) or ambient_temp_c < -40.0 or ambient_temp_c > ARRHENIUS_MAX_TEMP_C:
        raise ContractViolation(
            f"ambient_temp_c={ambient_temp_c} exceeds safe limit {ARRHENIUS_MAX_TEMP_C} C (Delta S = 0)",
            violation_code="ERR_BIOME_THERMAL_VETO",
        )
    if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
        raise ContractViolation(
            f"vital_hp={vital_hp} violates constitutional range [0, {VITAL_MAX_HP}] (Delta S = 0)",
            violation_code="ERR_BIOME_VITAL_HP",
        )

    cat = catalog_map[biome_id]
    sig = BIOME_ARCHITECTURE_PROFILES[biome_id]
    heur = ALLOWED_HEURISTIC_NUMERICS[cat["default_heuristic"]]

    # Plane L1: Spatial hex chroma & dynamic environmental field
    chroma = HexHslSpectrumPatternIO.transform(q=q, r=r, elevation=elevation, wave_psi=wave_psi)
    effective_temp_c = round(min(ARRHENIUS_MAX_TEMP_C, ambient_temp_c + max(0.0, sig.thermal_offset_c)), 2)
    hysteresis_downscaled = uma_utilization >= HYSTERESIS_UPSCALE_RATIO or effective_temp_c >= (ARRHENIUS_MAX_TEMP_C - 2.5)

    # Plane L2: Hardware execution tier adaptation (respects thermal & UMA hysteresis)
    active_ov_device = "CPU" if hysteresis_downscaled else sig.preferred_openvino_device
    lod_budget = max(1, PRESET_OPENWORLD_BIOME_8K.lod_levels - (1 if hysteresis_downscaled else 0))
    instance_density_budget = int(PRESET_OPENWORLD_BIOME_8K.target_instances * (0.6 if hysteresis_downscaled else 1.0))
    slab_bytes_budget = instance_density_budget * 64

    # Plane L3: Logistics convoy corridor & ecological mutualism
    corridor_key = "BACKUP_FOUNDRY_BYPASS" if hysteresis_downscaled else sig.convoy_corridor_preference
    corridor_stops = list(CONVOY_ROUTES[corridor_key])

    # Plane L4: Record traceable purposeful log
    log_entry = emit_purposeful_taxonomy_log(
        purpose_id="PURPOSE_LOGISTICS_DISPATCH",
        taxonomy_kernel=sig.taxonomy_kernel,
        source_domain=f"Biome.{biome_id}",
        target_domain=f"OpenVINO.{active_ov_device}",
        grid_coord=(q, r),
        uma_utilization=uma_utilization,
        temp_celsius=effective_temp_c,
        evidence_class="PATTERN_CANDIDATE",
        payload_summary={"archetype": sig.environment_archetype, "hysteresis_downscaled": hysteresis_downscaled},
        reject_on_breach=False,
    )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "evidence_status": "PATTERN_CANDIDATE",
        "biome_identity": {
            "biome_id": biome_id,
            "lexicon_title": cat["lexicon_title"],
            "archetype": sig.environment_archetype,
            "totem_name": cat["totem_name"],
            "default_heuristic": {"id": cat["default_heuristic"], "code": heur["code"]},
            "resource_affinity": heur["resource_affinity"],
            "base_sanctuary_guard_rating": cat["base_sanctuary_guard_rating"],
        },
        "architecture_planes": {
            "L1_field_synth": {
                "chroma_hsl": chroma,
                "ohm_impedance": sig.ohm_impedance_base,
                "effective_env_temp_c": effective_temp_c,
                "humidity_osmotic_index": sig.humidity_osmotic_index,
            },
            "L2_hardware_placement": {
                "taxonomy_kernel": sig.taxonomy_kernel,
                "active_openvino_device": active_ov_device,
                "preferred_allocator_mode": sig.preferred_allocator_mode,
                "recommended_worker_threads": sig.recommended_worker_threads,
                "ipc_frame_bytes": FRAME_SIZE_BYTES,
                "lod_levels_active": lod_budget,
                "instanced_object_budget": instance_density_budget,
                "f32_slab_bytes_budget": slab_bytes_budget,
                "hysteresis_downscaled": hysteresis_downscaled,
            },
            "L3_logistics_ecology": {
                "energy_source": cat["energy_source"],
                "material_source": cat["material_source"],
                "ecological_rule": sig.ecological_rule,
                "active_corridor_key": corridor_key,
                "corridor_stops": corridor_stops,
            },
            "L4_formal_guardrail": {
                "authority_model": "Render(S) != S; Kernel Authority Locked",
                "vital_max_hp": VITAL_MAX_HP,
                "uma_utilization": round(uma_utilization, 4),
                "uma_ceiling": UMA_SATURATION_THRESHOLD,
                "arrhenius_ceiling_c": ARRHENIUS_MAX_TEMP_C,
                "taxonomy_log_digest": log_entry["spv_sha256_12"],
            },
            "L5_visual_projection": {
                "kelvin_lighting": sig.kelvin_lighting,
                "fog_density": sig.fog_density,
                "atmospheric_shader_hint": sig.atmospheric_shader_hint,
                "z_fighting_epsilon_m": PRESET_OPENWORLD_BIOME_8K.min_plane_separation_epsilon,
            },
        },
    }


def interpret_all_biome_environments(
    uma_utilization: float = 0.42,
    ambient_temp_c: float = 64.0,
) -> Dict[str, Any]:
    """Build the complete 6-biome architectural atlas grounded in current codebase patterns."""
    interpretations = [
        interpret_biome_environment(
            biome_id=b["biome_id"],
            q=idx - 2,
            r=(idx % 3) - 1,
            elevation=0.15 + idx * 0.12,
            uma_utilization=uma_utilization,
            ambient_temp_c=ambient_temp_c,
        )
        for idx, b in enumerate(BIOME_CATALOG)
    ]
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "evidence_status": "PATTERN_CANDIDATE",
        "architecture_name": "Krystal 5-Plane Biome-Hardware-Ecology Architecture (KBHA v1)",
        "biome_count": len(interpretations),
        "interpretations": interpretations,
    }
