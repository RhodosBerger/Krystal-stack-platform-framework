#!/usr/bin/env python3
"""
KRYSTAL STACK // UNIFIED THEORY GAME MECHANICS PROOF-OF-CONCEPT & OSS INTEGRATOR
================================================================================
Demonstrates a complete runnable Game Mechanics PoC synthesizing all Krystal formal theories:
  1. Control Barrier Functions (CBF) + Bidirectional Lenses (`Render(S) != S`, `Delta S == 0` on breach)
  2. Min-Plus Network Calculus tick delay/backlog bounds on 128B SPSC & OpenVINO buses
  3. Continuous Spatial Field + 5-Plane Biome Physics (`KBHA v1` + `SpatialFieldSurfacePatternIO`)
  4. Asymmetric 12-Frame Dwell Hysteresis + Thermal Self-Healing (`AsymmetricHysteresisGovernor`)
  5. Community & Open-Source Integration Analyzer scanning live `krystal_web_hub/godot_assets/*.obj`
     with MIT/CC0 auto-eligibility vs Apache-2.0 audit gating (`community_showcase_integrator.py`).

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78, T <= 75.0 C
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    FRAME_SIZE_BYTES,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.biome_environment_interpreter import (
    interpret_biome_environment,
)
from projects.last_tribe_vulkan_hybrid_showcase.derived_game_pattern_io_modules import (
    MomentumSurgeTelemetryIO,
    SpatialFieldSurfacePatternIO,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)
from projects.last_tribe_vulkan_hybrid_showcase.pattern_algorithm_abstractions import (
    RenderHysteresisGovernorAdapter,
    ShadowMultiplexerAdapter,
    ThermalSelfHealingAdapter,
)


if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


@dataclass(frozen=True)
class GameEntityState:
    """Authoritative tactical game-state slice (never directly owned by UI projection)."""

    unit_id: str
    biome_id: str
    q: int
    r: int
    vital_hp: int
    combo_chain: int
    uma_utilization: float
    ambient_temp_c: float
    dwell_frames: int
    render_profile_id: str
    vital_max_hp: int = VITAL_MAX_HP

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GameControlBarrierLens:
    """
    Bidirectional Categorical Lens + Discrete-Time Control Barrier Function (CBF):
      - `get(state)` emits a pure read-only visual projection (`Render(S) != S`).
      - `put(state, action)` checks CBF barrier $h(x) = min(hp/6, (0.78 - uma)/0.78, (75 - T)/75)$
        before committing; invalid/unsafe actions abort cleanly with `ContractViolation` (`Delta S == 0`).
    """

    @staticmethod
    def barrier_margin(state: GameEntityState) -> float:
        hp_term = state.vital_hp / float(VITAL_MAX_HP)
        uma_term = (UMA_SATURATION_THRESHOLD - state.uma_utilization) / UMA_SATURATION_THRESHOLD
        temp_term = (ARRHENIUS_MAX_TEMP_C - state.ambient_temp_c) / ARRHENIUS_MAX_TEMP_C
        return round(min(hp_term, uma_term, temp_term), 4)

    @classmethod
    def get(cls, state: GameEntityState, biome_env: Dict[str, Any]) -> Dict[str, Any]:
        """Pure projection (`Render(S) != S`): visual HUD telemetry slice."""
        return {
            "projection_invariant": "Render(S) != S",
            "unit_id": state.unit_id,
            "hp_pips": f"{state.vital_hp}/{VITAL_MAX_HP}",
            "barrier_h": cls.barrier_margin(state),
            "biome_title": biome_env["biome_identity"]["lexicon_title"],
            "shader_hint": biome_env["architecture_planes"]["L5_visual_projection"]["atmospheric_shader_hint"],
            "kelvin": biome_env["architecture_planes"]["L5_visual_projection"]["kelvin_lighting"],
        }

    @classmethod
    def put(
        cls,
        state: GameEntityState,
        *,
        delta_q: int = 0,
        delta_r: int = 0,
        incoming_dmg: int = 0,
        heal_hp: int = 0,
        uma_delta: float = 0.0,
        alpha_decay: float = 0.45,
    ) -> GameEntityState:
        """Forward-invariant CBF gate validating state transition."""
        next_hp = state.vital_hp - int(incoming_dmg) + int(heal_hp)
        next_uma = round(state.uma_utilization + float(uma_delta), 4)
        if not math.isfinite(next_uma) or next_uma < 0.0 or next_uma >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"CBF UMA Barrier breached: {next_uma} >= {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
                violation_code="ERR_CBF_UMA",
            )
        if next_hp < 0 or next_hp > VITAL_MAX_HP:
            raise ContractViolation(
                f"CBF Vital HP Barrier breached: {next_hp} outside [0, {VITAL_MAX_HP}] (Delta S = 0)",
                violation_code="ERR_CBF_HP",
            )

        candidate = GameEntityState(
            unit_id=state.unit_id,
            biome_id=state.biome_id,
            q=state.q + int(delta_q),
            r=state.r + int(delta_r),
            vital_hp=next_hp,
            combo_chain=state.combo_chain + (1 if incoming_dmg == 0 else 0),
            uma_utilization=next_uma,
            ambient_temp_c=state.ambient_temp_c,
            dwell_frames=state.dwell_frames + 1,
            render_profile_id=state.render_profile_id,
        )
        h_prev = cls.barrier_margin(state)
        h_next = cls.barrier_margin(candidate)
        if h_next < (1.0 - alpha_decay) * h_prev and next_hp < state.vital_hp:
            # Permit bounded combat damage only while barrier strictly remains >= 0
            if h_next <= 0.0:
                raise ContractViolation(
                    f"CBF Safety Decay violated: h_next={h_next} <= 0 (Delta S = 0)",
                    violation_code="ERR_CBF_BARRIER_COLLAPSE",
                )
        return candidate


class MinPlusNetworkCalculusBus:
    """Computes deterministic worst-case tick queue delay (D_max) and backlog (B_max) over 128B SPSC."""

    @staticmethod
    def evaluate_frame_bounds(
        arrival_packets_per_tick: int = 4,
        ipc_pack_ms: float = 0.0992,
        openvino_infer_ms: float = 0.074,
        slab_pack_ms: float = 0.0097,
        target_frame_budget_ms: float = 16.6667,
    ) -> Dict[str, Any]:
        if arrival_packets_per_tick <= 0:
            raise ContractViolation("arrival_packets_per_tick must be > 0", violation_code="ERR_KPN_ARRIVAL")
        per_packet_service_ms = ipc_pack_ms + openvino_infer_ms + slab_pack_ms
        worst_case_delay_ms = round(arrival_packets_per_tick * per_packet_service_ms, 4)
        max_backlog_bytes = arrival_packets_per_tick * FRAME_SIZE_BYTES
        headroom_pct = round(max(0.0, (1.0 - (worst_case_delay_ms / target_frame_budget_ms)) * 100.0), 2)
        return {
            "theory": "Min-Plus Network Calculus + KPN Bounded Tick",
            "arrival_packets_per_tick": arrival_packets_per_tick,
            "per_packet_service_ms": round(per_packet_service_ms, 4),
            "worst_case_delay_d_max_ms": worst_case_delay_ms,
            "max_backlog_b_max_bytes": max_backlog_bytes,
            "frame_budget_60hz_ms": target_frame_budget_ms,
            "free_gpu_physics_headroom_pct": headroom_pct,
        }


BIOME_COMMUNITY_ASSET_BINDING: Dict[str, str] = {
    "TECHNO_MYTHIC_CITADEL": "hero_crystal_valkyrie.obj",
    "TATRA_BASALT_RIFT": "cc0_kaykit_barbarian.obj",
    "DANUBE_AMBER_MARSH": "cc0_kaykit_mage.obj",
    "NOIR_NEON_UNDERGROUND": "cc0_kaykit_rogue_hooded.obj",
    "FAIRYWOOD_RELAY_GROVE": "biomorphic_tree_of_life.obj",
    "SOLAR_SHARD_DUNE": "cc0_kaykit_knight.obj",
}


def run_unified_game_mechanics_poc_step(
    biome_id: str = "TATRA_BASALT_RIFT",
    system_id: str = "OHM_CONDUIT_SURGE",
    vital_hp: int = 6,
    uma_utilization: float = 0.45,
    ambient_temp_c: float = 65.0,
    delta_q: int = 1,
    delta_r: int = 0,
    incoming_dmg: int = 1,
) -> Dict[str, Any]:
    """Execute one unified proof-of-concept game turn across all formal theories and abstractions."""
    initial = GameEntityState(
        unit_id="UNIT_VANGUARD_01",
        biome_id=biome_id,
        q=0,
        r=0,
        vital_hp=vital_hp,
        combo_chain=2,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        dwell_frames=4,
        render_profile_id="RENDER_BALANCED_UMA",
    )
    next_state = GameControlBarrierLens.put(
        initial,
        delta_q=delta_q,
        delta_r=delta_r,
        incoming_dmg=incoming_dmg,
    )

    biome_env = interpret_biome_environment(
        biome_id=next_state.biome_id,
        q=next_state.q,
        r=next_state.r,
        uma_utilization=next_state.uma_utilization,
        ambient_temp_c=next_state.ambient_temp_c,
        vital_hp=next_state.vital_hp,
    )
    surface_fx = SpatialFieldSurfacePatternIO.evaluate_surface(
        system_id=system_id,
        q=next_state.q,
        r=next_state.r,
        biome="GLACIER" if biome_id == "TATRA_BASALT_RIFT" else "TOXIC_SWAMP",
    )
    surge_fx = MomentumSurgeTelemetryIO.compute_surge(
        combo_chain=next_state.combo_chain,
        player_hp=next_state.vital_hp,
        frame_time_ms=16.6,
    )

    mux = ShadowMultiplexerAdapter().select_execution_lane(next_state.uma_utilization, next_state.ambient_temp_c)
    heal = ThermalSelfHealingAdapter().diagnose_and_remediate(next_state.uma_utilization, next_state.ambient_temp_c)
    lod = RenderHysteresisGovernorAdapter().step_governor(
        next_state.render_profile_id,
        next_state.uma_utilization,
        60.0 if mux["delta_s_allowed"] else 26.0,
        next_state.dwell_frames,
    )
    net_calc = MinPlusNetworkCalculusBus.evaluate_frame_bounds(arrival_packets_per_tick=4)
    lens_view = GameControlBarrierLens.get(next_state, biome_env)

    # Derived Horowitz energy calculation (dramatically lower when L2/L3 resident)
    estimated_dram_misses = 2 if mux["worker_threads"] == 4 else 12
    derived_energy_nj = round(estimated_dram_misses * 1500.0 + 64 * 25.0, 1)

    emit_purposeful_taxonomy_log(
        purpose_id="PURPOSE_LOGISTICS_DISPATCH",
        taxonomy_kernel=biome_env["architecture_planes"]["L2_hardware_placement"]["taxonomy_kernel"],
        source_domain=f"GamePoC.{biome_id}",
        target_domain=f"OpenVINO.{biome_env['architecture_planes']['L2_hardware_placement']['active_openvino_device']}",
        grid_coord=(next_state.q, next_state.r),
        uma_utilization=next_state.uma_utilization,
        temp_celsius=next_state.ambient_temp_c,
        evidence_class="PATTERN_CANDIDATE",
        payload_summary={"system_id": system_id, "cbf_h": lens_view["barrier_h"]},
        reject_on_breach=False,
    )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "evidence_status": "PATTERN_CANDIDATE",
        "entity_state_committed": next_state.to_dict(),
        "lens_hud_projection": lens_view,
        "biome_environment": biome_env,
        "gameplay_mechanics": {"surface_fx": surface_fx, "momentum_surge": surge_fx},
        "runtime_control": {"shadow_mux": mux, "self_healing": heal, "lod_hysteresis": lod},
        "network_calculus_bounds": net_calc,
        "horowitz_energy_model": {
            "evidence_level": "DERIVED",
            "estimated_step_energy_nj": derived_energy_nj,
            "note": "Derived L1 (25pJ) vs DRAM (1500pJ) estimate; requires physical power meter for J measurement.",
        },
        "bound_community_mesh": BIOME_COMMUNITY_ASSET_BINDING.get(biome_id, "hex_tile.obj"),
    }


def calculate_oss_and_community_integration_plan() -> Dict[str, Any]:
    """Scan local community OBJ assets & quantitatively calculate OSS integration paths & license gates."""
    repo_root = Path(__file__).resolve().parents[2]
    assets_dir = repo_root / "krystal_web_hub" / "godot_assets"
    objs = sorted(assets_dir.glob("*.obj")) if assets_dir.is_dir() else []
    cc0_objs = [p for p in objs if p.name.startswith("cc0_")]

    total_kb = round(sum(p.stat().st_size for p in objs) / 1024.0, 2)
    cc0_kb = round(sum(p.stat().st_size for p in cc0_objs) / 1024.0, 2)

    mem = psutil.virtual_memory()
    safe_ram_ceiling_bytes = int(mem.total * UMA_SATURATION_THRESHOLD)
    free_headroom_mb = round(max(0.0, (safe_ram_ceiling_bytes - mem.used) / (1024**2)), 2)

    # Quantitative package evaluation matching community_showcase_integrator.py licensing gate
    oss_candidates: List[Dict[str, Any]] = [
        {
            "package": "KayKit CC0 3D Character Meshes (local godot_assets/cc0_*.obj)",
            "license": "CC0-1.0",
            "gate_policy": "AUTO_ELIGIBLE",
            "host_status": f"PRESENT_ON_DISK ({len(cc0_objs)} meshes, {cc0_kb} KB)",
            "integration_query": "trimesh.load -> build_packed_instanced_float32_slab (64B/instance)",
            "estimated_ram_footprint_mb": round(cc0_kb / 1024.0, 3),
            "frame_prep_impact_ms": 0.0097,
        },
        {
            "package": "Vulkan Memory Allocator (vk_mem_alloc.h in VulkanSDK 1.4.357.0)",
            "license": "MIT",
            "gate_policy": "AUTO_ELIGIBLE",
            "host_status": "PRESENT_IN_VULKAN_SDK",
            "integration_query": "vkCreateBuffer + VMA pool sub-allocation for MultiMesh/USM frames",
            "estimated_ram_footprint_mb": 2.0,
            "frame_prep_impact_ms": 0.05,
        },
        {
            "package": "mimalloc (Microsoft Research Thread-Local Allocator)",
            "license": "MIT",
            "gate_policy": "AUTO_ELIGIBLE",
            "host_status": "ECOSYSTEM_CANDIDATE (Cargo.toml #[global_allocator] / LD_PRELOAD WSL2)",
            "integration_query": "cargo add mimalloc -> bind into rust/epistemic_runtime + src/rust-bot",
            "estimated_ram_footprint_mb": 4.0,
            "frame_prep_impact_ms": 0.02,
        },
        {
            "package": "Godot Jolt Physics Engine",
            "license": "MIT",
            "gate_policy": "AUTO_ELIGIBLE",
            "host_status": "COMPATIBLE_WITH_GODOT_PROJECT (godot_project/project.godot)",
            "integration_query": "Godot 4 physics_engine/3d=Jolt + 64B MultiMesh batch transform sync",
            "estimated_ram_footprint_mb": 24.0,
            "frame_prep_impact_ms": 0.4,
        },
        {
            "package": "Eclipse iceoryx2 Zero-Copy IPC",
            "license": "Apache-2.0",
            "gate_policy": "AUDIT_GATE_REQUIRED",
            "host_status": "ECOSYSTEM_CANDIDATE (/dev/shm POSIX + Windows)",
            "integration_query": "Publish 128B ZeroCopyContractFrame over zero-copy pub/sub samples",
            "estimated_ram_footprint_mb": 16.0,
            "frame_prep_impact_ms": 0.05,
        },
        {
            "package": "Google DeepMind MuJoCo / Rapier Physics (Sim-to-Real Robotics)",
            "license": "Apache-2.0",
            "gate_policy": "AUDIT_GATE_REQUIRED",
            "host_status": "ECOSYSTEM_CANDIDATE (pip install mujoco / cargo rapier3d)",
            "integration_query": "MjData joint state -> GameControlBarrierLens.put() -> OpenVINO policy",
            "estimated_ram_footprint_mb": 48.0,
            "frame_prep_impact_ms": 0.8,
        },
    ]

    total_mit_cc0_ram_mb = round(
        sum(c["estimated_ram_footprint_mb"] for c in oss_candidates if c["gate_policy"] == "AUTO_ELIGIBLE"),
        2,
    )
    total_all_ram_mb = round(sum(c["estimated_ram_footprint_mb"] for c in oss_candidates), 2)

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "community_assets_on_disk": {
            "godot_assets_dir": str(assets_dir),
            "total_obj_count": len(objs),
            "total_obj_kb": total_kb,
            "cc0_mesh_count": len(cc0_objs),
            "cc0_mesh_kb": cc0_kb,
            "cc0_files": [p.name for p in cc0_objs],
        },
        "host_headroom_analysis": {
            "uma_ceiling": UMA_SATURATION_THRESHOLD,
            "safe_headroom_before_078_mb": free_headroom_mb,
            "auto_eligible_mit_cc0_ram_mb": total_mit_cc0_ram_mb,
            "full_stack_with_apache_audit_ram_mb": total_all_ram_mb,
            "fits_within_safe_uma_headroom": total_all_ram_mb < free_headroom_mb,
        },
        "oss_integration_matrix": oss_candidates,
    }
