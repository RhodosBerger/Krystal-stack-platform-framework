#!/usr/bin/env python3
"""
KRYSTAL STACK // CROSS-MODULE INTEGRATION STRUCTURES & LEGACY TRACE REINTERPRETER
==================================================================================
Provides concrete, strongly-typed structures spanning multiple Krystal Stack packages
(`src/python/*`, `wsl_bridge/*`, `krystal_kernel/*`, `projects/*`, `dist/*`) and
reinterprets older legacy code traces into current KSPP v1 standards:
  - 128B zero-copy binary alignment (`FRAME_SIZE_BYTES == 128`)
  - Constitutional invariants (`VITAL_MAX_HP == 6`, `UMA < 0.78`, `T <= 75.0 C`)
  - Explicit `ContractViolation` (`Delta S == 0` on breach, zero bare `assert`s)
  - Provenance-vs-Execution separation & Purposeful Taxonomy Logging
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    FRAME_SIZE_BYTES,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    VALID_LOG_PURPOSES,
    VALID_TAXONOMY_KERNELS,
    emit_purposeful_taxonomy_log,
    fetch_codebase_distribution_requirements,
    validate_and_export_tuner_config,
)
from projects.last_tribe_vulkan_hybrid_showcase.platform_peak_assets import FRAME_STRUCT_128B
from src.python.krystal_sdk import Phase as LegacySdkPhase, State as LegacySdkState


if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


@dataclass(frozen=True)
class CrossModuleIntegrationContract:
    """Typed cross-package integration edge linking legacy/core modules to active bridges."""

    integration_id: str
    source_module: str
    source_symbol: str
    target_module: str
    target_symbol_or_route: str
    taxonomy_kernel: str
    purpose_id: str
    kspp_principles: Tuple[str, ...]
    reinterpretation_status: str  # REINTERPRETED_ACTIVE | BRIDGE_READY | LEGACY_DRIFT_DETECTED
    vital_max_hp: int = VITAL_MAX_HP

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


LEGACY_PHASE_TO_PRESET: Dict[LegacySdkPhase, Dict[str, Any]] = {
    LegacySdkPhase.SOLID: {
        "preset_id": "THERMAL_SAFE_CPU_VNNI",
        "openvino_device": "CPU",
        "openvino_hint": "LATENCY",
        "allocator_mode": "ARENA_BUMP_ZERO_FREE",
        "uma_ceiling": 0.62,
        "thermal_limit_c": 68.0,
    },
    LegacySdkPhase.LIQUID: {
        "preset_id": "SHADOW_COMPUTE_PEAK",
        "openvino_device": "GPU",
        "openvino_hint": "LATENCY",
        "allocator_mode": "MIMALLOC_THREAD_LOCAL_ARENA",
        "uma_ceiling": 0.70,
        "thermal_limit_c": 72.0,
    },
    LegacySdkPhase.GAS: {
        "preset_id": "UBUNTU_VIRTOS_SHM_RING",
        "openvino_device": "CPU",
        "openvino_hint": "THROUGHPUT",
        "allocator_mode": "DEV_SHM_128B_SPSC_THP",
        "uma_ceiling": 0.74,
        "thermal_limit_c": 74.0,
    },
    LegacySdkPhase.PLASMA: {
        "preset_id": "THERMAL_SAFE_CPU_VNNI",
        "openvino_device": "CPU",
        "openvino_hint": "LATENCY",
        "allocator_mode": "ARENA_BUMP_ZERO_FREE",
        "uma_ceiling": 0.58,
        "thermal_limit_c": 65.0,
    },
}


def build_cross_module_integration_fabric() -> Dict[str, Any]:
    """Build the verified map of module-spanning integration contracts across the codebase."""
    contracts: List[CrossModuleIntegrationContract] = [
        CrossModuleIntegrationContract(
            integration_id="INT_SDK_TO_OPENVINO_GRAPHQL",
            source_module="src/python/krystal_sdk.py",
            source_symbol="Phase, State, MicroLearner",
            target_module="projects/last_tribe_vulkan_hybrid_showcase/openvino_telemetry_graphql_layer.py",
            target_symbol_or_route="/api/showcase/graphql",
            taxonomy_kernel="int8_dot",
            purpose_id="PURPOSE_TRANSMUTE_IPC",
            kspp_principles=("P2", "P4", "P10"),
            reinterpretation_status="REINTERPRETED_ACTIVE",
        ),
        CrossModuleIntegrationContract(
            integration_id="INT_WSL_DAEMON_TO_C11_COOP",
            source_module="wsl_bridge/bridge_daemon.py",
            source_symbol="WSL_UNIX_SOCKET / WINDOWS_HOST_URL",
            target_module="projects/last_tribe_vulkan_hybrid_showcase/openvino_telemetry_graphql_layer.py",
            target_symbol_or_route="probe_and_compile_wsl_c11_abi -> /api/showcase/windows_cooperation",
            taxonomy_kernel="mem_stream",
            purpose_id="PURPOSE_TRANSMUTE_IPC",
            kspp_principles=("P1", "P2", "P7"),
            reinterpretation_status="REINTERPRETED_ACTIVE",
        ),
        CrossModuleIntegrationContract(
            integration_id="INT_TRUST_INSPECTOR_TO_CSDT_PROMOTION",
            source_module="src/python/native_binary_trust_inspector.py",
            source_symbol="provenance_verified != execution_trusted",
            target_module="krystal_kernel/claim_promotion_protocol.py",
            target_symbol_or_route="ClaimPromotionReceipt -> /api/showcase/distribution_theory",
            taxonomy_kernel="branch_heavy",
            purpose_id="PURPOSE_DISTRIBUTION_GATE",
            kspp_principles=("P4", "P9", "P10"),
            reinterpretation_status="BRIDGE_READY",
        ),
        CrossModuleIntegrationContract(
            integration_id="INT_CONVOY_TO_OS_LANGUAGE_PACK",
            source_module="projects/last_tribe_vulkan_hybrid_showcase/lost_heaven_scenarios.py",
            source_symbol="LostHeavenConvoySession / CONVOY_ROUTES",
            target_module="projects/last_tribe_vulkan_hybrid_showcase/logistics_os_language_pack.py",
            target_symbol_or_route="discover_os_features_as_language_pack -> /api/showcase/logistics_language_pack",
            taxonomy_kernel="mem_stream",
            purpose_id="PURPOSE_LOGISTICS_DISPATCH",
            kspp_principles=("P3", "P5", "P8"),
            reinterpretation_status="REINTERPRETED_ACTIVE",
        ),
        CrossModuleIntegrationContract(
            integration_id="INT_SCENE_PRESETS_TO_F32_SLAB_MANIFEST",
            source_module="krystal_kernel/scene_constructor_presets.py",
            source_symbol="ALL_PRESETS + dist/taxonomy_hybrid_runtime/runtime_manifest.json",
            target_module="projects/last_tribe_vulkan_hybrid_showcase/platform_peak_assets.py",
            target_symbol_or_route="build_packed_instanced_float32_slab -> GraphQL sceneBindings",
            taxonomy_kernel="fp32_poly",
            purpose_id="PURPOSE_CLOCK_ACTUATION",
            kspp_principles=("P2", "P3", "P8"),
            reinterpretation_status="REINTERPRETED_ACTIVE",
        ),
    ]

    for c in contracts:
        if c.taxonomy_kernel not in VALID_TAXONOMY_KERNELS or c.purpose_id not in VALID_LOG_PURPOSES:
            raise ContractViolation(
                f"Integration {c.integration_id} has invalid taxonomy or purpose",
                violation_code="ERR_INTEGRATION_CONTRACT",
            )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "integration_count": len(contracts),
        "contracts": [c.to_dict() for c in contracts],
    }


def reinterpret_legacy_sdk_state(
    legacy_phase: LegacySdkPhase,
    legacy_state: LegacySdkState,
) -> Dict[str, Any]:
    """Reinterpret an unguarded src/python/krystal_sdk.py Phase+State into a KSPP v1 128B frame."""
    mem_val = float(legacy_state.values.get("mem", legacy_state.values.get("uma", 0.35)))
    cpu_val = float(legacy_state.values.get("cpu", 0.40))
    temp_val = float(legacy_state.values.get("temp_c", 64.0))

    if not math.isfinite(mem_val) or mem_val < 0.0 or mem_val >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"Legacy SDK memory {mem_val} violates UMA < {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
            violation_code="ERR_LEGACY_UMA_VETO",
        )
    if not math.isfinite(temp_val) or temp_val > ARRHENIUS_MAX_TEMP_C:
        raise ContractViolation(
            f"Legacy SDK temp {temp_val} C exceeds Arrhenius limit {ARRHENIUS_MAX_TEMP_C} C (Delta S = 0)",
            violation_code="ERR_LEGACY_THERMAL_VETO",
        )

    preset_cfg = dict(LEGACY_PHASE_TO_PRESET[legacy_phase])
    preset_cfg["id"] = f"REINTERPRETED_{legacy_phase.name}"
    preset_cfg["vital_max_hp"] = VITAL_MAX_HP
    validated = validate_and_export_tuner_config(preset_cfg)

    vec = [float(x) for x in legacy_state.to_vector()[:8]]
    while len(vec) < 8:
        vec.append(0.0)

    seq_id = int(legacy_state.timestamp * 1000) & 0xFFFFFFFFFFFFFFFF
    packed_128b = FRAME_STRUCT_128B.pack(
        b"KRYSTAL_LEGACY01",
        seq_id,
        vec[0],
        vec[1],
        vec[2],
        vec[3],
        vec[4],
        vec[5],
        vec[6],
        vec[7],
        b"\x00" * 40,
    )

    log_entry = emit_purposeful_taxonomy_log(
        purpose_id="PURPOSE_TRANSMUTE_IPC",
        taxonomy_kernel="int8_dot" if preset_cfg["openvino_device"] == "CPU" else "fp32_poly",
        source_domain=f"LegacySDK.{legacy_phase.name}",
        target_domain=f"KSPP.{validated['config']['id']}",
        grid_coord=(round(cpu_val * 10), round(mem_val * 10)),
        uma_utilization=mem_val,
        temp_celsius=temp_val,
        evidence_class="DERIVED",
        payload_summary={"legacy_keys": sorted(legacy_state.values.keys()), "frame_bytes": len(packed_128b)},
    )

    return {
        "status": "REINTERPRETED",
        "vital_max_hp": VITAL_MAX_HP,
        "legacy_phase": legacy_phase.name,
        "packed_frame_bytes": len(packed_128b),
        "validated_modern_config": validated["config"],
        "env_exports": validated["env_exports"],
        "taxonomy_log": log_entry,
    }


def audit_legacy_code_traces() -> Dict[str, Any]:
    """Inspect real legacy artifacts across the repo and classify reinterpretation requirements."""
    repo_root = Path(__file__).resolve().parents[2]
    reqs = fetch_codebase_distribution_requirements()

    traces: List[Dict[str, Any]] = [
        {
            "artifact": "pyproject.toml",
            "legacy_trace": "Description states '192B Zero-Copy IPC'; 'openvino' missing from dependencies",
            "modern_standard": f"FRAME_SIZE_BYTES == {FRAME_SIZE_BYTES} + declared optional inference=['openvino>=2026.4']",
            "status": "DRIFT_DETECTED" if reqs["pyproject_declares_192b"] or not reqs["pyproject_declares_openvino"] else "ALIGNED",
        },
        {
            "artifact": "src/python/krystal_sdk.py",
            "legacy_trace": "Unguarded Phase/State dict & random.gauss() MicroLearner without UMA/Thermal/HP gates",
            "modern_standard": "reinterpret_legacy_sdk_state() -> 128B struct + ContractViolation (Delta S = 0)",
            "status": "REINTERPRETED_VIA_ADAPTER",
        },
        {
            "artifact": "wsl_bridge/bridge_daemon.py",
            "legacy_trace": "Static 2026-10-01 Unix socket daemon with silent try/except fallback flags",
            "modern_standard": "WSL_UTF8=1 + GCC 15.2.0 C11 128B ABI compiler + Windows Cooperation Resource Matrix",
            "status": "REINTERPRETED_VIA_ADAPTER",
        },
        {
            "artifact": "krystal-vino/core/Cargo.toml",
            "legacy_trace": "Commented out `openvino = \"0.4\"` dependency",
            "modern_standard": "Bind directly to verified openvino_c.dll / libopenvino_c.so under P2 128B ABI",
            "status": "DRIFT_DETECTED" if reqs["cargo_openvino_commented"] else "ALIGNED",
        },
        {
            "artifact": "legacy_docs/*.md",
            "legacy_trace": f"{reqs['legacy_doc_count']} historical markdown specs predating KSPP v1 & CSDT",
            "modern_standard": "Supersede with KRYSTAL_PRINCIPLES_MERGE_STUDY_AND_PLAN.md & GraphQL schema introspection",
            "status": "ARCHIVE_INDEX_RECOMMENDED",
        },
    ]

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "repo_root": str(repo_root),
        "trace_count": len(traces),
        "traces": traces,
        "cross_module_fabric": build_cross_module_integration_fabric(),
        "ts_epoch_ms": int(time.time() * 1000),
    }
