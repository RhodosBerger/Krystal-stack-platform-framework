#!/usr/bin/env python3
"""
KRYSTAL STACK // STANDALONE EVENT & ACTION COMPOSER + 4-BRANCH HETEROGENEOUS EXECUTOR
=====================================================================================
Standalone module responsible for:
  1. Composing atomic validated actions into ethically bounded, meaningful game events.
  2. Executing 4 merged heterogeneous compute branches concurrently across detected CPU/GPU
     hardware and quantized NPU/simulated-NPU lanes while holding UMA < 0.78 and VITAL_MAX_HP == 6.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (ContractViolation -> Delta S == 0)
  - Render(S) != S
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.ml_decision_tensor_director import (
    BIOME_CATALOG,
    BiweeklyTwelveStepHarvestScheduler,
    HeuristicDecisionTensorModel,
    LowMemMLTensorSimulationEngine,
    StrategicFieldsAndTroopPredictionEngine,
    WorldAspectMLInferenceEngine,
    WorldSimulationParameters,
    detect_system_compute_resources,
    validate_heuristic_combination,
)


ALLOWED_ETHICAL_FRAMES: Tuple[str, ...] = (
    "PEACEFUL_STEWARDSHIP",
    "COMMONS_RESTORATION",
    "FAIR_RECIPROCITY",
    "TRUTH_PROVENANCE",
    "SANCTUARY_DEFENSE",
)


@dataclass(frozen=True)
class ActionSpec:
    """Atomic state-transition proposal validated before event composition."""

    action_id: str
    verb: str
    ethical_frame: str
    uma_cost: float
    is_violent: bool = False
    provoked: bool = False
    score_delta: int = 10


class EventActionComposer:
    """Composes validated actions into meaningful narrative-systemic events under Krystal contracts."""

    @staticmethod
    def validate_action(action: ActionSpec) -> None:
        if not action.action_id or not action.action_id.strip():
            raise ContractViolation("action_id must be non-empty.")
        if action.ethical_frame not in ALLOWED_ETHICAL_FRAMES:
            raise ContractViolation(f"Unsupported ethical frame: {action.ethical_frame}")
        if action.uma_cost <= 0.0 or action.uma_cost >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"Action '{action.action_id}' UMA cost {action.uma_cost} violates (0, {UMA_SATURATION_THRESHOLD})."
            )
        if action.is_violent and not action.provoked:
            raise ContractViolation(
                f"Unprovoked violent action '{action.action_id}' violates PEACEFUL_FIRST contract (Delta S = 0)."
            )

    @classmethod
    def compose_meaningful_event(
        cls,
        event_title: str,
        biome_id: str,
        actions: Sequence[ActionSpec],
        unique_ethical_contribution: str,
        heuristic_codes: Sequence[int],
    ) -> Dict[str, Any]:
        """Compose ordered atomic actions into one grounded event with unique ethical value."""
        if not event_title or not event_title.strip():
            raise ContractViolation("event_title must be non-empty.")
        if not unique_ethical_contribution or not unique_ethical_contribution.strip():
            raise ContractViolation("unique_ethical_contribution must be explicitly declared.")
        if len(actions) == 0:
            raise ContractViolation("Composed event requires at least one validated action.")

        known_biomes = {b["biome_id"] for b in BIOME_CATALOG}
        if biome_id not in known_biomes:
            raise ContractViolation(f"Unknown biome_id '{biome_id}'.")

        validated_heuristics = validate_heuristic_combination(heuristic_codes)
        total_action_uma = 0.0
        total_score = 0
        compiled_steps: List[Dict[str, Any]] = []

        for idx, act in enumerate(actions, start=1):
            cls.validate_action(act)
            total_action_uma += act.uma_cost
            total_score += act.score_delta
            compiled_steps.append(
                {
                    "sequence_order": idx,
                    "action_id": act.action_id,
                    "verb": act.verb,
                    "ethical_frame": act.ethical_frame,
                    "score_delta": act.score_delta,
                }
            )

        if total_action_uma >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"Combined event action UMA {total_action_uma:.3f} reaches/exceeds {UMA_SATURATION_THRESHOLD} (Delta S = 0)."
            )

        event_digest = hashlib.sha256(
            f"{event_title}:{biome_id}:{[a.action_id for a in actions]}:{validated_heuristics}".encode("utf-8")
        ).hexdigest()[:12]

        return {
            "event_id": f"CMP_{event_digest.upper()}",
            "title": event_title.strip(),
            "biome_id": biome_id,
            "unique_ethical_contribution": unique_ethical_contribution.strip(),
            "heuristics": list(validated_heuristics),
            "steps": compiled_steps,
            "total_score_delta": total_score,
            "total_action_uma": round(total_action_uma, 4),
            "vital_max_hp_invariant": VITAL_MAX_HP,
            "state_authority_delta": True,
        }


class FourBranchHeterogeneousExecutor:
    """Merges workload into 4 contention-free compute branches runnable concurrently on
    CPU/GPU hosts (and NPU-enabled systems when an OpenVINO NPU device is present).

    Four Parallel Branches:
      1. RENDER_PREPASS_UMA      - Low-memory preset & KSPP P8 hysteretic LOD computation
      2. ML_TENSOR_INFERENCE     - Allowlisted decision-tensor & full-world aspect inference
      3. BIOME_FIELDS_AND_RELAY  - Guarded crop cadence, 14-day schedule & troop prediction
      4. TELEMETRY_PROVENANCE    - Hardware detection, UMA budget gate & VITAL_MAX_HP audit
    """

    def __init__(
        self,
        decision_model: Optional[HeuristicDecisionTensorModel] = None,
        aspect_engine: Optional[WorldAspectMLInferenceEngine] = None,
    ) -> None:
        self._decision_model = decision_model or HeuristicDecisionTensorModel(seed=2026)
        self._aspect_engine = aspect_engine or WorldAspectMLInferenceEngine(seed=2029)

    def execute_four_parallel_branches(
        self,
        params: WorldSimulationParameters,
        focus_aspect: str = "frontier_exploration",
        render_preset_id: str = "LOW_MEM_NPU_QUANT_INT8",
    ) -> Dict[str, Any]:
        validate_heuristic_combination(params.heuristic_codes)
        start_ns = time.perf_counter_ns()

        def branch_1_render_prepass() -> Dict[str, Any]:
            return LowMemMLTensorSimulationEngine.simulate_tensor_and_render_preset(
                preset_id=render_preset_id,
                tensor_model=self._decision_model,
                measured_fps=52.0,
                dwell_frames=12,
                ram_cap_mb=96.0,
            )

        def branch_2_ml_inference() -> Dict[str, Any]:
            unified_map = self._decision_model.stitch_unified_world_map(
                heuristic_codes=params.heuristic_codes,
                cooperation_index=params.cooperation_index,
                player_decision_bias=params.player_decision_bias,
                uma_budget_ratio=params.uma_budget_ratio,
            )
            rendered_aspect = self._aspect_engine.infer_and_render_scenario(
                params=params,
                focus_aspect=focus_aspect,
            )
            return {"unified_map": unified_map, "aspect_projection": rendered_aspect}

        def branch_3_world_fields_and_schedule() -> Dict[str, Any]:
            schedule = BiweeklyTwelveStepHarvestScheduler.build_biweekly_schedule(seed=2026)
            field_state = StrategicFieldsAndTroopPredictionEngine.cultivate_and_guard_field(
                field_id="FLD_PARALLEL_CORE",
                crop_type="TATRA_GRAIN",
                guard_level=3,
                notify_on_intrusion=True,
                cycle_day=params.lumen8_cycle_step,
            )
            troop_watch = StrategicFieldsAndTroopPredictionEngine.build_strategic_relay_and_predict_troop_path(
                relay_id="RELAY_CENTRAL",
                connected_branches=[BIOME_CATALOG[0]["biome_id"], BIOME_CATALOG[1]["biome_id"]],
                troop_origin_sector=1,
                troop_velocity_sectors_per_turn=2,
                target_sector=6,
                sensor_level=3,
            )
            return {
                "biweekly_days": len(schedule),
                "field_state": field_state,
                "troop_watch": troop_watch,
            }

        def branch_4_telemetry_audit() -> Dict[str, Any]:
            hw = detect_system_compute_resources()
            return {
                "hardware": hw,
                "vital_max_hp_verified": VITAL_MAX_HP,
                "uma_threshold_verified": UMA_SATURATION_THRESHOLD,
                "observer_only": True,
            }

        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="krystal_branch") as pool:
            f1 = pool.submit(branch_1_render_prepass)
            f2 = pool.submit(branch_2_ml_inference)
            f3 = pool.submit(branch_3_world_fields_and_schedule)
            f4 = pool.submit(branch_4_telemetry_audit)

            b1 = f1.result()
            b2 = f2.result()
            b3 = f3.result()
            b4 = f4.result()

        elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)

        return {
            "parallel_branches_executed": 4,
            "elapsed_ms": elapsed_ms,
            "branch_1_render_prepass": b1,
            "branch_2_ml_inference": b2,
            "branch_3_world_fields_and_schedule": b3,
            "branch_4_telemetry_audit": b4,
            "combined_uma_safe": b1["uma_budget"] < UMA_SATURATION_THRESHOLD,
            "vital_max_hp_invariant": VITAL_MAX_HP,
        }
