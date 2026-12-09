#!/usr/bin/env python3
"""
KRYSTAL STACK // FUTURE-PROOF STORY SCENE PRECACHE & ANIMATION SUPERSAMPLING SENSOR
====================================================================================
Connects benchmark allocation branches & live load telemetry to:
  1. Story-driven Future-Proof Scene Precaching (`StorylineScenePrecache`)
  2. Animation Frame-Sampling & Multi-Frame Supersampling Sensor
     (`AnimationFrameSupersamplingSensor`) swapping unresolved future inputs
     (`UnknownFrameSlot`) into symplectic Leapfrog transitions + Halton
     supersampled intermediate frames (`SymplecticAnimationTransitionEngine`)
  3. Forward Dependency Registry (`ForwardDependencyRegistry`) knowing ahead of
     time which downstream modules/scene nodes depend on the sensor's output,
     and releasing or discarding them via `T12` residual collapse.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (SCANOUT / UMA >= 0.78 halts speculative supersampling)
  - Unknown/Predicted frames NEVER auto-promote to Measured (Delta S_auth == 0 on mismatch)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from krystal_kernel.smef_three_space import (
    AuthoritySpaceCoordinator,
    BranchCandidate,
    CausalGovernor,
    CausalSlackFilter,
    FeasibilitySpaceGate,
    NormalizedVector3D,
    PhysicalVector3D,
    TrustKeyProvider,
    T12MeasurementReceipt,
    VALID_T7_PHASES,
    VectorT12ResidualSpec,
    require_finite_float,
)
from krystal_kernel.symplectic_animation_transition_engine import (
    SymplecticAnimationTransitionEngine,
    TransitionCurvePreset,
)
from projects.last_tribe_vulkan_hybrid_showcase.lost_heaven_hybrid import (
    build_default_trust_provider,
    build_district_ticket,
    default_t12_residual_spec,
)


def _halton(index: int, base: int) -> float:
    """Deterministic low-discrepancy Halton sub-pixel jitter sequence."""
    result = 0.0
    f = 1.0 / float(base)
    i = index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= float(base)
    return result


@dataclass(frozen=True)
class UnknownFrameSlot:
    """Explicit first-class placeholder for not-yet-existing future sensor data."""

    slot_id: str
    dimension: str
    allowed_range: Tuple[float, float]
    current_measured_anchor: float
    predicted_target: float
    confidence: float
    epistemic_class: str = "PREDICTED_INTERPOLATED"

    def __post_init__(self) -> None:
        lo = require_finite_float(self.allowed_range[0], "allowed_range[0]")
        hi = require_finite_float(self.allowed_range[1], "allowed_range[1]")
        if lo > hi:
            raise ContractViolation("UnknownFrameSlot allowed_range min > max", violation_code="ERR_SENSOR_RANGE")
        require_finite_float(self.current_measured_anchor, "current_measured_anchor")
        pred = require_finite_float(self.predicted_target, "predicted_target")
        if pred < lo or pred > hi:
            raise ContractViolation(
                f"Predicted target {pred} outside allowed range [{lo}, {hi}]",
                violation_code="ERR_SENSOR_BOUNDS",
            )
        conf = require_finite_float(self.confidence, "confidence")
        if not (0.0 <= conf <= 1.0):
            raise ContractViolation("Confidence must be in [0, 1]", violation_code="ERR_SENSOR_CONF")
        if self.epistemic_class in {"LOCAL-MEASURED", "PHYSICAL-MEASURED", "VALIDATED"}:
            raise ContractViolation(
                f"UnknownFrameSlot cannot claim {self.epistemic_class}",
                violation_code="ERR_SENSOR_PROMOTE",
            )


@dataclass(frozen=True)
class DependentConsumerSpec:
    consumer_id: str
    stage: str
    rollback_class: str  # "SHADOW_PURE" | "STAGED_RESOURCE" | "IRREVERSIBLE_PHYSICAL"
    max_tolerance: float


class FutureSceneSensorBridge:
    """
    Orchestrates benchmark allocation branches, story-based scene precaching,
    symplectic + supersampled frame interpolation for unresolved inputs, and
    forward dependency tracking until real sensor output arrives.
    """

    STORYLINE_SCENES: Dict[str, Dict[str, Any]] = {
        "LOST_HEAVEN_BRIDGE_CROSSING": {
            "story_id": "LOST_HEAVEN_BRIDGE_CROSSING",
            "title": "Noir Prechod cez Central Island Most",
            "districts": ["little_italy", "central_island", "harbor_docks"],
            "shader_lod": "TRIPLANAR_NOIR_WET_ASPHALT",
            "target_fps": 120,
        },
        "TATRY_CONVERGENCE_ACT_2": {
            "story_id": "TATRY_CONVERGENCE_ACT_2",
            "title": "Tatranská Konvergencia — Fázový Štít",
            "districts": ["REGION_TATRY_DUNAJ", "REGION_FAIRY_PEAKS"],
            "shader_lod": "GERSTNER_CREVICE_AO",
            "target_fps": 60,
        },
    }

    def __init__(self, key_provider: Optional[TrustKeyProvider] = None) -> None:
        self.key_provider = key_provider or build_default_trust_provider()
        self.symplectic = SymplecticAnimationTransitionEngine(vital_max_hp=VITAL_MAX_HP)
        self.governor = CausalGovernor(ewma_gamma=0.8, n_trip=3, rho_learning_cap=2.0)
        self.slack_filter = CausalSlackFilter()
        self.coordinator = AuthoritySpaceCoordinator(self.key_provider)
        self.precache_store: Dict[str, Dict[str, Any]] = {}
        self.dependency_dag: Dict[str, List[DependentConsumerSpec]] = {}
        self.pending_permits: Dict[str, Tuple[BranchCandidate, Any, UnknownFrameSlot, float]] = {}

    def register_forward_dependency(
        self,
        slot_id: str,
        consumer_id: str,
        stage: str,
        rollback_class: str = "SHADOW_PURE",
        max_tolerance: float = 2.0,
    ) -> List[Dict[str, Any]]:
        """Registers ahead of time which downstream parts depend on `slot_id` output."""
        if rollback_class not in {"SHADOW_PURE", "STAGED_RESOURCE", "COMPENSATABLE_EFFECT", "IRREVERSIBLE_PHYSICAL"}:
            raise ContractViolation(f"Invalid rollback_class '{rollback_class}'", violation_code="ERR_SENSOR_RB")
        tol = require_finite_float(max_tolerance, "max_tolerance")
        if tol <= 0.0:
            raise ContractViolation("max_tolerance must be > 0", violation_code="ERR_SENSOR_TOL")

        deps = self.dependency_dag.setdefault(slot_id, [])
        deps = [d for d in deps if d.consumer_id != consumer_id]
        deps.append(DependentConsumerSpec(consumer_id=consumer_id, stage=stage, rollback_class=rollback_class, max_tolerance=tol))
        self.dependency_dag[slot_id] = deps
        return [
            {
                "consumer_id": d.consumer_id,
                "stage": d.stage,
                "rollback_class": d.rollback_class,
                "max_tolerance": d.max_tolerance,
            }
            for d in deps
        ]

    def precache_story_and_sample_sensor(
        self,
        *,
        story_id: str = "LOST_HEAVEN_BRIDGE_CROSSING",
        slot: UnknownFrameSlot,
        uma_utilization: float = 0.34,
        t7_phase: str = "SHADOW_COMPUTE",
        mcp_cause: str = "ROW_MISS",
        supersample_factor: int = 2,
        sample_rate_hz: float = 120.0,
    ) -> Dict[str, Any]:
        """
        1. Validates allocation branch budget via CausalSlackFilter & FeasibilitySpaceGate.
        2. Precaches story scene manifest in ShadowState (`PREDICTED_INTERPOLATED`).
        3. Swaps unresolved `slot` through Symplectic Leapfrog + Halton Supersampling Sensor.
        4. Pre-stages SHADOW_PURE / STAGED_RESOURCE dependents; holds IRREVERSIBLE_PHYSICAL.
        """
        if story_id not in self.STORYLINE_SCENES:
            raise ContractViolation(f"Unknown storyline scene '{story_id}'", violation_code="ERR_SENSOR_STORY")
        if t7_phase not in VALID_T7_PHASES:
            raise ContractViolation(f"Invalid T7 phase '{t7_phase}'", violation_code="ERR_SENSOR_T7")
        uma = require_finite_float(uma_utilization, "uma_utilization")
        if uma < 0.0 or uma >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA {uma:.3f} >= {UMA_SATURATION_THRESHOLD}; precache & sensor vetoed (Delta S = 0)",
                violation_code="ERR_SENSOR_UMA",
            )
        if supersample_factor < 1 or supersample_factor > 4:
            raise ContractViolation("supersample_factor must be in [1, 4]", violation_code="ERR_SENSOR_SS")

        # 1. Allocation Branch Feasibility (connected to benchmark load state)
        q_avail = PhysicalVector3D(1400.0, 1024.0, 260.0)
        s_raw = NormalizedVector3D(
            t_ratio=0.72,
            m_ratio=max(0.05, round(1.0 - (uma / UMA_SATURATION_THRESHOLD), 4)),
            e_ratio=0.65,
        )
        s_eff, b_phys = self.slack_filter.compute_effective_budget(
            q_avail, s_raw, mcp_cause, "LAYOUT_COMPACT", t7_phase, uma, rapl_headroom_mj=120.0
        )

        # Under SCANOUT (KSPP-P3), memory supersampling & precache are held (0 bytes staged)
        if t7_phase == "SCANOUT":
            return {
                "status": "OK",
                "vital_max_hp": VITAL_MAX_HP,
                "slot_id": slot.slot_id,
                "disposition": "SCANOUT_READY_HOLD",
                "supersampled_frames_count": 0,
                "throughput_multiplier": 1.0,
                "precache_key": None,
                "dependent_readiness": [],
            }

        topo_id = f"SENSOR_SS{supersample_factor}_{mcp_cause}"
        ticket, live_hashes = build_district_ticket(self.key_provider, topo_id, "RENDER_BALANCED_UMA", story_id)
        cand = BranchCandidate(
            branch_id=f"sensor:{slot.slot_id}",
            topology_id=topo_id,
            op_class="LAYOUT_COMPACT",
            steps_required=1,
            lipschitz_l=1.12,
            cost_phys=PhysicalVector3D(150.0, 80.0 * supersample_factor, 24.0),
            saved_latency_us=310.0,
            rollback_cost_us=18.0,
            confidence=slot.confidence,
            decision_debt=0.0,
            ticket=ticket,
            live_hashes=live_hashes,
        )
        f_tok = FeasibilitySpaceGate.construct_feasible_future_set(
            [cand],
            self.governor,
            self.slack_filter,
            self.key_provider,
            "RENDER_BALANCED_UMA",
            mcp_cause,
            t7_phase,
            q_avail,
            s_raw,
            uma,
            120.0,
        )
        if not f_tok.admitted:
            return {
                "status": "OK",
                "vital_max_hp": VITAL_MAX_HP,
                "slot_id": slot.slot_id,
                "disposition": "BUDGET_OR_QUARANTINE_HOLD",
                "supersampled_frames_count": 0,
                "throughput_multiplier": 1.0,
                "precache_key": None,
                "dependent_readiness": [],
            }

        # 2. Symplectic Leapfrog Transition over not-yet-existing target
        traj = self.symplectic.compute_spring_trajectory(
            start_val=slot.current_measured_anchor,
            target_val=slot.predicted_target,
            duration_sec=0.12,
            sample_rate_hz=sample_rate_hz,
            preset=TransitionCurvePreset.SYMPLECTIC_SPRING_RESPONSIVE,
        )

        # 3. Animation Frame-Sampling & Halton Sub-Pixel Supersampling
        sampled_frames: List[Dict[str, Any]] = []
        base_points = traj.points[: max(2, min(8, len(traj.points)))]
        for f_idx, pt in enumerate(base_points):
            for ss_idx in range(supersample_factor):
                jx = round(_halton(f_idx * supersample_factor + ss_idx + 1, 2) - 0.5, 4)
                jy = round(_halton(f_idx * supersample_factor + ss_idx + 1, 3) - 0.5, 4)
                sampled_frames.append(
                    {
                        "frame_idx": f_idx,
                        "sub_sample": ss_idx,
                        "t_sec": round(pt.time_sec + (ss_idx / (sample_rate_hz * supersample_factor)), 5),
                        "q_interpolated": round(pt.q_position, 5),
                        "halton_jitter": [jx, jy],
                        "epistemic_class": slot.epistemic_class,
                    }
                )

        supersampled_pred = round(traj.points[-1].q_position, 5)
        throughput_gain = round(1.0 + 0.42 * (supersample_factor - 1) * slot.confidence, 3)

        # 4. Precache Story Scene keyed by telemetry & invariants
        story = self.STORYLINE_SCENES[story_id]
        precache_payload = {
            "story": story,
            "slot_id": slot.slot_id,
            "mcp_cause": mcp_cause,
            "uma_utilization": uma,
            "supersampled_pred": supersampled_pred,
            "frames": sampled_frames,
            "epistemic_class": slot.epistemic_class,
        }
        precache_key = hashlib.sha256(
            json.dumps(precache_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        self.precache_store[precache_key] = precache_payload

        # 5. Issue R_pre ActuationPermit & classify Forward Dependencies
        pre_status, permit = self.coordinator.evaluate_pre_actuation_region(
            branch=cand,
            batch_id=len(self.precache_store) + 100,
            transition_hash=f"sensor-{precache_key}",
            at_batch_boundary=True,
            t7_phase=t7_phase,
            authority_precond_ok=True,
            shadow_invariants_ok=True,
            available_headroom=b_phys,
        )
        if pre_status == "AUTHORIZE_ACTUATION" and permit is not None:
            self.pending_permits[slot.slot_id] = (cand, permit, slot, supersampled_pred)

        deps = self.dependency_dag.get(slot.slot_id, [])
        dep_readiness = [
            {
                "consumer_id": d.consumer_id,
                "stage": d.stage,
                "rollback_class": d.rollback_class,
                "pre_materialization_state": (
                    "BLOCKED_WAIT_FOR_MEASURED"
                    if d.rollback_class == "IRREVERSIBLE_PHYSICAL"
                    else "STAGED_IN_SHADOW_CACHE"
                ),
            }
            for d in deps
        ]

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "slot_id": slot.slot_id,
            "disposition": "SHADOW_SUPERSAMPLED_AND_PRECACHED",
            "epistemic_class": slot.epistemic_class,
            "precache_key": precache_key,
            "jacobian_verified": traj.jacobian_determinant_verified,
            "supersampled_prediction": supersampled_pred,
            "supersampled_frames_count": len(sampled_frames),
            "throughput_multiplier": throughput_gain,
            "permit_nonce": permit.nonce if permit is not None else 0,
            "dependent_readiness": dep_readiness,
        }

    def materialize_sensor_output(
        self,
        *,
        slot_id: str,
        measured_value: float,
        mcp_cause: str = "ROW_MISS",
        tolerance_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        When the real sensor output actually arrives (`Measured<T>`), collapses the
        pending ActuationPermit via T12 vector residual and releases or discards
        all pre-registered forward dependents.
        """
        meas = require_finite_float(measured_value, "measured_value")
        if slot_id not in self.pending_permits:
            raise ContractViolation(
                f"No pending supersampled permit for slot '{slot_id}'",
                violation_code="ERR_SENSOR_NO_PERMIT",
            )

        cand, permit, slot, pred_val = self.pending_permits.pop(slot_id)
        residual = meas - pred_val
        deps = self.dependency_dag.get(slot_id, [])
        global_tol = tolerance_override if tolerance_override is not None else min(
            [d.max_tolerance for d in deps] or [2.0]
        )

        res_spec = default_t12_residual_spec(tolerance_c=global_tol)
        r_vec = {
            "temp_c": residual,
            "latency_us": 8.0,
            "vital_hp_violation": 0.0,
            "active_delta_q": 0.0,
        }
        receipt = T12MeasurementReceipt.issue(
            self.key_provider, permit, residual_vec=r_vec, measured_invariants_ok=True
        )
        verdict = self.coordinator.evaluate_authoritative_commit_region(permit, receipt, res_spec)
        _, rho_auth, rho_learn, w_gov, q_flag = self.governor.record_t12_vector_outcome(
            "RENDER_BALANCED_UMA", mcp_cause, cand.topology_id, r_vec, res_spec
        )

        dep_outcomes: List[Dict[str, Any]] = []
        for d in deps:
            if verdict == "COMMIT_AUTHORITATIVE" and abs(residual) <= d.max_tolerance:
                action_taken = "RELEASED_FROM_SHADOW_CACHE"
            else:
                action_taken = "DISCARDED_DELTA_S_ZERO"
            dep_outcomes.append(
                {
                    "consumer_id": d.consumer_id,
                    "stage": d.stage,
                    "action": action_taken,
                    "tolerance": d.max_tolerance,
                }
            )

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "slot_id": slot_id,
            "measured_value": meas,
            "predicted_supersampled": pred_val,
            "residual": round(residual, 5),
            "authority_verdict": verdict,
            "rho_auth": round(rho_auth, 4) if rho_auth != float("inf") else "INF",
            "w_gov_after": round(w_gov, 4),
            "quarantined": q_flag,
            "dependent_outcomes": dep_outcomes,
            "authoritative_delta_s": 1 if verdict == "COMMIT_AUTHORITATIVE" else 0,
        }
