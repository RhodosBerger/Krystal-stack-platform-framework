#!/usr/bin/env python3
"""
KRYSTAL STACK × LOST HEAVEN // HYBRID CAUSAL URBAN TOPOLOGY ENGINE
==================================================================
Bridges a Lost Heaven 1930s-noir multi-district urban topology with Krystal Stack's
Three-Space Causal Execution Contract (`krystal_kernel/smef_three_space.py`) and
`render_pipeline_algorithms.py` profiles:
  - Render(S) != S: Server kernel owns authoritative state; UI only proposes steps.
  - Constitutional invariants: VITAL_MAX_HP == 6, UMA < 0.78, Delta S == 0 on veto.
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from krystal_kernel.smef_three_space import (
    AuthoritySpaceCoordinator,
    BranchCandidate,
    CausalGovernor,
    CausalSlackFilter,
    FeasibilitySpaceGate,
    KslCompilationTicket,
    NormalizedVector3D,
    PhysicalVector3D,
    TrustKeyProvider,
    T12MeasurementReceipt,
    VALID_T7_PHASES,
    VectorT12ResidualSpec,
    compute_dimensionless_scalar_utility,
    require_finite_float,
    select_exact_bounded_knapsack,
)
from projects.last_tribe_vulkan_hybrid_showcase.render_pipeline_algorithms import (
    RENDER_PROFILES,
    verify_render_pipeline_state,
)

MCP_TO_TOPOLOGY: Dict[str, str] = {
    "BALANCED_NOMINAL": "TOPOLOGY_G0_NOMINAL_CITY_GRID",
    "ROW_MISS": "TOPOLOGY_G1_COALESCED_SOA",
    "BANK_CONFLICT": "TOPOLOGY_G1_COALESCED_SOA",
    "TURNAROUND": "TOPOLOGY_G2_PHASE_BATCH",
    "DRAM_REFRESH": "TOPOLOGY_G3_REGISTER_RESIDENT",
    "LOW_HEADROOM": "TOPOLOGY_G4_COMPACT_DRAINING",
    "SERVICE_DEBT": "TOPOLOGY_G4_COMPACT_DRAINING",
}

MCP_TO_OP_CLASS: Dict[str, str] = {
    "BALANCED_NOMINAL": "LAYOUT_COMPACT",
    "ROW_MISS": "LAYOUT_COMPACT",
    "BANK_CONFLICT": "LAYOUT_COMPACT",
    "TURNAROUND": "LAYOUT_COMPACT",
    "DRAM_REFRESH": "PURE_ALU",
    "LOW_HEADROOM": "LAYOUT_COMPACT",
    "SERVICE_DEBT": "LAYOUT_COMPACT",
}

LOST_HEAVEN_DISTRICTS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "little_italy",
        "name": "Little Italy (KSL Hub)",
        "role": "PROPOSER / HQ",
        "rollback_class": "SHADOW_PURE",
        "base_uma": 0.28,
        "base_utility": 0.78,
        "x": 110,
        "y": 120,
        "w": 170,
        "h": 105,
    },
    {
        "id": "works_quarter",
        "name": "Works Quarter (Foundry)",
        "role": "EXECUTOR / NPU",
        "rollback_class": "COMPENSATABLE_EFFECT",
        "base_uma": 0.46,
        "base_utility": 0.69,
        "x": 105,
        "y": 270,
        "w": 180,
        "h": 105,
    },
    {
        "id": "central_island",
        "name": "Central Island (Kernel)",
        "role": "AUTHORITY / T5+T12",
        "rollback_class": "STAGED_RESOURCE",
        "base_uma": 0.36,
        "base_utility": 0.84,
        "x": 325,
        "y": 185,
        "w": 155,
        "h": 125,
    },
    {
        "id": "oakwood",
        "name": "Oakwood (Telemetry)",
        "role": "OBSERVER / MCP",
        "rollback_class": "SHADOW_PURE",
        "base_uma": 0.24,
        "base_utility": 0.71,
        "x": 525,
        "y": 105,
        "w": 180,
        "h": 105,
    },
    {
        "id": "harbor_docks",
        "name": "Harbor Docks (DMA I/O)",
        "role": "ACTUATOR GATE",
        "rollback_class": "IRREVERSIBLE_PHYSICAL",
        "base_uma": 0.52,
        "base_utility": 0.62,
        "x": 525,
        "y": 265,
        "w": 180,
        "h": 110,
    },
)

DISTRICT_INDEX: Dict[str, Dict[str, Any]] = {d["id"]: d for d in LOST_HEAVEN_DISTRICTS}

_DEFAULT_TRUST_SEED = os.environ.get(
    "KRYSTAL_LH_TRUST_KEY", "krystal-lost-heaven-session-trust-v1"
).encode("utf-8")


def build_default_trust_provider() -> TrustKeyProvider:
    return TrustKeyProvider(hashlib.sha256(_DEFAULT_TRUST_SEED).digest())


def build_district_ticket(
    key_provider: TrustKeyProvider,
    topology_id: str,
    profile_id: str,
    district_id: str,
) -> Tuple[KslCompilationTicket, Tuple[str, str, str, str, str]]:
    live_hashes = (
        f"topo:{topology_id}:{district_id}",
        "base:feat/lost-heaven-krystal-hybrid",
        "comp:ksl-6pass-v3.1",
        f"inv:hp={VITAL_MAX_HP}:uma<{UMA_SATURATION_THRESHOLD}",
        f"hw:{profile_id}",
    )
    ticket = KslCompilationTicket.issue(key_provider, *live_hashes)
    return ticket, live_hashes


def default_t12_residual_spec(tolerance_c: float = 2.0) -> VectorT12ResidualSpec:
    return VectorT12ResidualSpec(
        i_plus_tolerances={"temp_c": tolerance_c, "latency_us": 50.0},
        i_zero_keys=frozenset({"vital_hp_violation", "active_delta_q"}),
    )


def create_initial_lost_heaven_state(
    *,
    profile_id: str = "RENDER_BALANCED_UMA",
    uma_utilization: float = 0.36,
) -> Dict[str, Any]:
    """Creates initial authoritative Lost Heaven × Krystal hybrid state."""
    uma = require_finite_float(uma_utilization, "uma_utilization")
    if uma < 0.0 or uma >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA {uma:.3f} violates constitutional threshold < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_LH_UMA_VETO",
        )
    render_check = verify_render_pipeline_state(
        profile_id=profile_id,
        draw_calls=112,
        draw_budget=160,
        uma_utilization=uma,
        vital_hp=VITAL_MAX_HP,
    )
    return {
        "status": "OK",
        "hybrid_id": "LOST_HEAVEN_KRYSTAL_HYBRID_V1",
        "vital_max_hp": VITAL_MAX_HP,
        "uma_saturation_threshold": UMA_SATURATION_THRESHOLD,
        "districts": [dict(d) for d in LOST_HEAVEN_DISTRICTS],
        "state": {
            "batch_id": 104,
            "active_delta_q": 0,
            "selected_district_id": "central_island",
            "vital_hp": VITAL_MAX_HP,
            "profile_id": profile_id,
            "mcp_cause": "BALANCED_NOMINAL",
            "t5_topology": MCP_TO_TOPOLOGY["BALANCED_NOMINAL"],
            "t7_phase": "SHADOW_COMPUTE",
            "uma_utilization": round(uma, 4),
            "speculation_horizon": 4,
            "scalar_utility": 0.756,
            "feasibility_status": "ADMISSIBLE",
            "authority_disposition": "COMMIT_AUTHORITATIVE",
            "t12_residual": 0.12,
            "t12_rho_auth": 0.06,
            "t12_rho_learn": 0.06,
            "permit_nonce": 0,
            "welford_error_scale": 0.4,
            "quarantined_topologies": [],
            "last_commit_receipt": "PERMIT-104-central_island-OK",
        },
        "render_pipeline": render_check,
    }


def evaluate_lost_heaven_hybrid_step(
    state: Dict[str, Any],
    *,
    district_id: Optional[str] = None,
    profile_id: Optional[str] = None,
    mcp_cause: Optional[str] = None,
    t7_phase: Optional[str] = None,
    uma_utilization: Optional[float] = None,
    vital_hp: Optional[int] = None,
    residual_temp_c: float = 0.12,
    tolerance_c: float = 2.0,
    action: str = "step",
    governor: Optional[CausalGovernor] = None,
    slack_filter: Optional[CausalSlackFilter] = None,
    key_provider: Optional[TrustKeyProvider] = None,
    coordinator: Optional[AuthoritySpaceCoordinator] = None,
    decision_debt: float = 0.0,
) -> Dict[str, Any]:
    """
    Executes one authoritative Three-Space transition on the Lost Heaven hybrid state
    using `krystal_kernel.smef_three_space`.
    Any constitutional or numeric violation raises ContractViolation (Delta S == 0).
    """
    if not isinstance(state, dict):
        raise ContractViolation("State must be a JSON object", violation_code="ERR_LH_STATE")

    next_district = str(district_id or state.get("selected_district_id", "central_island"))
    if next_district not in DISTRICT_INDEX:
        raise ContractViolation(f"Unknown Lost Heaven district '{next_district}'", violation_code="ERR_LH_DISTRICT")

    next_profile = str(profile_id or state.get("profile_id", "RENDER_BALANCED_UMA"))
    if next_profile not in RENDER_PROFILES:
        raise ContractViolation(f"Unknown render profile '{next_profile}'", violation_code="ERR_LH_PROFILE")

    next_mcp = str(mcp_cause or state.get("mcp_cause", "BALANCED_NOMINAL"))
    if next_mcp not in MCP_TO_TOPOLOGY:
        raise ContractViolation(f"Unknown MCP causal source '{next_mcp}'", violation_code="ERR_LH_MCP")

    next_t7 = str(t7_phase or state.get("t7_phase", "SHADOW_COMPUTE"))
    if next_t7 not in VALID_T7_PHASES:
        raise ContractViolation(f"Non-canonical T7 phase '{next_t7}'", violation_code="ERR_LH_T7")

    next_hp = int(VITAL_MAX_HP if vital_hp is None else vital_hp)
    if next_hp < 0 or next_hp > VITAL_MAX_HP:
        raise ContractViolation(
            f"VITAL_MAX_HP invariant violated: {next_hp} not in [0, {VITAL_MAX_HP}]",
            violation_code="ERR_LH_HP",
        )

    res_val = require_finite_float(residual_temp_c, "residual_temp_c")
    tol_val = require_finite_float(tolerance_c, "tolerance_c")
    if tol_val <= 0.0:
        raise ContractViolation("Tolerance must be > 0", violation_code="ERR_LH_TOL")

    prof = RENDER_PROFILES[next_profile]
    district = DISTRICT_INDEX[next_district]
    computed_uma = (
        require_finite_float(uma_utilization, "uma_utilization")
        if uma_utilization is not None
        else min(
            0.77,
            round(
                float(prof["uma_budget"]) * 0.6
                + float(district["base_uma"]) * 0.4
                + (0.28 if next_mcp == "LOW_HEADROOM" else 0.02),
                4,
            ),
        )
    )
    if computed_uma < 0.0 or computed_uma >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA saturation {computed_uma:.3f} >= {UMA_SATURATION_THRESHOLD}; Delta S = 0",
            violation_code="ERR_LH_UMA_VETO",
        )

    render_check = verify_render_pipeline_state(
        profile_id=next_profile,
        draw_calls=112,
        draw_budget=160,
        uma_utilization=computed_uma,
        vital_hp=next_hp,
    )

    prev_batch = int(state.get("batch_id", 104))
    t5_topology = MCP_TO_TOPOLOGY[next_mcp]
    op_class = MCP_TO_OP_CLASS[next_mcp]

    kp = key_provider or build_default_trust_provider()
    gov = governor or CausalGovernor(ewma_gamma=0.8, n_trip=3, rho_learning_cap=2.0)
    flt = slack_filter or CausalSlackFilter()
    coord = coordinator or AuthoritySpaceCoordinator(kp)

    # 1. Feasibility Space via Three-Space Contract
    q_avail = PhysicalVector3D(time_us=1200.0, memory_kb=1024.0, energy_mj=250.0)
    raw_headroom = max(0.05, round(1.0 - (computed_uma / UMA_SATURATION_THRESHOLD), 4))
    s_raw = NormalizedVector3D(
        t_ratio=0.62 if next_mcp != "LOW_HEADROOM" else 0.30,
        m_ratio=raw_headroom,
        e_ratio=0.58,
    )
    s_eff, b_phys = flt.compute_effective_budget(
        q_avail,
        s_raw,
        next_mcp,
        op_class,
        next_t7,
        computed_uma,
        rapl_headroom_mj=120.0,
    )

    ticket, live_hashes = build_district_ticket(kp, t5_topology, next_profile, next_district)
    cand_cost = PhysicalVector3D(
        time_us=180.0 * float(prof["pixel_ratio"]),
        memory_kb=140.0 * float(district["base_uma"]),
        energy_mj=32.0,
    )
    cand = BranchCandidate(
        branch_id=f"{next_district}:{t5_topology}",
        topology_id=t5_topology,
        op_class=op_class,
        steps_required=1,
        lipschitz_l=1.18,
        cost_phys=cand_cost,
        saved_latency_us=340.0 * float(district["base_utility"]),
        rollback_cost_us=25.0,
        confidence=min(0.95, float(district["base_utility"]) + 0.08),
        decision_debt=max(0.0, float(decision_debt)),
        ticket=ticket,
        live_hashes=live_hashes,
    )

    f_token = FeasibilitySpaceGate.construct_feasible_future_set(
        candidates=[cand],
        governor=gov,
        slack_filter=flt,
        key_provider=kp,
        rpe_profile=next_profile,
        mcp_cause=next_mcp,
        t7_phase=next_t7,
        q_available=q_avail,
        s_raw=s_raw,
        uma_utilization=computed_uma,
        rapl_headroom_mj=120.0,
        service_debt_dmc=0.25 if next_mcp == "SERVICE_DEBT" else 0.0,
        steps_to_commit=4,
    )
    horizon = gov.compute_horizon(
        rpe_profile=next_profile,
        mcp_cause=next_mcp,
        topology_id=t5_topology,
        lipschitz_l=1.18,
        eff_slack_min=s_eff.min_component(),
        service_debt_dmc=0.25 if next_mcp == "SERVICE_DEBT" else 0.0,
        steps_to_commit=4,
    )

    is_quarantined = gov.is_quarantined(next_profile, next_mcp, t5_topology)
    if next_t7 == "SCANOUT":
        feas_status = "SCANOUT_HOLD"
    elif is_quarantined:
        feas_status = "QUARANTINED"
    elif len(f_token.admitted) == 0:
        feas_status = "BUDGET_HOLD"
    else:
        feas_status = "ADMISSIBLE"

    # 2. Preference Space
    selected = select_exact_bounded_knapsack(f_token, max_branches=2) if f_token.admitted else []
    w_rel = gov.get_reliability(next_profile, next_mcp, t5_topology)
    scalar_utility = compute_dimensionless_scalar_utility(cand, w_rel, q_avail, d_max=10.0)

    # 3. Authority Space (R_pre -> ActuationPermit -> T12MeasurementReceipt -> R_commit)
    irreversible_blocked = district["rollback_class"] == "IRREVERSIBLE_PHYSICAL" and next_t7 != "BLANKING"
    res_spec = default_t12_residual_spec(tolerance_c=tol_val)
    residual_vec = {
        "temp_c": res_val,
        "latency_us": 12.0,
        "vital_hp_violation": 0.0,
        "active_delta_q": 0.0,
    }
    permit_nonce = 0
    rho_auth = 0.0
    rho_learn = 0.0
    new_batch = prev_batch

    if action == "step":
        if irreversible_blocked or not selected:
            disposition = "QUARANTINED" if is_quarantined else "READY_HOLD"
        else:
            pre_status, permit = coord.evaluate_pre_actuation_region(
                branch=selected[0],
                batch_id=prev_batch,
                transition_hash=f"tx-{prev_batch}-{next_district}",
                at_batch_boundary=True,
                t7_phase=next_t7,
                authority_precond_ok=True,
                shadow_invariants_ok=(0 <= next_hp <= VITAL_MAX_HP),
                available_headroom=b_phys,
            )
            if pre_status != "AUTHORIZE_ACTUATION" or permit is None:
                disposition = pre_status
            else:
                permit_nonce = permit.nonce
                receipt = T12MeasurementReceipt.issue(
                    kp,
                    permit,
                    residual_vec=residual_vec,
                    measured_invariants_ok=True,
                )
                disposition = coord.evaluate_authoritative_commit_region(permit, receipt, res_spec)
                _, rho_auth, rho_learn, _, _ = gov.record_t12_vector_outcome(
                    next_profile,
                    next_mcp,
                    t5_topology,
                    residual_vec,
                    res_spec,
                )
                if disposition == "COMMIT_AUTHORITATIVE":
                    new_batch = prev_batch + 1
    else:
        disposition = "READY_HOLD" if (next_t7 == "SCANOUT" or irreversible_blocked) else "COMMIT_READY"

    quarantined_list = [
        f"{p}:{m}:{t}" for (p, m, t), flag in sorted(gov.quarantined.items()) if flag
    ]
    welford_scale = round(gov.get_error_scale(next_profile, next_mcp, t5_topology), 4)

    updated_state = {
        "batch_id": new_batch,
        "active_delta_q": 0,
        "selected_district_id": next_district,
        "vital_hp": next_hp,
        "profile_id": next_profile,
        "mcp_cause": next_mcp,
        "t5_topology": t5_topology,
        "t7_phase": next_t7,
        "uma_utilization": computed_uma,
        "speculation_horizon": horizon,
        "scalar_utility": scalar_utility,
        "feasibility_status": feas_status,
        "authority_disposition": disposition,
        "t12_residual": round(res_val, 4),
        "t12_rho_auth": round(rho_auth, 4) if rho_auth != float("inf") else "INF",
        "t12_rho_learn": round(rho_learn, 4),
        "permit_nonce": permit_nonce,
        "welford_error_scale": welford_scale,
        "quarantined_topologies": quarantined_list,
        "last_commit_receipt": f"PERMIT-{new_batch}-{next_district}-N{permit_nonce}-{disposition}",
    }

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "uma_saturation_threshold": UMA_SATURATION_THRESHOLD,
        "districts": [dict(d) for d in LOST_HEAVEN_DISTRICTS],
        "state": updated_state,
        "render_pipeline": render_check,
    }
