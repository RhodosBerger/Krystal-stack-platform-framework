#!/usr/bin/env python3
"""
KRYSTAL STACK × LOST HEAVEN // CONVOY HORIZON & DECISION-DEBT ORCHESTRATOR
==========================================================================
Development Unit 2 building on `krystal_kernel/smef_three_space.py` and
`lost_heaven_hybrid.py`:
  1. Stateful `LostHeavenConvoySession` holding persistent `CausalGovernor`,
     `AuthoritySpaceCoordinator`, and per-topology `DecisionDebt` (`D_branch`).
  2. Multi-step `dispatch_convoy_horizon(...)` across Lost Heaven districts
     bounded strictly by `SpeculationHorizon` and `IRREVERSIBLE_PHYSICAL` rules.
  3. Automatic `N_trip` quarantine & fallback topology rerouting (`G_primary -> G_backup`)
     plus compensation ledger (`Delta S_auth == 0` on `T12` mismatch).

Zero bare `assert` statements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    compute_dimensionless_scalar_utility,
    select_exact_bounded_knapsack,
)
from projects.last_tribe_vulkan_hybrid_showcase.lost_heaven_hybrid import (
    DISTRICT_INDEX,
    MCP_TO_OP_CLASS,
    MCP_TO_TOPOLOGY,
    build_default_trust_provider,
    build_district_ticket,
    create_initial_lost_heaven_state,
    default_t12_residual_spec,
    evaluate_lost_heaven_hybrid_step,
)

CONVOY_ROUTES: Dict[str, Tuple[str, ...]] = {
    "PRIMARY_CENTRAL_CORRIDOR": ("little_italy", "central_island", "oakwood", "harbor_docks"),
    "BACKUP_FOUNDRY_BYPASS": ("little_italy", "works_quarter", "central_island", "harbor_docks"),
}


@dataclass
class LostHeavenConvoySession:
    """
    Authoritative stateful session tracking CausalGovernor reliability,
    N_trip quarantines, DecisionDebt branch fairness, and compensation ledger.
    """

    profile_id: str = "RENDER_BALANCED_UMA"
    n_trip: int = 3
    debt_gamma: float = 0.85
    max_debt: float = 10.0
    key_provider: TrustKeyProvider = field(default_factory=build_default_trust_provider)
    governor: CausalGovernor = field(init=False)
    slack_filter: CausalSlackFilter = field(default_factory=CausalSlackFilter)
    coordinator: AuthoritySpaceCoordinator = field(init=False)
    state: Dict[str, Any] = field(init=False)
    decision_debt: Dict[str, float] = field(init=False)
    compensation_log: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.governor = CausalGovernor(ewma_gamma=0.8, n_trip=self.n_trip, rho_learning_cap=2.0)
        self.coordinator = AuthoritySpaceCoordinator(self.key_provider)
        init_pkg = create_initial_lost_heaven_state(profile_id=self.profile_id, uma_utilization=0.36)
        self.state = dict(init_pkg["state"])
        self.decision_debt = {route_id: 0.0 for route_id in CONVOY_ROUTES}

    def step_district(
        self,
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
    ) -> Dict[str, Any]:
        res = evaluate_lost_heaven_hybrid_step(
            self.state,
            district_id=district_id,
            profile_id=profile_id,
            mcp_cause=mcp_cause,
            t7_phase=t7_phase,
            uma_utilization=uma_utilization,
            vital_hp=vital_hp,
            residual_temp_c=residual_temp_c,
            tolerance_c=tolerance_c,
            action=action,
            governor=self.governor,
            slack_filter=self.slack_filter,
            key_provider=self.key_provider,
            coordinator=self.coordinator,
            decision_debt=self.decision_debt.get("BACKUP_FOUNDRY_BYPASS", 0.0),
        )
        self.state = dict(res["state"])
        if self.state["authority_disposition"] == "HOLD_AUTH_AND_COMPENSATE":
            self.compensation_log.append(
                {
                    "batch_id": self.state["batch_id"],
                    "district_id": self.state["selected_district_id"],
                    "t5_topology": self.state["t5_topology"],
                    "t12_residual": self.state["t12_residual"],
                    "delta_s_auth": 0,
                }
            )
        res["session_telemetry"] = self.export_telemetry()
        return res

    def dispatch_convoy_horizon(
        self,
        *,
        mcp_cause: str = "BALANCED_NOMINAL",
        t7_phase: str = "SHADOW_COMPUTE",
        uma_utilization: float = 0.34,
        residual_by_district: Optional[Dict[str, float]] = None,
        tolerance_c: float = 2.0,
    ) -> Dict[str, Any]:
        """
        Plans and speculatively executes a multi-district Lost Heaven convoy across
        Feasibility -> Preference (with DecisionDebt) -> Authority spaces.
        Automatically reroutes from PRIMARY_CENTRAL_CORRIDOR to BACKUP_FOUNDRY_BYPASS
        if primary topology is quarantined.
        """
        if mcp_cause not in MCP_TO_TOPOLOGY:
            raise ContractViolation(f"Unknown MCP cause '{mcp_cause}'", violation_code="ERR_LH_MCP")
        uma = float(uma_utilization)
        if uma < 0.0 or uma >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA saturation {uma:.3f} >= {UMA_SATURATION_THRESHOLD}; Delta S = 0",
                violation_code="ERR_LH_UMA_VETO",
            )

        res_map = residual_by_district or {}
        q_avail = PhysicalVector3D(time_us=1400.0, memory_kb=1024.0, energy_mj=280.0)
        s_raw = NormalizedVector3D(
            t_ratio=0.70,
            m_ratio=max(0.05, round(1.0 - (uma / UMA_SATURATION_THRESHOLD), 4)),
            e_ratio=0.65,
        )
        op_class = MCP_TO_OP_CLASS[mcp_cause]

        # Build candidate branches for each convoy route
        candidates: List[BranchCandidate] = []
        route_lookup: Dict[str, str] = {}
        for idx, (route_id, stops) in enumerate(CONVOY_ROUTES.items()):
            topo_id = f"{MCP_TO_TOPOLOGY[mcp_cause]}::{route_id}"
            ticket, live_hashes = build_district_ticket(
                self.key_provider, topo_id, self.profile_id, stops[-1]
            )
            base_conf = 0.88 if idx == 0 else 0.72
            cand = BranchCandidate(
                branch_id=route_id,
                topology_id=topo_id,
                op_class=op_class,
                steps_required=1,
                lipschitz_l=1.15,
                cost_phys=PhysicalVector3D(180.0 + idx * 10.0, 100.0, 30.0),
                saved_latency_us=460.0 - idx * 40.0,
                rollback_cost_us=30.0,
                confidence=base_conf,
                decision_debt=self.decision_debt.get(route_id, 0.0),
                ticket=ticket,
                live_hashes=live_hashes,
            )
            candidates.append(cand)
            route_lookup[route_id] = topo_id

        f_token = FeasibilitySpaceGate.construct_feasible_future_set(
            candidates=candidates,
            governor=self.governor,
            slack_filter=self.slack_filter,
            key_provider=self.key_provider,
            rpe_profile=self.profile_id,
            mcp_cause=mcp_cause,
            t7_phase=t7_phase,
            q_available=q_avail,
            s_raw=s_raw,
            uma_utilization=uma,
            rapl_headroom_mj=140.0,
            steps_to_commit=4,
        )

        # Update DecisionDebt: deferred admissible routes accumulate fairness debt; quarantined stay 0
        admitted_ids = {c.branch_id for c, _ in f_token.admitted}
        selected = select_exact_bounded_knapsack(f_token, max_branches=1) if f_token.admitted else []
        chosen_route = selected[0] if selected else None

        for route_id, topo_id in route_lookup.items():
            if self.governor.is_quarantined(self.profile_id, mcp_cause, topo_id):
                self.decision_debt[route_id] = 0.0  # Anti-zombie rule
            elif chosen_route is not None and chosen_route.branch_id == route_id:
                self.decision_debt[route_id] = 0.0
            elif route_id in admitted_ids:
                prev_d = self.decision_debt.get(route_id, 0.0)
                self.decision_debt[route_id] = min(self.max_debt, round(self.debt_gamma * prev_d + 1.25, 4))

        if chosen_route is None:
            return {
                "status": "OK",
                "vital_max_hp": VITAL_MAX_HP,
                "chosen_route": None,
                "chosen_topology": None,
                "disposition": "READY_HOLD" if t7_phase == "SCANOUT" else "NO_FEASIBLE_ROUTE",
                "horizon_executed": 0,
                "stop_traces": [],
                "session_telemetry": self.export_telemetry(),
            }

        # Compute dynamic SpeculationHorizon and walk convoy stops safely
        s_eff, b_phys = self.slack_filter.compute_effective_budget(
            q_avail, s_raw, mcp_cause, op_class, t7_phase, uma, 140.0
        )
        horizon = self.governor.compute_horizon(
            rpe_profile=self.profile_id,
            mcp_cause=mcp_cause,
            topology_id=chosen_route.topology_id,
            lipschitz_l=chosen_route.lipschitz_l,
            eff_slack_min=s_eff.min_component(),
            steps_to_commit=len(CONVOY_ROUTES[chosen_route.branch_id]),
        )

        stops = CONVOY_ROUTES[chosen_route.branch_id][: max(1, horizon)]
        stop_traces: List[Dict[str, Any]] = []
        res_spec = default_t12_residual_spec(tolerance_c=tolerance_c)
        final_disposition = "COMMIT_AUTHORITATIVE"

        for stop_id in stops:
            district = DISTRICT_INDEX[stop_id]
            if district["rollback_class"] == "IRREVERSIBLE_PHYSICAL" and t7_phase != "BLANKING":
                stop_traces.append(
                    {
                        "district_id": stop_id,
                        "disposition": "READY_HOLD",
                        "reason": "IRREVERSIBLE_PHYSICAL requires T7=BLANKING",
                    }
                )
                final_disposition = "READY_HOLD"
                break

            batch_before = int(self.state["batch_id"])
            pre_status, permit = self.coordinator.evaluate_pre_actuation_region(
                branch=chosen_route,
                batch_id=batch_before,
                transition_hash=f"convoy-{batch_before}-{stop_id}",
                at_batch_boundary=True,
                t7_phase=t7_phase,
                authority_precond_ok=True,
                shadow_invariants_ok=(0 <= int(self.state["vital_hp"]) <= VITAL_MAX_HP),
                available_headroom=b_phys,
            )
            if pre_status != "AUTHORIZE_ACTUATION" or permit is None:
                stop_traces.append({"district_id": stop_id, "disposition": pre_status})
                final_disposition = pre_status
                break

            res_val = float(res_map.get(stop_id, 0.15))
            r_vec = {
                "temp_c": res_val,
                "latency_us": 10.0,
                "vital_hp_violation": 0.0,
                "active_delta_q": 0.0,
            }
            receipt = T12MeasurementReceipt.issue(
                self.key_provider, permit, residual_vec=r_vec, measured_invariants_ok=True
            )
            verdict = self.coordinator.evaluate_authoritative_commit_region(permit, receipt, res_spec)
            passed, rho_auth, rho_learn, w_gov, q_flag = self.governor.record_t12_vector_outcome(
                self.profile_id, mcp_cause, chosen_route.topology_id, r_vec, res_spec
            )

            if verdict == "COMMIT_AUTHORITATIVE":
                self.state["batch_id"] = batch_before + 1
                self.state["selected_district_id"] = stop_id
                self.state["last_commit_receipt"] = f"PERMIT-{self.state['batch_id']}-{stop_id}-N{permit.nonce}-COMMIT"
            else:
                self.compensation_log.append(
                    {
                        "batch_id": batch_before,
                        "district_id": stop_id,
                        "t5_topology": chosen_route.topology_id,
                        "t12_residual": res_val,
                        "delta_s_auth": 0,
                    }
                )
                final_disposition = verdict
                stop_traces.append(
                    {
                        "district_id": stop_id,
                        "disposition": verdict,
                        "permit_nonce": permit.nonce,
                        "rho_auth": rho_auth,
                        "quarantined_after": q_flag,
                    }
                )
                break

            stop_traces.append(
                {
                    "district_id": stop_id,
                    "disposition": verdict,
                    "permit_nonce": permit.nonce,
                    "rho_auth": round(rho_auth, 4),
                    "rho_learn": round(rho_learn, 4),
                    "w_gov": round(w_gov, 4),
                    "quarantined_after": q_flag,
                }
            )

        self.state["speculation_horizon"] = horizon
        self.state["authority_disposition"] = final_disposition
        self.state["t5_topology"] = chosen_route.topology_id
        self.state["quarantined_topologies"] = [
            f"{p}:{m}:{t}" for (p, m, t), flag in sorted(self.governor.quarantined.items()) if flag
        ]

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "chosen_route": chosen_route.branch_id,
            "chosen_topology": chosen_route.topology_id,
            "disposition": final_disposition,
            "horizon_allowed": horizon,
            "horizon_executed": len(stop_traces),
            "stop_traces": stop_traces,
            "state": dict(self.state),
            "session_telemetry": self.export_telemetry(),
        }

    def export_telemetry(self) -> Dict[str, Any]:
        return {
            "decision_debt": dict(self.decision_debt),
            "quarantined_topologies": [
                f"{p}:{m}:{t}" for (p, m, t), flag in sorted(self.governor.quarantined.items()) if flag
            ],
            "compensation_events": len(self.compensation_log),
            "welford_profiles_tracked": len(self.governor.welford),
        }
