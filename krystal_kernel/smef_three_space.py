#!/usr/bin/env python3
"""
KRYSTAL KERNEL // SMEF THREE-SPACE CAUSAL EXECUTION CONTRACT (v3.1)
===================================================================
Implements the Frozen Experimental Contract Candidate (`INV-SMEF-1..7 v3.1`)
across three strictly separated optimization & authority spaces:
  1. Feasibility Space : VectorBudget3D, CausalSlackFilter, Quarantine, Anti-TOCTOU Ticket
  2. Preference Space  : Dimensionless ScalarUtility U(b), FeasibleGreedy & Exact 3D Knapsack
  3. Authority Space   : R_pre -> ActuationPermit (nonce) -> T12MeasurementReceipt -> R_commit

Constitutional Invariants:
  - UMA < UMA_SATURATION_THRESHOLD (0.78)
  - VITAL_MAX_HP == 6
  - Zero bare `assert` statements (all breaches raise `ContractViolation`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import math
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, ContractViolation

VALID_T7_PHASES: FrozenSet[str] = frozenset({"SHADOW_COMPUTE", "BLANKING", "SCANOUT"})
ADMISSIBLE_COMMIT_T7_PHASES: FrozenSet[str] = frozenset({"SHADOW_COMPUTE", "BLANKING"})


def require_finite_float(val: AnyNumber, name: str) -> float:
    """IEEE-754 finiteness guard rejecting NaN, +Inf, -Inf, and booleans."""
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ContractViolation(
            f"Non-finite IEEE-754 value in {name}: {val!r}",
            violation_code="ERR_SMEF_NONFINITE",
        )
    return float(val)


AnyNumber = float | int


class TrustKeyProvider:
    """Boundary provider for constant-time HMAC-SHA256 signing and verification."""

    def __init__(self, secret_bytes: bytes) -> None:
        if len(secret_bytes) < 16:
            raise ContractViolation(
                "Trust key must be at least 128 bits (16 bytes)",
                violation_code="ERR_SMEF_WEAK_KEY",
            )
        self._key = bytes(secret_bytes)

    def sign(self, payload: bytes) -> str:
        return hmac.new(self._key, payload, hashlib.sha256).hexdigest()

    def verify_constant_time(self, payload: bytes, expected_hex: str) -> bool:
        if not isinstance(expected_hex, str) or len(expected_hex) != 64:
            return False
        computed = self.sign(payload)
        return hmac.compare_digest(computed, expected_hex)


@dataclass(frozen=True)
class NormalizedVector3D:
    """Dimensionless ratio vector in [0.0, 1.0]^3 (unit: [1]^3)."""

    t_ratio: float
    m_ratio: float
    e_ratio: float

    def __post_init__(self) -> None:
        for name, val in (("t_ratio", self.t_ratio), ("m_ratio", self.m_ratio), ("e_ratio", self.e_ratio)):
            v = require_finite_float(val, f"NormalizedVector3D.{name}")
            if not (0.0 <= v <= 1.0):
                raise ContractViolation(
                    f"NormalizedVector3D.{name} out of [0, 1]: {v}",
                    violation_code="ERR_SMEF_RATIO_RANGE",
                )

    def hadamard(self, other: NormalizedVector3D) -> NormalizedVector3D:
        return NormalizedVector3D(
            self.t_ratio * other.t_ratio,
            self.m_ratio * other.m_ratio,
            self.e_ratio * other.e_ratio,
        )

    def min_component(self) -> float:
        return min(self.t_ratio, self.m_ratio, self.e_ratio)


@dataclass(frozen=True)
class PhysicalVector3D:
    """Physical resource vector with explicit KSL units: <us, kB, mJ>."""

    time_us: float
    memory_kb: float
    energy_mj: float

    def __post_init__(self) -> None:
        for name, val in (("time_us", self.time_us), ("memory_kb", self.memory_kb), ("energy_mj", self.energy_mj)):
            v = require_finite_float(val, f"PhysicalVector3D.{name}")
            if v < 0.0:
                raise ContractViolation(
                    f"Negative PhysicalVector3D.{name}: {v}",
                    violation_code="ERR_SMEF_NEGATIVE_PHYS",
                )

    def scale_by_dimensionless(self, norm: NormalizedVector3D) -> PhysicalVector3D:
        """INV-SMEF-2: Dimensional bridge B_phys = Q_available (*) S_eff."""
        return PhysicalVector3D(
            self.time_us * norm.t_ratio,
            self.memory_kb * norm.m_ratio,
            self.energy_mj * norm.e_ratio,
        )

    def dominates(self, cost: PhysicalVector3D) -> bool:
        """INV-SMEF-1: Coordinate-wise feasibility C(b) <= B_phys."""
        return (
            cost.time_us <= self.time_us
            and cost.memory_kb <= self.memory_kb
            and cost.energy_mj <= self.energy_mj
        )

    def add(self, other: PhysicalVector3D) -> PhysicalVector3D:
        return PhysicalVector3D(
            self.time_us + other.time_us,
            self.memory_kb + other.memory_kb,
            self.energy_mj + other.energy_mj,
        )

    def normalize_by_envelope(self, q_ref: PhysicalVector3D) -> Tuple[float, float, float]:
        if q_ref.time_us <= 0.0 or q_ref.memory_kb <= 0.0 or q_ref.energy_mj <= 0.0:
            raise ContractViolation(
                "Reference envelope Q_ref must have strictly positive components",
                violation_code="ERR_SMEF_ZERO_ENVELOPE",
            )
        return (
            self.time_us / q_ref.time_us,
            self.memory_kb / q_ref.memory_kb,
            self.energy_mj / q_ref.energy_mj,
        )


class CausalSlackFilter:
    """
    INV-SMEF-3: Constitutional Hard-Zeros (T7 SCANOUT, UMA >= 0.78, RAPL <= 0)
    combined with Calibrated Causal Policy Matrix (K_safe_default -> K_calibrated).
    """

    def __init__(self) -> None:
        self._calibrated_k: Dict[Tuple[str, str], NormalizedVector3D] = {
            ("ROW_MISS", "PREFETCH"): NormalizedVector3D(1.0, 0.0, 1.0),
            ("ROW_MISS", "LOCALITY_PREFETCH"): NormalizedVector3D(1.0, 0.35, 1.0),
            ("ROW_MISS", "LAYOUT_COMPACT"): NormalizedVector3D(1.0, 0.80, 1.0),
            ("BANK_CONFLICT", "PREFETCH"): NormalizedVector3D(1.0, 0.0, 1.0),
            ("TURNAROUND", "PREFETCH"): NormalizedVector3D(1.0, 0.0, 1.0),
            ("DRAM_REFRESH", "PURE_ALU"): NormalizedVector3D(1.0, 0.0, 1.0),
            ("QUEUE_DEPTH", "PREFETCH"): NormalizedVector3D(0.2, 0.0, 0.5),
            ("LOW_HEADROOM", "PREFETCH"): NormalizedVector3D(0.2, 0.0, 0.4),
            ("LOW_HEADROOM", "LAYOUT_COMPACT"): NormalizedVector3D(0.5, 0.3, 0.5),
            ("SERVICE_DEBT", "LAYOUT_COMPACT"): NormalizedVector3D(0.6, 0.4, 0.6),
        }

    def update_calibrated_factor(self, mcp_cause: str, op_class: str, new_k: NormalizedVector3D) -> None:
        self._calibrated_k[(mcp_cause, op_class)] = new_k

    def compute_effective_budget(
        self,
        q_available: PhysicalVector3D,
        s_raw: NormalizedVector3D,
        mcp_cause: str,
        op_class: str,
        t7_phase: str,
        uma_utilization: float,
        rapl_headroom_mj: float,
    ) -> Tuple[NormalizedVector3D, PhysicalVector3D]:
        if t7_phase not in VALID_T7_PHASES:
            raise ContractViolation(f"Invalid T7 phase: {t7_phase}", violation_code="ERR_SMEF_T7_PHASE")
        uma = require_finite_float(uma_utilization, "uma_utilization")
        rapl = require_finite_float(rapl_headroom_mj, "rapl_headroom_mj")

        # Layer 1: Constitutional Hard-Zeros (invariant across calibration)
        if rapl <= 0.0:
            hard_gate = NormalizedVector3D(0.0, 0.0, 0.0)
        elif t7_phase == "SCANOUT" or uma >= UMA_SATURATION_THRESHOLD:
            alu_cap = 0.25 if op_class == "PURE_ALU" and uma < UMA_SATURATION_THRESHOLD else 0.0
            hard_gate = NormalizedVector3D(alu_cap, 0.0, alu_cap)
        else:
            hard_gate = NormalizedVector3D(1.0, 1.0, 1.0)

        # Layer 2: Calibrated Causal Policy Matrix
        k_cause = self._calibrated_k.get((mcp_cause, op_class), NormalizedVector3D(1.0, 1.0, 1.0))
        s_eff = s_raw.hadamard(k_cause).hadamard(hard_gate)
        b_phys = q_available.scale_by_dimensionless(s_eff)
        return s_eff, b_phys


@dataclass(frozen=True)
class KslCompilationTicket:
    """INV-SMEF-6: Anti-TOCTOU 5-hash + passMask + HMAC compilation ticket."""

    topology_hash: str
    baseline_hash: str
    compiler_hash: str
    invariant_set_hash: str
    hardware_profile_hash: str
    pass_mask: int
    delta_q_active_batch: int
    hmac_digest: str

    @staticmethod
    def _serialize(
        topology_hash: str,
        baseline_hash: str,
        compiler_hash: str,
        invariant_set_hash: str,
        hardware_profile_hash: str,
        pass_mask: int,
        delta_q_active_batch: int,
    ) -> bytes:
        return (
            f"{topology_hash}|{baseline_hash}|{compiler_hash}|"
            f"{invariant_set_hash}|{hardware_profile_hash}|"
            f"{pass_mask}|{delta_q_active_batch}"
        ).encode("utf-8")

    @classmethod
    def issue(
        cls,
        key_provider: TrustKeyProvider,
        topology_hash: str,
        baseline_hash: str,
        compiler_hash: str,
        invariant_set_hash: str,
        hardware_profile_hash: str,
        pass_mask: int = 0x3F,
        delta_q_active_batch: int = 0,
    ) -> KslCompilationTicket:
        payload = cls._serialize(
            topology_hash,
            baseline_hash,
            compiler_hash,
            invariant_set_hash,
            hardware_profile_hash,
            pass_mask,
            delta_q_active_batch,
        )
        return cls(
            topology_hash=topology_hash,
            baseline_hash=baseline_hash,
            compiler_hash=compiler_hash,
            invariant_set_hash=invariant_set_hash,
            hardware_profile_hash=hardware_profile_hash,
            pass_mask=pass_mask,
            delta_q_active_batch=delta_q_active_batch,
            hmac_digest=key_provider.sign(payload),
        )

    def verify_at_time_of_use(
        self,
        key_provider: TrustKeyProvider,
        live_topology_hash: str,
        live_baseline_hash: str,
        live_compiler_hash: str,
        live_invariant_set_hash: str,
        live_hardware_profile_hash: str,
    ) -> None:
        if self.pass_mask != 0x3F:
            raise ContractViolation(
                f"Incomplete KSL pass mask: {hex(self.pass_mask)}",
                violation_code="ERR_SMEF_PASS_MASK",
            )
        if self.delta_q_active_batch != 0:
            raise ContractViolation(
                "Active batch mutated during topology compilation",
                violation_code="ERR_SMEF_ACTIVE_BATCH_MUTATED",
            )
        payload = self._serialize(
            self.topology_hash,
            self.baseline_hash,
            self.compiler_hash,
            self.invariant_set_hash,
            self.hardware_profile_hash,
            self.pass_mask,
            self.delta_q_active_batch,
        )
        if not key_provider.verify_constant_time(payload, self.hmac_digest):
            raise ContractViolation(
                "Compilation ticket HMAC verification failed",
                violation_code="ERR_SMEF_TICKET_HMAC",
            )
        if (
            self.topology_hash != live_topology_hash
            or self.baseline_hash != live_baseline_hash
            or self.compiler_hash != live_compiler_hash
            or self.invariant_set_hash != live_invariant_set_hash
            or self.hardware_profile_hash != live_hardware_profile_hash
        ):
            raise ContractViolation(
                "TOCTOU mismatch between ticket and live execution hashes",
                violation_code="ERR_SMEF_TICKET_TOCTOU",
            )


@dataclass(frozen=True)
class VectorT12ResidualSpec:
    """
    Vector-valued T12 residual specification separating I_+ tolerance coordinates
    from I_0 exact-zero invariant coordinates.
    """

    i_plus_tolerances: Mapping[str, float]
    i_zero_keys: FrozenSet[str]

    def __post_init__(self) -> None:
        if self.i_zero_keys & set(self.i_plus_tolerances.keys()):
            raise ContractViolation(
                "I_+ and I_0 coordinate sets must be disjoint",
                violation_code="ERR_SMEF_RESIDUAL_OVERLAP",
            )
        for k, eps in self.i_plus_tolerances.items():
            v = require_finite_float(eps, f"tolerance[{k}]")
            if v <= 0.0:
                raise ContractViolation(
                    f"Tolerance for {k} must be > 0, got {v}",
                    violation_code="ERR_SMEF_BAD_TOL",
                )

    def evaluate_vector_residual(self, residual_vec: Mapping[str, float]) -> Tuple[bool, float]:
        """Returns (commit_eligible, rho_auth). Raises ContractViolation on NaN/Inf/missing."""
        for j in self.i_zero_keys:
            if j not in residual_vec:
                raise ContractViolation(f"Missing I_0 coordinate: {j}", violation_code="ERR_SMEF_MISSING_I0")
            r_j = require_finite_float(residual_vec[j], f"residual_I0[{j}]")
            if r_j != 0.0:
                return False, float("inf")

        max_ratio = 0.0
        for i, eps in self.i_plus_tolerances.items():
            if i not in residual_vec:
                raise ContractViolation(f"Missing I_+ coordinate: {i}", violation_code="ERR_SMEF_MISSING_IP")
            r_i = require_finite_float(residual_vec[i], f"residual_I+[{i}]")
            ratio = abs(r_i) / eps
            if not math.isfinite(ratio):
                raise ContractViolation(f"Non-finite ratio on {i}", violation_code="ERR_SMEF_NONFINITE_RATIO")
            if ratio > max_ratio:
                max_ratio = ratio

        return (max_ratio <= 1.0), max_ratio


class WelfordStatsAccumulator:
    """Online mean & sample standard deviation (Welford's algorithm) for SpeculationHorizon."""

    def __init__(self, prior_mean: float = 0.25, prior_sigma: float = 0.15) -> None:
        self.n: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0
        self.prior_mean = require_finite_float(prior_mean, "prior_mean")
        self.prior_sigma = require_finite_float(prior_sigma, "prior_sigma")

    def update(self, x: float) -> None:
        val = require_finite_float(x, "welford_sample")
        self.n += 1
        delta = val - self.mean
        self.mean += delta / self.n
        delta2 = val - self.mean
        self.m2 += delta * delta2

    @property
    def sample_sigma(self) -> float:
        if self.n < 2:
            return self.prior_sigma
        return math.sqrt(max(0.0, self.m2 / (self.n - 1)))

    def conservative_error_scale(self, k_sigma: float = 1.0) -> float:
        if self.n < 2:
            return self.prior_mean + k_sigma * self.prior_sigma
        return self.mean + k_sigma * self.sample_sigma


class CausalGovernor:
    """
    INV-SMEF-4 & INV-SMEF-5: Bounded Adaptive Reliability Estimator, N_trip Circuit Breaker,
    explicit rho_auth vs rho_learning_cap projection, and closed-form logarithmic horizon.
    """

    def __init__(
        self,
        ewma_gamma: float = 0.8,
        n_trip: int = 3,
        rho_learning_cap: float = 2.0,
    ) -> None:
        if not (0.0 < ewma_gamma < 1.0):
            raise ContractViolation("ewma_gamma must be in (0, 1)", violation_code="ERR_SMEF_GAMMA")
        if n_trip < 1:
            raise ContractViolation("n_trip must be >= 1", violation_code="ERR_SMEF_NTRIP")
        if not math.isfinite(rho_learning_cap) or rho_learning_cap <= 1.0:
            raise ContractViolation("rho_learning_cap must be finite and > 1.0", violation_code="ERR_SMEF_RHO_CAP")
        self.gamma = ewma_gamma
        self.n_trip = n_trip
        self.rho_learning_cap = rho_learning_cap
        self.w_gov: Dict[Tuple[str, str, str], float] = {}
        self.welford: Dict[Tuple[str, str, str], WelfordStatsAccumulator] = {}
        self.consecutive_fails: Dict[Tuple[str, str, str], int] = {}
        self.quarantined: Dict[Tuple[str, str, str], bool] = {}

    def is_quarantined(self, rpe_profile: str, mcp_cause: str, topology_id: str) -> bool:
        return self.quarantined.get((rpe_profile, mcp_cause, topology_id), False)

    def get_reliability(self, rpe_profile: str, mcp_cause: str, topology_id: str) -> float:
        return self.w_gov.get((rpe_profile, mcp_cause, topology_id), 0.75)

    def get_error_scale(self, rpe_profile: str, mcp_cause: str, topology_id: str, k_sigma: float = 1.0) -> float:
        acc = self.welford.get((rpe_profile, mcp_cause, topology_id))
        return acc.conservative_error_scale(k_sigma=k_sigma) if acc is not None else 0.40

    def record_t12_vector_outcome(
        self,
        rpe_profile: str,
        mcp_cause: str,
        topology_id: str,
        residual_vec: Mapping[str, float],
        spec: VectorT12ResidualSpec,
    ) -> Tuple[bool, float, float, float, bool]:
        passed, rho_auth = spec.evaluate_vector_residual(residual_vec)
        rho_learn = min(self.rho_learning_cap, rho_auth)
        key = (rpe_profile, mcp_cause, topology_id)

        prev_w = self.w_gov.get(key, 0.75)
        instant_rel = 0.0 if math.isinf(rho_auth) else math.exp(-rho_auth)
        new_w = max(0.0, min(1.0, self.gamma * prev_w + (1.0 - self.gamma) * instant_rel))
        self.w_gov[key] = new_w

        acc = self.welford.setdefault(key, WelfordStatsAccumulator())
        acc.update(rho_learn)

        if not passed:
            fails = self.consecutive_fails.get(key, 0) + 1
            self.consecutive_fails[key] = fails
            if fails >= self.n_trip:
                self.quarantined[key] = True
        else:
            self.consecutive_fails[key] = 0

        return passed, rho_auth, rho_learn, new_w, self.quarantined.get(key, False)

    def compute_horizon(
        self,
        rpe_profile: str,
        mcp_cause: str,
        topology_id: str,
        lipschitz_l: float,
        eff_slack_min: float = 0.5,
        service_debt_dmc: float = 0.0,
        steps_to_commit: int = 8,
        k_sigma: float = 1.0,
        h_max: int = 8,
    ) -> int:
        if self.is_quarantined(rpe_profile, mcp_cause, topology_id):
            return 0
        if eff_slack_min <= 0.05 or steps_to_commit <= 0:
            return 0
        require_finite_float(lipschitz_l, "lipschitz_l")
        if lipschitz_l <= 0.0:
            raise ContractViolation("lipschitz_l must be > 0", violation_code="ERR_SMEF_LIPSCHITZ")

        key = (rpe_profile, mcp_cause, topology_id)
        acc = self.welford.get(key, WelfordStatsAccumulator())
        e_1 = acc.conservative_error_scale(k_sigma=k_sigma)
        eps_norm = 1.0

        if e_1 <= 0.0:
            h_err = h_max
        elif eps_norm < e_1:
            h_err = 0
        elif abs(lipschitz_l - 1.0) < 1e-9:
            h_err = int(math.floor(eps_norm / e_1))
        elif lipschitz_l > 1.0:
            arg = 1.0 + ((lipschitz_l - 1.0) * eps_norm) / e_1
            h_err = int(math.floor(math.log(arg) / math.log(lipschitz_l)))
        else:
            if (e_1 / (1.0 - lipschitz_l)) <= eps_norm:
                h_err = h_max
            else:
                arg = 1.0 - ((1.0 - lipschitz_l) * eps_norm) / e_1
                h_err = int(math.floor(math.log(arg) / math.log(lipschitz_l)))

        h_res = int(math.floor(8.0 * eff_slack_min / (1.0 + max(0.0, service_debt_dmc))))
        return max(0, min(h_max, steps_to_commit, h_err, h_res))


@dataclass(frozen=True)
class BranchCandidate:
    branch_id: str
    topology_id: str
    op_class: str
    steps_required: int
    lipschitz_l: float
    cost_phys: PhysicalVector3D
    saved_latency_us: float
    rollback_cost_us: float
    confidence: float
    decision_debt: float
    ticket: KslCompilationTicket
    live_hashes: Tuple[str, str, str, str, str]

    def __post_init__(self) -> None:
        conf = require_finite_float(self.confidence, "confidence")
        require_finite_float(self.saved_latency_us, "saved_latency_us")
        require_finite_float(self.rollback_cost_us, "rollback_cost_us")
        require_finite_float(self.decision_debt, "decision_debt")
        if not (0.0 <= conf <= 1.0):
            raise ContractViolation("Confidence must be in [0, 1]", violation_code="ERR_SMEF_CONF")
        if self.steps_required < 1:
            raise ContractViolation("steps_required must be >= 1", violation_code="ERR_SMEF_STEPS")


@dataclass(frozen=True)
class FeasibleSetToken:
    """Type-gated token issued exclusively by FeasibilitySpaceGate."""

    rpe_profile: str
    mcp_cause: str
    q_available: PhysicalVector3D
    b_phys_envelope: PhysicalVector3D
    admitted: Tuple[Tuple[BranchCandidate, float], ...]
    _issued_by_gate: bool = False

    def __post_init__(self) -> None:
        if not self._issued_by_gate:
            raise ContractViolation(
                "FeasibleSetToken may only be constructed by FeasibilitySpaceGate",
                violation_code="ERR_SMEF_FORGED_TOKEN",
            )


def compute_dimensionless_scalar_utility(
    branch: BranchCandidate,
    w_gov_reliability: float,
    q_ref: PhysicalVector3D,
    d_max: float,
    weights: Tuple[float, float, Tuple[float, float, float], float] = (1.0, 0.25, (0.3, 0.3, 0.3), 0.5),
) -> float:
    """Dimensionless ScalarUtility U(b) normalized by Q_ref and d_max."""
    if d_max <= 0.0:
        raise ContractViolation("d_max must be positive", violation_code="ERR_SMEF_DMAX")
    w_l, w_d, (w_ct, w_cm, w_ce), w_rb = weights
    l_hat = branch.saved_latency_us / q_ref.time_us
    rb_hat = branch.rollback_cost_us / q_ref.time_us
    d_hat = min(1.0, branch.decision_debt / d_max)
    ct_hat, cm_hat, ce_hat = branch.cost_phys.normalize_by_envelope(q_ref)
    return round(
        (w_l * l_hat * branch.confidence * w_gov_reliability)
        + (w_d * d_hat)
        - ((w_ct * ct_hat) + (w_cm * cm_hat) + (w_ce * ce_hat))
        - (w_rb * (1.0 - branch.confidence) * rb_hat),
        6,
    )


class FeasibilitySpaceGate:
    """Constructs F(t) after quarantine, TOCTOU ticket, causal budget, and horizon gates."""

    @staticmethod
    def construct_feasible_future_set(
        candidates: Sequence[BranchCandidate],
        governor: CausalGovernor,
        slack_filter: CausalSlackFilter,
        key_provider: TrustKeyProvider,
        rpe_profile: str,
        mcp_cause: str,
        t7_phase: str,
        q_available: PhysicalVector3D,
        s_raw: NormalizedVector3D,
        uma_utilization: float,
        rapl_headroom_mj: float,
        service_debt_dmc: float = 0.0,
        steps_to_commit: int = 8,
        d_max: float = 10.0,
    ) -> FeasibleSetToken:
        admitted_list: List[Tuple[BranchCandidate, float]] = []
        _, global_b_phys = slack_filter.compute_effective_budget(
            q_available, s_raw, mcp_cause, "LAYOUT_COMPACT", t7_phase, uma_utilization, rapl_headroom_mj
        )

        for cand in candidates:
            if governor.is_quarantined(rpe_profile, mcp_cause, cand.topology_id):
                continue
            try:
                cand.ticket.verify_at_time_of_use(key_provider, *cand.live_hashes)
            except ContractViolation:
                continue

            s_eff, b_phys_op = slack_filter.compute_effective_budget(
                q_available,
                s_raw,
                mcp_cause,
                cand.op_class,
                t7_phase,
                uma_utilization,
                rapl_headroom_mj,
            )
            if not b_phys_op.dominates(cand.cost_phys):
                continue

            h_allowed = governor.compute_horizon(
                rpe_profile=rpe_profile,
                mcp_cause=mcp_cause,
                topology_id=cand.topology_id,
                lipschitz_l=cand.lipschitz_l,
                eff_slack_min=s_eff.min_component(),
                service_debt_dmc=service_debt_dmc,
                steps_to_commit=steps_to_commit,
            )
            w_rel = governor.get_reliability(rpe_profile, mcp_cause, cand.topology_id)
            if cand.steps_required == 1:
                # Single-step branch does not compound error across unvalidated steps;
                # gated by quarantine (checked above) and T7/UMA/RAPL slack.
                if s_eff.min_component() <= 0.05 or steps_to_commit < 1:
                    continue
            elif cand.steps_required > h_allowed:
                continue

            u_val = compute_dimensionless_scalar_utility(cand, w_rel, q_available, d_max)
            if u_val > 0.0:
                admitted_list.append((cand, u_val))

        return FeasibleSetToken(
            rpe_profile=rpe_profile,
            mcp_cause=mcp_cause,
            q_available=q_available,
            b_phys_envelope=global_b_phys,
            admitted=tuple(admitted_list),
            _issued_by_gate=True,
        )


def select_feasible_greedy(token: FeasibleSetToken, max_branches: int) -> List[BranchCandidate]:
    """Fast O(N log N) greedy subset selector over FeasibleSetToken."""
    if not isinstance(token, FeasibleSetToken):
        raise ContractViolation("Requires FeasibleSetToken", violation_code="ERR_SMEF_BAD_TOKEN")
    ordered = sorted(token.admitted, key=lambda item: item[1], reverse=True)
    selected: List[BranchCandidate] = []
    acc = PhysicalVector3D(0.0, 0.0, 0.0)
    for cand, u_val in ordered:
        if u_val <= 0.0 or len(selected) >= max_branches:
            continue
        next_acc = acc.add(cand.cost_phys)
        if token.b_phys_envelope.dominates(next_acc):
            selected.append(cand)
            acc = next_acc
    return selected


def select_exact_bounded_knapsack(token: FeasibleSetToken, max_branches: int) -> List[BranchCandidate]:
    """Exact 0-1 multidimensional knapsack selector over small feasible sets (|F| <= 12)."""
    if not isinstance(token, FeasibleSetToken):
        raise ContractViolation("Requires FeasibleSetToken", violation_code="ERR_SMEF_BAD_TOKEN")
    items = token.admitted
    n = len(items)
    if n > 12:
        raise ContractViolation(
            "ExactBoundedKnapsack requires |F| <= 12; use select_feasible_greedy",
            violation_code="ERR_SMEF_KNAPSACK_LIMIT",
        )
    best_u = 0.0
    best_sub: List[BranchCandidate] = []
    for mask in range(1, 1 << n):
        if mask.bit_count() > max_branches:
            continue
        acc = PhysicalVector3D(0.0, 0.0, 0.0)
        tot_u = 0.0
        sub: List[BranchCandidate] = []
        valid = True
        for i in range(n):
            if (mask >> i) & 1:
                cand, u_val = items[i]
                acc = acc.add(cand.cost_phys)
                if not token.b_phys_envelope.dominates(acc):
                    valid = False
                    break
                tot_u += u_val
                sub.append(cand)
        if valid and tot_u > best_u:
            best_u = tot_u
            best_sub = sub
    return best_sub


@dataclass(frozen=True)
class ActuationPermit:
    permit_id: str
    branch_id: str
    topology_hash: str
    batch_id: int
    transition_hash: str
    nonce: int
    ticket_digest: str
    hmac_signature: str

    def serialize_payload(self) -> bytes:
        return (
            f"{self.permit_id}|{self.branch_id}|{self.topology_hash}|"
            f"{self.batch_id}|{self.transition_hash}|{self.nonce}|{self.ticket_digest}"
        ).encode("utf-8")


@dataclass(frozen=True)
class T12MeasurementReceipt:
    permit_id: str
    branch_id: str
    batch_id: int
    nonce: int
    residual_vec: Mapping[str, float]
    measured_invariants_ok: bool
    hmac_signature: str

    @staticmethod
    def serialize_payload(
        permit_id: str,
        branch_id: str,
        batch_id: int,
        nonce: int,
        residual_vec: Mapping[str, float],
        measured_invariants_ok: bool,
    ) -> bytes:
        sorted_items = "|".join(
            f"{k}:{require_finite_float(v, k):.8f}" for k, v in sorted(residual_vec.items())
        )
        return (
            f"{permit_id}|{branch_id}|{batch_id}|{nonce}|"
            f"{int(measured_invariants_ok)}|{sorted_items}"
        ).encode("utf-8")

    @classmethod
    def issue(
        cls,
        key_provider: TrustKeyProvider,
        permit: ActuationPermit,
        residual_vec: Mapping[str, float],
        measured_invariants_ok: bool,
    ) -> T12MeasurementReceipt:
        payload = cls.serialize_payload(
            permit.permit_id,
            permit.branch_id,
            permit.batch_id,
            permit.nonce,
            residual_vec,
            measured_invariants_ok,
        )
        return cls(
            permit_id=permit.permit_id,
            branch_id=permit.branch_id,
            batch_id=permit.batch_id,
            nonce=permit.nonce,
            residual_vec=dict(residual_vec),
            measured_invariants_ok=measured_invariants_ok,
            hmac_signature=key_provider.sign(payload),
        )


class AuthoritySpaceCoordinator:
    """
    INV-SMEF-7: Enforces R_pre -> ActuationPermit -> T12MeasurementReceipt -> R_commit
    with strict one-time nonce consumption and cross-branch swap protection.
    """

    def __init__(self, key_provider: TrustKeyProvider) -> None:
        self._key_provider = key_provider
        self._nonce_seq: int = 0
        self._active_permits: Dict[int, ActuationPermit] = {}
        self._consumed_nonces: Set[int] = set()

    def evaluate_pre_actuation_region(
        self,
        branch: BranchCandidate,
        batch_id: int,
        transition_hash: str,
        at_batch_boundary: bool,
        t7_phase: str,
        authority_precond_ok: bool,
        shadow_invariants_ok: bool,
        available_headroom: PhysicalVector3D,
    ) -> Tuple[str, Optional[ActuationPermit]]:
        if t7_phase not in VALID_T7_PHASES:
            raise ContractViolation(f"Unknown T7 phase: {t7_phase}", violation_code="ERR_SMEF_T7_PHASE")
        branch.ticket.verify_at_time_of_use(self._key_provider, *branch.live_hashes)

        if not (authority_precond_ok and shadow_invariants_ok):
            return "DISCARD", None
        if not available_headroom.dominates(branch.cost_phys):
            return "DISCARD", None
        if not at_batch_boundary or t7_phase not in ADMISSIBLE_COMMIT_T7_PHASES:
            return "READY_HOLD", None

        self._nonce_seq += 1
        nonce = self._nonce_seq
        permit_id = f"PERMIT-{batch_id}-{branch.branch_id}-{nonce}"
        unsigned = ActuationPermit(
            permit_id=permit_id,
            branch_id=branch.branch_id,
            topology_hash=branch.ticket.topology_hash,
            batch_id=batch_id,
            transition_hash=transition_hash,
            nonce=nonce,
            ticket_digest=branch.ticket.hmac_digest,
            hmac_signature="",
        )
        sig = self._key_provider.sign(unsigned.serialize_payload())
        signed_permit = ActuationPermit(
            permit_id=permit_id,
            branch_id=branch.branch_id,
            topology_hash=branch.ticket.topology_hash,
            batch_id=batch_id,
            transition_hash=transition_hash,
            nonce=nonce,
            ticket_digest=branch.ticket.hmac_digest,
            hmac_signature=sig,
        )
        self._active_permits[nonce] = signed_permit
        return "AUTHORIZE_ACTUATION", signed_permit

    def evaluate_authoritative_commit_region(
        self,
        permit: ActuationPermit,
        receipt: T12MeasurementReceipt,
        residual_spec: VectorT12ResidualSpec,
    ) -> str:
        if not self._key_provider.verify_constant_time(permit.serialize_payload(), permit.hmac_signature):
            raise ContractViolation("Forged or tampered ActuationPermit", violation_code="ERR_SMEF_PERMIT_HMAC")
        expected_receipt_payload = T12MeasurementReceipt.serialize_payload(
            receipt.permit_id,
            receipt.branch_id,
            receipt.batch_id,
            receipt.nonce,
            receipt.residual_vec,
            receipt.measured_invariants_ok,
        )
        if not self._key_provider.verify_constant_time(expected_receipt_payload, receipt.hmac_signature):
            raise ContractViolation("Forged or tampered T12MeasurementReceipt", violation_code="ERR_SMEF_RECEIPT_HMAC")

        if permit.nonce in self._consumed_nonces or permit.nonce not in self._active_permits:
            raise ContractViolation("Replay or unknown ActuationPermit nonce", violation_code="ERR_SMEF_NONCE_REPLAY")
        if (
            receipt.permit_id != permit.permit_id
            or receipt.branch_id != permit.branch_id
            or receipt.batch_id != permit.batch_id
            or receipt.nonce != permit.nonce
        ):
            raise ContractViolation(
                f"Cross-branch/batch receipt swap: permit=({permit.branch_id}, {permit.batch_id}) "
                f"vs receipt=({receipt.branch_id}, {receipt.batch_id})",
                violation_code="ERR_SMEF_CROSS_SWAP",
            )

        self._consumed_nonces.add(permit.nonce)
        del self._active_permits[permit.nonce]

        t12_ok, _ = residual_spec.evaluate_vector_residual(receipt.residual_vec)
        if receipt.measured_invariants_ok and t12_ok:
            return "COMMIT_AUTHORITATIVE"
        return "HOLD_AUTH_AND_COMPENSATE"
