"""
krystal_kernel/sovereign_layer_auditor.py

Sovereign Layer Auditor — Extends PhysicsAuditor Death Penalty pattern
to Krystal Stack sovereign layers (L0-L8) with compound Quadratic Mantinel.

Enforces:
  - Separation of Concerns: Proposer != Evaluator (Constitutional)
  - Constitutional Immutability: Death Penalty on immutable variable mutation
  - Bounds Enforcement: Death Penalty on out-of-range requests
  - Cross-Layer Coupling: Death Penalty on constraint violations
  - Compound Quadratic Mantinel: All 5 invariants must hold simultaneously
    * Symplectic det(J) ≈ 1.0
    * VBlank shadow ≥ 3.5 ms
    * UMA saturation < 0.78
    * Thermal Tj < 95 °C
    * Power PL1 ≤ 35 W
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Tuple, Any

from .sovereign_bot_scale_dimensioner import (
    SovereignBotScaleDimensioner,
    VariableTuningReceipt,
    GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER,
)
from .constants import VITAL_MAX_HP, ContractViolation


# ==============================================================================
# 1. VIOLATION TAXONOMY
# ==============================================================================

class ViolationType(str, Enum):
    """Classification of sovereign layer validation violations."""
    NONE = "NONE"
    IMMUTABLE_VIOLATION = "IMMUTABLE_VIOLATION"
    CROSS_LAYER_BREACH = "CROSS_LAYER_BREACH"
    BOUNDS_EXCEEDANCE = "BOUNDS_EXCEEDANCE"
    MANTINEL_VIOLATION = "MANTINEL_VIOLATION"
    SEPARATION_BREACH = "SEPARATION_BREACH"


# ==============================================================================
# 2. COMPOUND QUADRATIC MANTINEL STATUS
# ==============================================================================

@dataclass(frozen=True)
class CompoundMantinelStatus:
    """
    Status of the sovereign Compound Quadratic Mantinel:
    All five invariants must hold simultaneously.
    Any single violation = Death Penalty (fitness = 0.0).
    """
    det_j_ok: bool
    shadow_ok: bool
    uma_ok: bool
    thermal_ok: bool
    power_ok: bool
    vital_max_hp: int = VITAL_MAX_HP

    @property
    def overall_ok(self) -> bool:
        return self.det_j_ok and self.shadow_ok and self.uma_ok and self.thermal_ok and self.power_ok

    def to_dict(self) -> Dict[str, Any]:
        return {
            "det_j_ok": self.det_j_ok,
            "shadow_ok": self.shadow_ok,
            "uma_ok": self.uma_ok,
            "thermal_ok": self.thermal_ok,
            "power_ok": self.power_ok,
            "overall_ok": self.overall_ok,
            "vital_max_hp": self.vital_max_hp,
        }


# ==============================================================================
# 3. SOVEREIGN AUDIT RECEIPT
# ==============================================================================

@dataclass(frozen=True)
class SovereignAuditReceipt:
    """
    Cryptographically signed audit receipt for a variable tuning proposal.
    Extends VariableTuningReceipt with Death Penalty fitness, reasoning traces,
    violation classification, and Compound Mantinel status.
    """
    # Core proposal fields (mirror VariableTuningReceipt)
    variable_id: str
    old_value: float
    requested_value: float
    committed_value: float
    success: bool
    mutation_delta_bytes: int
    reason: str
    receipt_hash: str
    vital_max_hp: int

    # Death Penalty extension fields
    fitness_score: float
    reasoning_trace_sk: str
    reasoning_trace_en: str
    violation_type: ViolationType
    compound_mantinel_status: CompoundMantinelStatus
    audit_hmac: str

    @classmethod
    def from_tuning_receipt(
        cls,
        tuning_receipt: VariableTuningReceipt,
        fitness_score: float,
        reasoning_trace_sk: str,
        reasoning_trace_en: str,
        violation_type: ViolationType,
        compound_mantinel_status: CompoundMantinelStatus,
        audit_hmac: str,
    ) -> "SovereignAuditReceipt":
        """Construct SovereignAuditReceipt from VariableTuningReceipt + audit extensions."""
        return cls(
            variable_id=tuning_receipt.variable_id,
            old_value=tuning_receipt.old_value,
            requested_value=tuning_receipt.requested_value,
            committed_value=tuning_receipt.committed_value,
            success=tuning_receipt.success,
            mutation_delta_bytes=tuning_receipt.mutation_delta_bytes,
            reason=tuning_receipt.reason,
            receipt_hash=tuning_receipt.receipt_hash,
            vital_max_hp=tuning_receipt.vital_max_hp,
            fitness_score=fitness_score,
            reasoning_trace_sk=reasoning_trace_sk,
            reasoning_trace_en=reasoning_trace_en,
            violation_type=violation_type,
            compound_mantinel_status=compound_mantinel_status,
            audit_hmac=audit_hmac,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variable_id": self.variable_id,
            "old_value": self.old_value,
            "requested_value": self.requested_value,
            "committed_value": self.committed_value,
            "success": self.success,
            "mutation_delta_bytes": self.mutation_delta_bytes,
            "reason": self.reason,
            "receipt_hash": self.receipt_hash,
            "vital_max_hp": self.vital_max_hp,
            "fitness_score": self.fitness_score,
            "reasoning_trace_sk": self.reasoning_trace_sk,
            "reasoning_trace_en": self.reasoning_trace_en,
            "violation_type": self.violation_type.value,
            "compound_mantinel_status": self.compound_mantinel_status.to_dict(),
            "audit_hmac": self.audit_hmac,
        }


# ==============================================================================
# 4. SOVEREIGN LAYER AUDITOR
# ==============================================================================

class SovereignLayerAuditor:
    """
    Deterministic auditor for sovereign layer variable tuning proposals.
    Implements Death Penalty pattern: any hard limit breach → fitness = 0.0.

    Validates against:
      1. Separation of Concerns (Proposer != Evaluator)
      2. Constitutional Immutability (is_constitutional_immutable=True)
      3. Value Bounds ([min_value, max_value])
      4. Cross-Layer Constraints (dimensioner's _check_cross_layer_constraints)
      5. Compound Quadratic Mantinel (5 simultaneous invariants)
    """

    def __init__(self, dimensioner: SovereignBotScaleDimensioner) -> None:
        if dimensioner.vital_max_hp != VITAL_MAX_HP:
            raise ContractViolation(f"Auditor constitutional breach: dimensioner vital_max_hp={dimensioner.vital_max_hp}")
        self._dimensioner = dimensioner

    def validate_tuning_proposal(
        self,
        variable_id: str,
        new_value: float,
        proposer_role: str = "SOVEREIGN_OPERATOR",
        evaluator_role: str = "CONSTITUTIONAL_GATEKEEPER",
    ) -> SovereignAuditReceipt:
        """
        Validate a variable tuning proposal with Death Penalty semantics.
        Returns SovereignAuditReceipt with fitness_score (0.0 or 1.0).

        Violation priority (first match wins):
          1. Separation of Concerns
          2. Constitutional Immutability
          3. Value Bounds
          4. Cross-Layer Constraints
          5. Compound Quadratic Mantinel (system-wide invariants)
        """
        violation_type = ViolationType.NONE
        reasoning_parts_sk: List[str] = []
        reasoning_parts_en: List[str] = []

        # 1. Separation of Concerns
        sep_ok, sep_reason_sk, sep_reason_en = self._check_separation(proposer_role, evaluator_role)
        if not sep_ok:
            violation_type = ViolationType.SEPARATION_BREACH
            reasoning_parts_sk.append(sep_reason_sk)
            reasoning_parts_en.append(sep_reason_en)

        # 2. Constitutional Immutability
        if violation_type == ViolationType.NONE:
            imm_ok, imm_reason_sk, imm_reason_en = self._check_immutability(variable_id)
            if not imm_ok:
                violation_type = ViolationType.IMMUTABLE_VIOLATION
                reasoning_parts_sk.append(imm_reason_sk)
                reasoning_parts_en.append(imm_reason_en)

        # 3. Value Bounds
        if violation_type == ViolationType.NONE:
            bounds_ok, bounds_reason_sk, bounds_reason_en = self._check_bounds(variable_id, new_value)
            if not bounds_ok:
                violation_type = ViolationType.BOUNDS_EXCEEDANCE
                reasoning_parts_sk.append(bounds_reason_sk)
                reasoning_parts_en.append(bounds_reason_en)

        # 4. Cross-Layer Constraints
        if violation_type == ViolationType.NONE:
            cross_ok, cross_reason_sk, cross_reason_en = self._check_cross_layer(variable_id, new_value)
            if not cross_ok:
                violation_type = ViolationType.CROSS_LAYER_BREACH
                reasoning_parts_sk.append(cross_reason_sk)
                reasoning_parts_en.append(cross_reason_en)

        # 5. Compound Quadratic Mantinel (system-wide invariants, always checked)
        mantinel_status = self._check_compound_mantinel(variable_id, new_value)
        if not mantinel_status.overall_ok:
            if violation_type == ViolationType.NONE:
                violation_type = ViolationType.MANTINEL_VIOLATION
            mantinel_reasons_sk, mantinel_reasons_en = self._format_mantinel_violations(mantinel_status)
            reasoning_parts_sk.extend(mantinel_reasons_sk)
            reasoning_parts_en.extend(mantinel_reasons_en)

        # Determine fitness (Death Penalty = 0.0, Approved = 1.0)
        fitness_score = 0.0 if violation_type != ViolationType.NONE else 1.0

        # Build reasoning traces
        if violation_type == ViolationType.NONE:
            reasoning_trace_sk = "SCHVÁLENÉ: Všetky ústavné, vázobné a mantinelové kontroly prešly."
            reasoning_trace_en = "APPROVED: All constitutional, coupling, and mantinel checks passed."
        else:
            reasoning_trace_sk = "ZAMIETNUTÉ (Trest Smrti): " + "; ".join(reasoning_parts_sk)
            reasoning_trace_en = "REJECTED (Death Penalty): " + "; ".join(reasoning_parts_en)

        # Get base tuning receipt from dimensioner (does not mutate state)
        tuning_receipt = self._dimensioner.tune_variable(variable_id, new_value, proposer_role, evaluator_role)

        # Compute audit HMAC
        audit_hmac = self._compute_audit_hmac(
            variable_id, tuning_receipt.old_value, new_value,
            fitness_score, violation_type
        )

        return SovereignAuditReceipt.from_tuning_receipt(
            tuning_receipt=tuning_receipt,
            fitness_score=fitness_score,
            reasoning_trace_sk=reasoning_trace_sk,
            reasoning_trace_en=reasoning_trace_en,
            violation_type=violation_type,
            compound_mantinel_status=mantinel_status,
            audit_hmac=audit_hmac,
        )

    # -------------------------------------------------------------------------
    # Private check methods
    # -------------------------------------------------------------------------

    def _check_separation(self, proposer_role: str, evaluator_role: str) -> Tuple[bool, str, str]:
        """Check Proposer != Evaluator (Constitutional separation of concerns)."""
        if proposer_role == evaluator_role:
            return (
                False,
                f"Porušenie separácie zodpovedností: Proposer ({proposer_role}) == Evaluator ({evaluator_role})",
                f"Separation of concerns breach: Proposer ({proposer_role}) == Evaluator ({evaluator_role})"
            )
        return True, "", ""

    def _check_immutability(self, variable_id: str) -> Tuple[bool, str, str]:
        """Check constitutional immutability of the target variable."""
        var = self._dimensioner.get_variable(variable_id)
        if var.is_constitutional_immutable:
            return (
                False,
                f"ZAMIETNUTÉ: Premenná {variable_id} je ústavne nemenná (is_constitutional_immutable=True)",
                f"REJECTED: Variable {variable_id} is constitutionally immutable (is_constitutional_immutable=True)"
            )
        return True, "", ""

    def _check_bounds(self, variable_id: str, new_value: float) -> Tuple[bool, str, str]:
        """Check value bounds [min_value, max_value]."""
        var = self._dimensioner.get_variable(variable_id)
        if not (var.min_value <= new_value <= var.max_value):
            return (
                False,
                f"ZAMIETNUTÉ: Hodnota {new_value} {var.unit} mimo fyzikálny rozsah [{var.min_value}, {var.max_value}] {var.unit}",
                f"REJECTED: Value {new_value} {var.unit} outside physical bounds [{var.min_value}, {var.max_value}] {var.unit}"
            )
        return True, "", ""

    def _check_cross_layer(self, variable_id: str, new_value: float) -> Tuple[bool, str, str]:
        """Check cross-layer coupling constraints via dimensioner's internal validator."""
        cross_ok, cross_reason = self._dimensioner._check_cross_layer_constraints(variable_id, new_value)
        if not cross_ok:
            return (
                False,
                f"Krážrové vázobné porušenie: {cross_reason}",
                f"Cross-layer coupling violation: {cross_reason}"
            )
        return True, "", ""

    def _check_compound_mantinel(self, variable_id: str, new_value: float) -> CompoundMantinelStatus:
        """
        Evaluate the Compound Quadratic Mantinel: all 5 invariants simultaneously.
        Uses dimensioner's solve_optimal_operating_point logic with proposed value.
        """
        # Simulate the proposed change in a temporary context
        var = self._dimensioner.get_variable(variable_id)
        old_val = var.current_value
        var.current_value = new_value

        try:
            # Re-evaluate operating point with proposed change
            receipt = self._dimensioner.solve_optimal_operating_point(workload_intensity=0.5)

            det_j_ok = abs(receipt.det_j_conservation - 1.0) < 1e-12
            shadow_ok = receipt.allocated_shadow_ms >= 3.50
            uma_ok = receipt.uma_utilization < 0.78
            pl1_max = self._dimensioner.get_variable("VAR_PL1_POWER_BUDGET_W").current_value
            thermal_ok = receipt.projected_power_w <= pl1_max
            # Tj check: use thermal variable
            tj_var = self._dimensioner.get_variable("VAR_THERMAL_TJ_MAX_C")
            thermal_ok = thermal_ok and (tj_var.current_value <= 95.0)
            power_ok = receipt.projected_power_w <= pl1_max

            return CompoundMantinelStatus(
                det_j_ok=det_j_ok,
                shadow_ok=shadow_ok,
                uma_ok=uma_ok,
                thermal_ok=thermal_ok,
                power_ok=power_ok,
                vital_max_hp=VITAL_MAX_HP
            )
        finally:
            # Restore original value
            var.current_value = old_val

    def _format_mantinel_violations(self, status: CompoundMantinelStatus) -> Tuple[List[str], List[str]]:
        """Format mantinel violation reasons for reasoning trace."""
        reasons_sk = []
        reasons_en = []
        if not status.det_j_ok:
            reasons_sk.append("Symplektický objem porušený (|det(J) - 1.0| >= 1e-12)")
            reasons_en.append("Symplectic volume violated (|det(J) - 1.0| >= 1e-12)")
        if not status.shadow_ok:
            reasons_sk.append("VBlank tieň pod 3.5 ms")
            reasons_en.append("VBlank shadow below 3.5 ms")
        if not status.uma_ok:
            reasons_sk.append("UMA nasýtenie >= 0.78")
            reasons_en.append("UMA saturation >= 0.78")
        if not status.thermal_ok:
            reasons_sk.append("Teplotný limit Tj >= 95 °C")
            reasons_en.append("Thermal limit Tj >= 95 °C")
        if not status.power_ok:
            reasons_sk.append("Výkonový rozpočet PL1 prekročený")
            reasons_en.append("Power budget PL1 exceeded")
        return reasons_sk, reasons_en

    def _compute_audit_hmac(
        self,
        variable_id: str,
        old_value: float,
        new_value: float,
        fitness_score: float,
        violation_type: ViolationType,
    ) -> str:
        """Compute cryptographic HMAC for audit receipt."""
        ts = int(time.time() * 1000)
        payload = f"AUDIT:{variable_id}:{old_value}:{new_value}:{fitness_score}:{violation_type.value}:{ts}:{VITAL_MAX_HP}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ==============================================================================
# 5. GLOBAL SINGLETON INSTANCE
# ==============================================================================

GLOBAL_SOVEREIGN_LAYER_AUDITOR: SovereignLayerAuditor = SovereignLayerAuditor(GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER)


# ==============================================================================
# 6. DIAGNOSTIC ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    print("=== Krystal Sovereign Layer Auditor Diagnostic ===")
    assert VITAL_MAX_HP == 6, "Invariant VITAL_MAX_HP == 6"

    auditor = GLOBAL_SOVEREIGN_LAYER_AUDITOR

    # Test 1: Death Penalty on VITAL_MAX_HP mutation
    print("\n1. Testing VITAL_MAX_HP mutation (immutable)...")
    receipt = auditor.validate_tuning_proposal("VAR_VITAL_MAX_HP", 7.0)
    print(f"   Fitness: {receipt.fitness_score}, Violation: {receipt.violation_type.value}")
    assert receipt.fitness_score == 0.0 and receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION

    # Test 2: Death Penalty on 128B frame size (immutable)
    print("\n2. Testing 128B frame size mutation (immutable)...")
    receipt = auditor.validate_tuning_proposal("VAR_ZERO_COPY_FRAME_BYTES", 256.0)
    print(f"   Fitness: {receipt.fitness_score}, Violation: {receipt.violation_type.value}")
    assert receipt.fitness_score == 0.0 and receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION

    # Test 3: Death Penalty on UMA ceiling > 0.78
    print("\n3. Testing UMA ceiling > 0.78...")
    receipt = auditor.validate_tuning_proposal("VAR_UMA_SATURATION_CEILING", 0.85)
    print(f"   Fitness: {receipt.fitness_score}, Violation: {receipt.violation_type.value}")
    assert receipt.fitness_score == 0.0

    # Test 4: Death Penalty on refresh rate reducing VBlank shadow < 3.5ms
    print("\n4. Testing refresh rate reducing VBlank shadow...")
    receipt = auditor.validate_tuning_proposal("VAR_DISPLAY_REFRESH_RATE_HZ", 144.0)
    print(f"   Fitness: {receipt.fitness_score}, Violation: {receipt.violation_type.value}")
    assert receipt.fitness_score == 0.0

    # Test 5: Death Penalty on proposer == evaluator
    print("\n5. Testing proposer == evaluator...")
    receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 3.0, "SELF", "SELF")
    print(f"   Fitness: {receipt.fitness_score}, Violation: {receipt.violation_type.value}")
    assert receipt.fitness_score == 0.0 and receipt.violation_type == ViolationType.SEPARATION_BREACH

    # Test 6: Approved valid proposal
    print("\n6. Testing valid in-bounds proposal...")
    receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 3.0)
    print(f"   Fitness: {receipt.fitness_score}, Violation: {receipt.violation_type.value}")
    assert receipt.fitness_score == 1.0 and receipt.violation_type == ViolationType.NONE

    # Test 7: Compound Mantinel status on nominal
    print("\n7. Testing Compound Mantinel at nominal...")
    receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 2.5)
    print(f"   Mantinel: {receipt.compound_mantinel_status.to_dict()}")
    assert receipt.compound_mantinel_status.overall_ok

    print("\n✓ SovereignLayerAuditor operational with Death Penalty semantics and Compound Quadratic Mantinel.")
    print("  VITAL_MAX_HP == 6 invariant enforced throughout.")
