"""
tests/test_sovereign_layer_auditor.py

Unit tests for SovereignLayerAuditor — Death Penalty validation
of sovereign layer variable tuning proposals.
"""

from __future__ import annotations

import pytest

from krystal_kernel.sovereign_layer_auditor import (
    SovereignLayerAuditor,
    ViolationType,
    GLOBAL_SOVEREIGN_LAYER_AUDITOR,
)
from krystal_kernel.sovereign_bot_scale_dimensioner import (
    SovereignBotScaleDimensioner,
)


class TestSovereignLayerAuditor:
    """Test suite for SovereignLayerAuditor Death Penalty validation."""

    @pytest.fixture
    def auditor(self) -> SovereignLayerAuditor:
        return GLOBAL_SOVEREIGN_LAYER_AUDITOR

    @pytest.fixture
    def dimensioner(self) -> SovereignBotScaleDimensioner:
        return SovereignBotScaleDimensioner()

    # -------------------------------------------------------------------------
    # Death Penalty: Constitutional Immutable Violations
    # -------------------------------------------------------------------------

    def test_death_penalty_vital_max_hp_mutation(self, auditor: SovereignLayerAuditor) -> None:
        """Attempt to mutate VITAL_MAX_HP (immutable) → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_VITAL_MAX_HP", 7.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION
        assert "IMMUTABLE" in receipt.reasoning_trace_en or "nemenná" in receipt.reasoning_trace_sk

    def test_death_penalty_128b_frame_size_mutation(self, auditor: SovereignLayerAuditor) -> None:
        """Attempt to mutate 128B frame size (immutable) → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_ZERO_COPY_FRAME_BYTES", 256.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION

    def test_death_penalty_hmac_envelope_bytes_mutation(self, auditor: SovereignLayerAuditor) -> None:
        """Attempt to mutate HMAC 96B envelope (immutable) → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_HMAC_ENVELOPE_BYTES", 128.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION

    def test_death_penalty_hex_sector_count_mutation(self, auditor: SovereignLayerAuditor) -> None:
        """Attempt to mutate hex sector count (immutable) → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_HEX_SECTOR_COUNT", 8.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION

    def test_death_penalty_hermite_smoothstep_mutation(self, auditor: SovereignLayerAuditor) -> None:
        """Attempt to mutate Hermite C1 smoothstep order (immutable) → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_HERMITE_SMOOTHSTEP_C1", 2.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION

    def test_death_penalty_simd_width_mutation(self, auditor: SovereignLayerAuditor) -> None:
        """Attempt to mutate SIMD vector width (immutable) → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_SIMD_VECTOR_WIDTH_BITS", 512.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION

    def test_death_penalty_hash_chain_depth_mutation(self, auditor: SovereignLayerAuditor) -> None:
        """Attempt to mutate immutable hash chain depth (immutable) → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_IMMUTABLE_HASH_CHAIN_DEPTH", 512.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION

    def test_death_penalty_separation_of_concerns_mutation(self, auditor: SovereignLayerAuditor) -> None:
        """Attempt to mutate separation of concerns flag (immutable) → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_SEPARATION_OF_CONCERNS_ENFORCED", 0.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION

    def test_death_penalty_delta_s_on_breach_mutation(self, auditor: SovereignLayerAuditor) -> None:
        """Attempt to mutate Delta S on breach flag (immutable) → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_DELTA_S_ON_BREACH", 1.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.IMMUTABLE_VIOLATION

    # -------------------------------------------------------------------------
    # Death Penalty: Bounds Exceedance
    # -------------------------------------------------------------------------

    def test_death_penalty_uma_ceiling_exceeds_078(self, auditor: SovereignLayerAuditor) -> None:
        """UMA saturation ceiling > 0.78 → Death Penalty (bounds + cross-layer)."""
        receipt = auditor.validate_tuning_proposal("VAR_UMA_SATURATION_CEILING", 0.85)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type in (ViolationType.BOUNDS_EXCEEDANCE, ViolationType.CROSS_LAYER_BREACH, ViolationType.MANTINEL_VIOLATION)

    def test_death_penalty_max_voltage_overshoot_exceeds_015v(self, auditor: SovereignLayerAuditor) -> None:
        """Max voltage overshoot > 0.15V → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_MAX_VOLTAGE_OVERSHOOT_V", 0.20)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type in (ViolationType.BOUNDS_EXCEEDANCE, ViolationType.CROSS_LAYER_BREACH)

    def test_death_penalty_pl1_power_budget_exceeds_35w(self, auditor: SovereignLayerAuditor) -> None:
        """PL1 power budget > 35W → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_PL1_POWER_BUDGET_W", 40.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type in (ViolationType.BOUNDS_EXCEEDANCE, ViolationType.CROSS_LAYER_BREACH, ViolationType.MANTINEL_VIOLATION)

    def test_death_penalty_thermal_tj_exceeds_100c(self, auditor: SovereignLayerAuditor) -> None:
        """Thermal Tj max > 100°C → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_THERMAL_TJ_MAX_C", 110.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type in (ViolationType.BOUNDS_EXCEEDANCE, ViolationType.CROSS_LAYER_BREACH)

    def test_death_penalty_vblank_shadow_below_3_5ms(self, auditor: SovereignLayerAuditor) -> None:
        """VBlank shadow budget < 3.5ms → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_VBLANK_SHADOW_BUDGET_MS", 2.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type in (ViolationType.BOUNDS_EXCEEDANCE, ViolationType.CROSS_LAYER_BREACH, ViolationType.MANTINEL_VIOLATION)

    # -------------------------------------------------------------------------
    # Death Penalty: Cross-Layer Coupling Breach
    # -------------------------------------------------------------------------

    def test_death_penalty_refresh_rate_reduces_shadow(self, auditor: SovereignLayerAuditor) -> None:
        """Refresh rate increase reducing VBlank shadow < 3.5ms → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_DISPLAY_REFRESH_RATE_HZ", 144.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type in (ViolationType.CROSS_LAYER_BREACH, ViolationType.MANTINEL_VIOLATION)

    def test_death_penalty_power_budget_thermal_coupling(self, auditor: SovereignLayerAuditor) -> None:
        """Power budget increase violating thermal envelope → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_PL1_POWER_BUDGET_W", 32.0)
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type in (ViolationType.CROSS_LAYER_BREACH, ViolationType.MANTINEL_VIOLATION)

    # -------------------------------------------------------------------------
    # Death Penalty: Separation of Concerns Breach
    # -------------------------------------------------------------------------

    def test_death_penalty_proposer_equals_evaluator(self, auditor: SovereignLayerAuditor) -> None:
        """Proposer == Evaluator → Death Penalty (separation breach)."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 3.0, "SELF", "SELF")
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.SEPARATION_BREACH
        assert "Separation" in receipt.reasoning_trace_en or "separácie" in receipt.reasoning_trace_sk

    def test_death_penalty_proposer_equals_evaluator_different_roles(self, auditor: SovereignLayerAuditor) -> None:
        """Same role name for proposer and evaluator → Death Penalty."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 3.0, "OPERATOR", "OPERATOR")
        assert receipt.fitness_score == 0.0
        assert receipt.violation_type == ViolationType.SEPARATION_BREACH

    # -------------------------------------------------------------------------
    # Compound Quadratic Mantinel: All 5 Invariants
    # -------------------------------------------------------------------------

    def test_mantinel_nominal_all_green(self, auditor: SovereignLayerAuditor) -> None:
        """Nominal operating point → all 5 mantinel invariants green."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 2.5)
        assert receipt.fitness_score == 1.0
        status = receipt.compound_mantinel_status
        assert status.det_j_ok
        assert status.shadow_ok
        assert status.uma_ok
        assert status.thermal_ok
        assert status.power_ok
        assert status.overall_ok

    def test_mantinel_det_j_conservation(self, auditor: SovereignLayerAuditor) -> None:
        """Symplectic det(J) conservation check."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 2.5)
        assert receipt.compound_mantinel_status.det_j_ok

    def test_mantinel_vblank_shadow_floor(self, auditor: SovereignLayerAuditor) -> None:
        """VBlank shadow >= 3.5ms check."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 2.5)
        assert receipt.compound_mantinel_status.shadow_ok

    def test_mantinel_uma_ceiling(self, auditor: SovereignLayerAuditor) -> None:
        """UMA saturation < 0.78 check."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 2.5)
        assert receipt.compound_mantinel_status.uma_ok

    def test_mantinel_thermal_envelope(self, auditor: SovereignLayerAuditor) -> None:
        """Thermal Tj < 95°C check."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 2.5)
        assert receipt.compound_mantinel_status.thermal_ok

    def test_mantinel_power_budget(self, auditor: SovereignLayerAuditor) -> None:
        """Power PL1 <= 35W check."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 2.5)
        assert receipt.compound_mantinel_status.power_ok

    # -------------------------------------------------------------------------
    # Approved Valid Proposals
    # -------------------------------------------------------------------------

    def test_approve_valid_in_bounds_proposal(self, auditor: SovereignLayerAuditor) -> None:
        """Valid in-bounds, non-immutable, cross-layer-safe proposal → fitness=1.0."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 3.0)
        assert receipt.fitness_score == 1.0
        assert receipt.violation_type == ViolationType.NONE
        assert receipt.success is True
        assert receipt.committed_value == 3.0

    def test_approve_pdn_impedance_change(self, auditor: SovereignLayerAuditor) -> None:
        """Valid PDN impedance change → approved."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_IMPEDANCE_Z0", 60.0)
        assert receipt.fitness_score == 1.0
        assert receipt.violation_type == ViolationType.NONE

    def test_approve_vdd_nominal_change(self, auditor: SovereignLayerAuditor) -> None:
        """Valid Vdd nominal change → approved."""
        receipt = auditor.validate_tuning_proposal("VAR_VDD_NOMINAL_VOLTS", 0.90)
        assert receipt.fitness_score == 1.0
        assert receipt.violation_type == ViolationType.NONE

    def test_approve_channel_ring_capacity_change(self, auditor: SovereignLayerAuditor) -> None:
        """Valid channel ring capacity change → approved."""
        receipt = auditor.validate_tuning_proposal("VAR_CHANNEL_RING_CAPACITY", 128.0)
        assert receipt.fitness_score == 1.0
        assert receipt.violation_type == ViolationType.NONE

    # -------------------------------------------------------------------------
    # Audit Receipt Structure & HMAC
    # -------------------------------------------------------------------------

    def test_receipt_contains_all_required_fields(self, auditor: SovereignLayerAuditor) -> None:
        """SovereignAuditReceipt contains all required fields."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 3.0)
        d = receipt.to_dict()
        required = [
            "variable_id", "old_value", "requested_value", "committed_value",
            "success", "mutation_delta_bytes", "reason", "receipt_hash",
            "vital_max_hp", "fitness_score", "reasoning_trace_sk",
            "reasoning_trace_en", "violation_type", "compound_mantinel_status",
            "audit_hmac"
        ]
        for field in required:
            assert field in d, f"Missing field: {field}"

    def test_receipt_vital_max_hp_is_6(self, auditor: SovereignLayerAuditor) -> None:
        """Audit receipt carries VITAL_MAX_HP == 6."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 3.0)
        assert receipt.vital_max_hp == 6

    def test_receipt_hmac_is_sha256(self, auditor: SovereignLayerAuditor) -> None:
        """Audit HMAC is 64-char SHA256 hex digest."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 3.0)
        assert len(receipt.audit_hmac) == 64
        assert all(c in "0123456789abcdef" for c in receipt.audit_hmac)

    def test_receipt_bilingual_reasoning_traces(self, auditor: SovereignLayerAuditor) -> None:
        """Reasoning traces present in both Slovak and English."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 3.0)
        assert receipt.reasoning_trace_sk
        assert receipt.reasoning_trace_en
        assert len(receipt.reasoning_trace_sk) > 0
        assert len(receipt.reasoning_trace_en) > 0

    def test_compound_mantinel_status_serialization(self, auditor: SovereignLayerAuditor) -> None:
        """CompoundMantinelStatus serializes correctly."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 2.5)
        status_dict = receipt.compound_mantinel_status.to_dict()
        assert "det_j_ok" in status_dict
        assert "shadow_ok" in status_dict
        assert "uma_ok" in status_dict
        assert "thermal_ok" in status_dict
        assert "power_ok" in status_dict
        assert "overall_ok" in status_dict
        assert status_dict["vital_max_hp"] == 6

    # -------------------------------------------------------------------------
    # Auditor-Dimensioner Integration
    # -------------------------------------------------------------------------

    def test_auditor_does_not_mutate_dimensioner(self, auditor: SovereignLayerAuditor, dimensioner: SovereignBotScaleDimensioner) -> None:
        """Auditor validation does not mutate dimensioner state."""
        var_id = "VAR_PDN_INDUCTANCE_NH"
        original = dimensioner.get_variable(var_id).current_value
        auditor.validate_tuning_proposal(var_id, 3.0)  # Valid proposal
        assert dimensioner.get_variable(var_id).current_value == original

    def test_auditor_then_dimensioner_roundtrip(self, auditor: SovereignLayerAuditor, dimensioner: SovereignBotScaleDimensioner) -> None:
        """Audit approve → dimensioner commit round-trip works."""
        var_id = "VAR_PDN_INDUCTANCE_NH"
        audit_receipt = auditor.validate_tuning_proposal(var_id, 3.0)
        assert audit_receipt.fitness_score == 1.0

        # Dimensioner commits the same change
        dim_receipt = dimensioner.tune_variable(var_id, 3.0)
        assert dim_receipt.success is True
        assert dim_receipt.committed_value == 3.0
        assert dimensioner.get_variable(var_id).current_value == 3.0

    def test_auditor_invalid_then_dimensioner_rejects(self, auditor: SovereignLayerAuditor, dimensioner: SovereignBotScaleDimensioner) -> None:
        """Audit Death Penalty → dimensioner also rejects (consistency)."""
        var_id = "VAR_VITAL_MAX_HP"
        audit_receipt = auditor.validate_tuning_proposal(var_id, 7.0)
        assert audit_receipt.fitness_score == 0.0

        dim_receipt = dimensioner.tune_variable(var_id, 7.0)
        assert dim_receipt.success is False
        assert dimensioner.get_variable(var_id).current_value == 6.0

    # -------------------------------------------------------------------------
    # Edge Cases
    # -------------------------------------------------------------------------

    def test_unknown_variable_raises_keyerror(self, auditor: SovereignLayerAuditor) -> None:
        """Unknown variable ID raises KeyError."""
        with pytest.raises(KeyError):
            auditor.validate_tuning_proposal("UNKNOWN_VARIABLE", 1.0)

    def test_mantinel_status_vital_max_hp(self, auditor: SovereignLayerAuditor) -> None:
        """CompoundMantinelStatus carries VITAL_MAX_HP == 6."""
        receipt = auditor.validate_tuning_proposal("VAR_PDN_INDUCTANCE_NH", 2.5)
        assert receipt.compound_mantinel_status.vital_max_hp == 6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
