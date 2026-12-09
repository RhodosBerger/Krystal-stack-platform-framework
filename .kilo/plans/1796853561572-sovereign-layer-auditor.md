# Plan: SovereignLayerAuditor — Extend PhysicsAuditor Pattern to Krystal Sovereign Layers

**Target:** New module `krystal_kernel/sovereign_layer_auditor.py`  
**Depends on:** `krystal_kernel/sovereign_bot_scale_dimensioner.py` (GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER)  
**Pattern:** `advanced_cnc_copilot/backend/cms/services/physics_auditor.py` (PhysicsAuditor, Death Penalty, Quadratic Mantinel)

---

## Decisions (resolved)

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | **Audit target**: Variable tuning proposals (`tune_variable()` calls) | Directly extends dimensioner's built-in validation with Death Penalty semantics and compound invariant checking |
| 2 | **Operations validated**: All `tune_variable()` proposals across 28 governing variables, 9 layers (L0-L8), 4 scale domains | Comprehensive coverage of sovereign bot dimensioning |
| 3 | **Death Penalty (fitness=0)**: Constitutional immutable violation OR cross-layer coupling breach OR bounds exceedance | Mirrors PhysicsAuditor's "any hard limit breach = immediate disqualification" |
| 4 | **Compound Quadratic Mantinel**: Symplectic det(J)≈1.0 ∧ VBlank shadow ≥3.5ms ∧ UMA<0.78 ∧ Tj<95°C ∧ PL1≤35W | All must hold simultaneously; any single violation = Death Penalty |
| 5 | **Output**: New `SovereignLayerAuditor` class + `SovereignAuditReceipt` dataclass | Separation of concerns (auditor ≠ dimensioner); follows proposer≠evaluator principle |
| 6 | **Reasoning traces**: Slovak language (like PhysicsAuditor) + English technical summary | Consistency with existing audit pattern; bilingual for operators |
| 7 | **Integration**: Auditor wraps `GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER`; does not mutate it | Pure validation layer; dimensioner remains authoritative for state |

---

## Affected boundaries

- **New file**: `krystal_kernel/sovereign_layer_auditor.py`
- **Imports from**: `krystal_kernel.sovereign_bot_scale_dimensioner` (dimensioner, enums, receipts, variables)
- **Imports from**: `krystal_kernel.constants` (VITAL_MAX_HP, ContractViolation)
- **No changes to**: `sovereign_bot_scale_dimensioner.py` (dimensioner stays pure)
- **Test file**: `tests/test_sovereign_layer_auditor.py` (new)

---

## Data flow

```
Proposal (variable_id, new_value, proposer_role, evaluator_role)
         │
         ▼
SovereignLayerAuditor.validate_tuning_proposal()
         │
         ├─► Check proposer ≠ evaluator (separation of concerns)
         ├─► Check constitutional immutability (is_constitutional_immutable=True)
         ├─► Check bounds [min_value, max_value]
         ├─► Check cross-layer constraints (dimensioner._check_cross_layer_constraints)
         ├─► Check Compound Quadratic Mantinel (all 5 invariants)
         │
         ▼
SovereignAuditReceipt {
    variable_id, old_value, requested_value,
    fitness_score (0.0 or 1.0),
    reasoning_trace_sk, reasoning_trace_en,
    violation_type (NONE | IMMUTABLE_VIOLATION | CROSS_LAYER_BREACH | BOUNDS_EXCEEDANCE | MANTINEL_VIOLATION | SEPARATION_BREACH),
    compound_mantinel_status {det_j_ok, shadow_ok, uma_ok, thermal_ok, power_ok},
    audit_hmac,
    vital_max_hp: 6
}
```

---

## Failure modes & mitigations

| Failure mode | Mitigation |
|---|---|
| Auditor mutates dimensioner state | Auditor is read-only; only dimensioner.tune_variable() mutates |
| Proposer = evaluator bypasses separation | Explicit check in auditor; Death Penalty if equal |
| Compound Mantinel not checked on dependent vars | Auditor evaluates full invariant set on every proposal, not just target variable |
| Reasoning trace missing or incomplete | Mandatory fields in SovereignAuditReceipt; Slovak + English required |
| HMAC receipt not cryptographically bound | audit_hmac = SHA256(variable_id:old:new:fitness:vital_max_hp:timestamp) |

---

## Validation plan

1. **Unit tests** (`tests/test_sovereign_layer_auditor.py`):
   - Death Penalty on VITAL_MAX_HP mutation attempt
   - Death Penalty on 128B frame size mutation (immutable)
   - Death Penalty on UMA ceiling > 0.78 (bounds + cross-layer)
   - Death Penalty on refresh rate causing VBlank shadow < 3.5ms (cross-layer)
   - Death Penalty on power budget > 35W (cross-layer thermal)
   - Death Penalty on proposer = evaluator (separation breach)
   - Approve (fitness=1.0) on valid in-bounds, non-immutable, cross-layer-safe proposal
   - Compound Mantinel all-green on nominal operating point
   - Audit receipt HMAC verifies

2. **Integration test**: Auditor + dimensioner round-trip (audit → if fitness=1.0, dimensioner commits)

3. **Lint**: `ruff check krystal_kernel/sovereign_layer_auditor.py tests/test_sovereign_layer_auditor.py`

---

## Ordered tasks

1. Create `krystal_kernel/sovereign_layer_auditor.py` with:
   - `ViolationType` enum (NONE, IMMUTABLE_VIOLATION, CROSS_LAYER_BREACH, BOUNDS_EXCEEDANCE, MANTINEL_VIOLATION, SEPARATION_BREACH)
   - `CompoundMantinelStatus` dataclass (5 boolean flags + overall_ok)
   - `SovereignAuditReceipt` dataclass (extends VariableTuningReceipt fields + fitness, reasoning traces, violation_type, mantinel_status, audit_hmac)
   - `SovereignLayerAuditor` class:
     - `__init__(dimensioner: SovereignBotScaleDimensioner)`
     - `validate_tuning_proposal(variable_id, new_value, proposer_role, evaluator_role) -> SovereignAuditReceipt`
     - Private helpers: `_check_separation`, `_check_immutability`, `_check_bounds`, `_check_cross_layer`, `_check_compound_mantinel`, `_build_reasoning_trace`
     - `_compute_audit_hmac` (SHA256 over receipt fields)
   - Global instance: `GLOBAL_SOVEREIGN_LAYER_AUDITOR = SovereignLayerAuditor(GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER)`

2. Create `tests/test_sovereign_layer_auditor.py` with test cases above

3. Run tests: `pytest tests/test_sovereign_layer_auditor.py -q`

4. Run lint: `ruff check krystal_kernel/sovereign_layer_auditor.py tests/test_sovereign_layer_auditor.py`

---

## Open questions (out of scope)

- None blocking. Future: extend auditor to validate `solve_optimal_operating_point()` workloads and cross-layer state transitions.