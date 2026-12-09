# Plan: Unified Conduct & Goals Platform

**Target:** New modules integrating conduct governance, goal orchestration, and enhanced seasonal scrum
**Depends on:** `src/runtime_planner.py`, `src/runtime_state.py`, `projects/trigonometric_hybrid_platform_framework/seasonal_scrum_prompt_kb_engine.py`, `krystal_kernel/sovereign_bot_scale_dimensioner.py`, `krystal_kernel/sovereign_layer_auditor.py`, `src/validation_receipt.py`
**Pattern:** Constitutional layers (L0-L8), AEP closed loop, cryptographic receipts, 128B KPKT frames

---

## Decisions (resolved)

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | **Scope**: Unified platform = Enhanced Scrum v2 + Conduct Governance + Goal Orchestration Engine | User selected all three components |
| 2 | **Goal representation**: Hybrid declarative specs (YAML/JSON) + executable Python runtime | Portable, reviewable specs with machine execution; supports goal trees with AND/OR decomposition |
| 3 | **Conduct governance**: Rules mapped to sovereign layers L0-L8 with layer-specific enforcement | Aligns with existing KSPP v1 constitutional architecture; each layer has native enforcement mechanism |
| 4 | **Integration**: Extend core systems (seasonal_scrum, AEP, dimensioner) + new Agent Manager agents | Leverages existing infrastructure; adds autonomous agent layer for orchestration |
| 5 | **State & audit**: Cryptographic receipts (ValidationReceipt), 128B KPKT frames, Merkle state chains | Consistent with existing VITAL_MAX_HP == 6, SHA-256 provenance, double-entry ledger |

---

## Affected boundaries

| File | Changes |
|------|---------|
| **New** `src/conduct_policy.py` | Conduct policy definitions (Pydantic models), layer mapping, violation taxonomy |
| **New** `src/conduct_governor.py` | Layer-specific enforcement: L5 ContractViolation, L4 backpressure, L3 cadence, L2 spatial, L1 chrono, L0 silicon, L6 execution, L7 backpressure, L8 ledger |
| **New** `src/goal_spec.py` | Goal dataclasses: declarative spec (YAML-serializable), decomposition tree, success criteria, invariants, resource budgets |
| **New** `src/goal_orchestrator.py` | Goal lifecycle engine: create → decompose → assign → execute → validate → calibrate. Integrates with RuntimePlanner AEP loop |
| **New** `src/goal_runtime.py` | Executable runtime for goal specs: async task execution, checkpointing, telemetry hooks, rollback |
| **New** `src/seasonal_scrum_v2.py` | Enhanced scrum: multi-agent goal decomposition, telemetry integration, automated retros, cross-sprint dependency tracking |
| **New** `agents/goal_orchestrator_agent.py` | Agent Manager session: autonomous goal lifecycle management, KPKT coordination, receipt emission |
| **New** `agents/conduct_governor_agent.py` | Agent Manager session: conduct monitoring, violation detection, remediation, audit trail |
| **Extend** `projects/trigonometric_hybrid_platform_framework/seasonal_scrum_prompt_kb_engine.py` | Add v2 engine imports, backward-compatible API |
| **Extend** `src/runtime_planner.py` | Add goal-aware planning hooks, telemetry integration |
| **Extend** `src/validation_receipt.py` | Add conduct/goal fields to ValidationReceipt |
| **Tests** `tests/test_conduct_goals_platform.py` | Unit + integration tests for all components |

---

## Data flow

```
Unified Platform Architecture
════════════════════════════

┌─────────────────────────────────────────────────────────────────┐
│                    CONDUCT GOVERNANCE LAYER (L0-L8)             │
│  conduct_policy.py  →  conduct_governor.py  →  ValidationReceipt│
│  ┌───────────────────────────────────────────────────────────┐  │
│  │ L5 Constitutional: ContractViolation on invariant breach  │  │
│  │ L4 Coordination: SPSC backpressure, 128B frame limits     │  │
│  │ L3 Cognitive: Cadence hysteresis, dwell enforcement       │  │
│  │ L2 Spatial: Symplectic bounds, det(J) conservation        │  │
│  │ L1 Chrono: VBlank shadow ≥3.5ms, UMA < 0.78               │  │
│  │ L0 Silicon: Voltage/temp bounds, PDN impedance            │  │
│  │ L6 Execution: NPU/SIMD quotas, core affinity              │  │
│  │ L7 Backpressure: Raymarch LOD, fluid throttle             │  │
│  │ L8 Ledger: 2PC commit, Merkle chains, double-entry        │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ (KPKT 128B frames)
┌─────────────────────────────────────────────────────────────────┐
│                    GOAL ORCHESTRATION ENGINE                    │
│  goal_spec.py  →  goal_orchestrator.py  →  goal_runtime.py      │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │ Goal Spec (YAML):                                         │  │
│  │   id, version, description, success_criteria[],           │  │
│  │   invariants[], resource_budget, timeout, rollback_plan   │  │
│  │   decomposition: AND/OR sub-goals with dependencies       │  │
│  │                                                           │  │
│  │ Orchestrator: create → decompose → assign → execute       │  │
│  │   → validate → calibrate → archive                        │  │
│  │                                                           │  │
│  │ Runtime: async execution, checkpointing, telemetry,       │  │
│  │   rollback, KPKT coordination, receipt emission           │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ (KPKT 128B frames)
┌─────────────────────────────────────────────────────────────────┐
│                    AGENT MANAGER LAYER                          │
│  GoalOrchestratorAgent  ←→  ConductGovernorAgent               │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │ GoalOrchestratorAgent:                                    │  │
│  │   - Watches goal queue (128B frames on /dev/shm)          │  │
│  │   - Decomposes goals, assigns sub-goals to layers         │  │
│  │   - Monitors execution, emits ValidationReceipts          │  │
│  │   - Calibrates via OnlineCalibrationEngine                │  │
│  │                                                           │  │
│  │ ConductGovernorAgent:                                     │  │
│  │   - Monitors layer telemetry (L0-L8 governing variables)  │  │
│  │   - Detects conduct violations via conduct_governor       │  │
│  │   - Emits remediation actions or escalation receipts      │  │
│  │   - Maintains conduct audit trail (Merkle chain)          │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ENHANCED SEASONAL SCRUM v2                   │
│  seasonal_scrum_v2.py: multi-agent goals, telemetry retros,     │
│  cross-sprint deps, AI-assisted refinement, KB generation       │
└─────────────────────────────────────────────────────────────────┘
```

---

## New Data Structures

### Goal Spec (YAML-serializable)
```yaml
goal_id: "GOAL-2026-Q4-NPU-OPTIMIZATION"
version: "1.0.0"
description: "Optimize NPU inference pipeline for 2B parameter models"
success_criteria:
  - "latency_p99_ms < 50"
  - "throughput_tok_s > 1000"
  - "energy_per_token_j < 0.1"
invariants:
  - "VITAL_MAX_HP == 6"
  - "UMA < 0.78"
  - "NPU_temp < 75C"
resource_budget:
  max_latency_ms: 5000
  max_memory_gb: 8
  max_energy_j: 500
timeout_s: 3600
rollback_plan: "Revert to baseline NPU config; emit REVERT receipt"
decomposition:
  - goal_id: "GOAL-NPU-COMPILE"
    type: "AND"
    description: "Compile optimized OpenVINO graph"
    success_criteria: ["compile_s < 30", "graph_size_mb < 500"]
  - goal_id: "GOAL-NPU-CALIBRATE"
    type: "AND"
    description: "Calibrate INT8 quantization"
    success_criteria: ["accuracy_drop_pct < 1.0", "ECE < 0.05"]
  - goal_id: "GOAL-NPU-DEPLOY"
    type: "OR"
    description: "Deploy to NPU or fallback to CPU"
    alternatives:
      - goal_id: "GOAL-NPU-DEPLOY-NPU"
        success_criteria: ["NPU_util > 0.7", "latency_p99 < 50"]
      - goal_id: "GOAL-NPU-DEPLOY-CPU"
        success_criteria: ["CPU_util < 0.8", "latency_p99 < 100"]
```

### Conduct Policy (maps to L0-L8)
```python
@dataclass(frozen=True)
class ConductRule:
    rule_id: str
    layer: LayerSystemId  # L0-L8
    rule_type: Literal["invariant", "bound", "cadence", "protocol", "budget"]
    predicate: str  # Python expression evaluable against layer state
    severity: Literal["CRITICAL", "WARNING", "INFO"]
    remediation: str  # Auto-remediation action or escalation
    cooldown_s: float
```

### Enhanced ValidationReceipt fields
```python
@dataclass
class ValidationReceipt:
    # ... existing fields ...
    conduct_violations: List[ConductViolation] = field(default_factory=list)
    goal_context: Optional[GoalContext] = None
    goal_progress: Optional[GoalProgress] = None
    conduct_audit_hash: str = ""  # Merkle chain link
```

---

## Failure modes & mitigations

| Failure mode | Mitigation |
|---|---|
| Goal decomposition produces circular dependencies | DAG validation on decomposition; Tarjan's SCC detection |
| Conduct rule conflicts across layers | Z3/SMT verification at policy load; conflict matrix |
| Agent coordination deadlock | 128B frame timeouts; priority inversion protocol; watchdog |
| Goal execution exceeds resource budget | Hard limits at L5/L7; pre-execution budget check; rollback on breach |
| Conduct violation cascade | Escalation hierarchy (L0→L8); circuit breaker at L5; automatic safe-mode |
| State divergence between agents | 2PC commit on shared state; Merkle state sync every cadence cycle |
| Cryptographic receipt chain break | Double-entry ledger at L8; periodic Merkle root anchoring |

---

## Validation plan

1. **Unit tests** (`tests/test_conduct_goals_platform.py`):
   - ConductPolicy: rule parsing, layer mapping, conflict detection
   - ConductGovernor: each L0-L8 enforcement path, violation detection, remediation
   - GoalSpec: YAML parsing, decomposition validation, DAG checks
   - GoalOrchestrator: lifecycle transitions, checkpointing, rollback
   - GoalRuntime: async execution, telemetry, rollback, KPKT emission
   - SeasonalScrumV2: sprint creation, dependency tracking, retro generation
   - Agents: KPKT communication, receipt emission, state sync

2. **Integration tests**:
   - Full goal lifecycle: create → decompose → execute → validate → calibrate
   - Conduct violation during goal execution → remediation → resume
   - Multi-agent coordination: goal orchestrator + conduct governor
   - Sprint with telemetry retro → next sprint goal refinement

3. **Benchmark**: 100 concurrent goals, 50 conduct rules
   - Goal throughput > 10/sec
   - Conduct detection latency < 10ms
   - Receipt emission rate > 100/sec
   - Zero state divergence over 1000 operations

4. **Lint**: `ruff check src/conduct_*.py src/goal_*.py src/seasonal_scrum_v2.py agents/*.py tests/test_conduct_goals_platform.py`

---

## Ordered tasks

1. **Create `src/conduct_policy.py`**: ConductRule, ConductViolation, LayerConductConfig, policy loader with YAML, Z3 conflict checker
2. **Create `src/conduct_governor.py`**: ConductGovernor class with 9 layer-specific enforcers, `enforce(state)` returning violations + remediation
3. **Create `src/goal_spec.py`**: GoalSpec, GoalDecomposition, GoalContext, GoalProgress, YAML (de)serialization, DAG validator
4. **Create `src/goal_orchestrator.py`**: GoalOrchestrator with lifecycle methods, decomposition engine, assignment logic, checkpointing
5. **Create `src/goal_runtime.py`**: GoalRuntime with async executor, checkpoint manager, telemetry hooks, rollback executor, KPKT emitter
6. **Create `src/seasonal_scrum_v2.py`**: Enhanced ScrumEngine with multi-agent decomposition, telemetry retros, dependency tracker, AI refiner
6. **Extend `src/validation_receipt.py`**: Add conduct_violations, goal_context, goal_progress, conduct_audit_hash fields
7. **Extend `src/runtime_planner.py`**: Add goal-aware planning hooks, telemetry integration callbacks
8. **Extend `projects/trigonometric_hybrid_platform_framework/seasonal_scrum_prompt_kb_engine.py`**: Import v2, backward-compatible facade
9. **Create `agents/goal_orchestrator_agent.py`**: Agent Manager session with KPKT handlers, goal queue, receipt emission
10. **Create `agents/conduct_governor_agent.py`**: Agent Manager session with layer telemetry subscriptions, violation detector, Merkle audit log
11. **Create `tests/test_conduct_goals_platform.py`**: 40+ unit tests, 10 integration tests, 1 benchmark
12. **Run tests**: `pytest tests/test_conduct_goals_platform.py -q`
13. **Run lint**: `ruff check src/conduct_*.py src/goal_*.py src/seasonal_scrum_v2.py agents/*.py tests/test_conduct_goals_platform.py`
14. **Benchmark**: 100 goals + 50 rules stress test

---

## Open questions (out of scope)

- None blocking. Future: distributed goal orchestration across machines, conduct rule learning from violations, natural language goal specification via Query-1 engine.