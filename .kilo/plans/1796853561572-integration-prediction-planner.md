# Plan: Integration Prediction Planner — Extend Runtime AEP Loop for Module Integrations

**Target:** New module `src/integration_planner.py` + extensions to `src/runtime_planner.py`, `src/runtime_state.py`, `src/transition_predictor.py`  
**Depends on:** Existing AEP framework (`src/runtime_planner.py`, `src/runtime_state.py`, `src/transition_predictor.py`, `src/constraint_gate.py`, `src/calibration.py`)  
**Pattern:** 9-step closed loop (Observe → Normalize → Generate → Predict → Constrain → Select → Execute → Validate → Calibrate) applied to module integration candidates

---

## Decisions (resolved)

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | **Scope**: Extend RuntimePlanner to treat module integration as candidate actions | Reuses proven AEP infrastructure; adds integration-specific prediction without duplicating core loop |
| 2 | **State model**: Hybrid 6D core runtime vector + 4D integration context vector | Core [C, M, L, T, E, Q] stays for runtime; parallel [I, D, A, V] for integration planning; shared dual-head predictor |
| 3 | **Module discovery**: Static import graph + API surface analysis + runtime plugin registry | Static catalog at analysis time; live registry for loaded status; predictor uses both |
| 3 | **Candidate actions**: INTEGRATE_MODULE, UPGRADE_DEPENDENCY, EXPORT_ABI, REFACTOR_INTERFACE | Covers new module integration, dependency upgrades, ABI exports, interface refactors |
| 4 | **Outputs**: Integration transition receipts + Pareto utility ranking + topological roadmap + continuous calibration | Full closed loop with ValidationReceipt pattern; roadmap for human planners; online learning of transition model |

---

## Affected boundaries

| File | Changes |
|------|---------|
| `src/runtime_state.py` | Add `IntegrationContextVector` dataclass (4D: I, D, A, V); extend `RuntimeStateVector` with optional integration context |
| `src/candidate_generator.py` | Add `IntegrationCandidateGenerator` class; new `IntegrationCandidateAction` subtypes |
| `src/transition_predictor.py` | Extend `TransitionPredictor` with dual-head: 6D core + 4D integration context; new `IntegrationTransitionModel` |
| `src/constraint_gate.py` | Add `IntegrationConstraintGate`: API stability, breaking change risk, test coverage, version compatibility |
| `src/calibration.py` | Add `IntegrationCalibrationEngine`: learns integration transition parameters from receipts |
| `src/runtime_planner.py` | Extend `RuntimePlanner.step()` to accept integration workload; dual candidate pool (runtime + integration) |
| `src/validation_receipt.py` | Extend `ValidationReceipt` with integration-specific fields (module_id, integration_type, api_diff_hash) |
| **New** `src/integration_catalog.py` | Static import graph analyzer + API surface extractor + runtime plugin registry |
| **New** `src/integration_planner.py` | Main orchestrator: `IntegrationPlanner` class coordinating catalog, generator, predictor, gate, calibration |
| **New** `tests/test_integration_planner.py` | Unit tests for integration candidates, prediction accuracy, constraint gate, calibration |

---

## Data flow

```
IntegrationPlanner.predict_integration_roadmap(workload, horizon_steps)
         │
         ▼
1. OBSERVE: IntegrationCatalog.discover_modules() → ModuleCatalog (static + runtime)
         │
         ▼
2. NORMALIZE: Build 6D RuntimeStateVector + 4D IntegrationContextVector
         │
         ▼
3. GENERATE: IntegrationCandidateGenerator.propose() → List[IntegrationCandidateAction]
         │    Actions: INTEGRATE_MODULE(module_id, target_layer), UPGRADE_DEPENDENCY(dep, version),
         │             EXPORT_ABI(spec_path), REFACTOR_INTERFACE(module, new_signature)
         ▼
4. PREDICT: IntegrationTransitionModel.predict(state, action) → predicted_state (10D)
         │    Dual-head: core 6D (reuse M_S, M_A) + integration 4D (new M_I, M_A_int)
         ▼
5. CONSTRAIN: IntegrationConstraintGate.evaluate(predicted_state)
         │    Checks: API_stability ≥ 0.8, breaking_change_prob ≤ 0.1, test_coverage ≥ 0.7,
         │            version_drift ≤ 0.3, memory_slack ≥ 0.1, latency_slack ≥ 0.1
         ▼
6. SELECT: Pareto-rank legal candidates by utility:
         U = w1*API_stability - w2*breaking_change_risk - w3*effort - w4*runtime_impact
         │
         ▼
7. EXECUTE: Apply top candidate (simulated or real via plugin system)
         ▼
8. VALIDATE: Measure actual post-integration state → ValidationReceipt (with api_diff_hash)
         ▼
9. CALIBRATE: IntegrationCalibrationEngine.ingest_receipt() → updates M_I, M_A_int, b_int
         │
         ▼
Output: IntegrationRoadmap (topological order, effort estimates, risk scores, confidence intervals)
```

---

## New Data Structures

### IntegrationContextVector (4D)
```python
@dataclass
class IntegrationContextVector:
    i_integration_pressure: float  # [0,1] #pending integrations / max_parallel
    d_dependency_coupling: float   # [0,1] import graph density (fan-in/out avg)
    a_api_surface_area: float      # [0,1] #exported symbols / max_symbols
    v_version_drift: float         # [0,1] semver distance (major=1.0, minor=0.3, patch=0.05)
```

### IntegrationCandidateAction (subtypes)
```python
@dataclass
class IntegrateModuleAction(CandidateAction):
    action_id: str = "INTEGRATE_MODULE"
    module_id: str
    target_layer: LayerSystemId  # L0-L8 from sovereign_bot_scale_dimensioner
    api_contract_hash: str       # SHA256 of exported signatures

@dataclass
class UpgradeDependencyAction(CandidateAction):
    action_id: str = "UPGRADE_DEPENDENCY"
    dep_name: str
    current_version: str
    target_version: str
    semver_delta: Tuple[int, int, int]  # (major, minor, patch)

@dataclass
class ExportABIAction(CandidateAction):
    action_id: str = "EXPORT_ABI"
    spec_path: str
    target_languages: List[str]  # ["C", "Rust", "Python", "TypeScript"]

@dataclass
class RefactorInterfaceAction(CandidateAction):
    action_id: str = "REFACTOR_INTERFACE"
    module_id: str
    old_signature_hash: str
    new_signature_hash: str
    breaking: bool
```

### IntegrationRoadmap
```python
@dataclass
class IntegrationRoadmapStep:
    step: int
    action: IntegrationCandidateAction
    predicted_effort_days: float
    breaking_change_prob: float
    rollback_complexity: float
    confidence_interval: Tuple[float, float]  # 95% CI on effort
    depends_on: List[int]  # previous step indices

@dataclass
class IntegrationRoadmap:
    steps: List[IntegrationRoadmapStep]
    total_predicted_effort: float
    critical_path: List[int]
    monte_carlo_timeline_p50: float
    monte_carlo_timeline_p90: float
```

---

## Failure modes & mitigations

| Failure mode | Mitigation |
|---|---|
| Integration candidate prediction drifts | Continuous calibration engine updates `M_I`, `M_A_int` from receipts; EMA tracking |
| Constraint gate too permissive/strict | Hard thresholds configurable; confidence intervals on gate decisions |
| Static catalog stale | Incremental AST re-analysis on file change; runtime registry heartbeat |
| Roadmap topological sort cycles | Tarjan's SCC detection; break cycles by prioritizing lowest-coupling edges |
| Breaking change under-prediction | Conservative default: assume breaking if major version delta > 0 |

---

## Validation plan

1. **Unit tests** (`tests/test_integration_planner.py`):
   - IntegrationContextVector normalization & clamping
   - Candidate action serialization & action_vector generation
   - Dual-head predictor: core 6D accuracy unchanged, integration 4D MAE < 0.15
   - Constraint gate: correctly admits/rejects based on API stability, version drift
   - Calibration engine: EMA converges, gain positive after 5+ receipts
   - Roadmap: topological order respects depends_on, effort sums correct

2. **Integration tests**:
   - Mock catalog with 10 modules → generate candidates → predict → constrain → select → roadmap
   - Simulate integration execution → validate receipt → calibrate → verify MAE decreases

3. **Benchmark**: 1000 stochastic trials (like `predictive_transition_benchmark.py`) targeting:
   - Integration MAE < 0.15
   - Constraint violation rate == 0
   - Roadmap accuracy (predicted vs actual effort) > 80%

4. **Lint**: `ruff check src/integration_*.py tests/test_integration_planner.py`

---

## Ordered tasks

1. **Extend `src/runtime_state.py`**: Add `IntegrationContextVector`, `IntegrationState` (core + context), serialization
2. **Create `src/integration_catalog.py`**: 
   - `ModuleCatalogBuilder`: AST walker for Python/Rust imports, exports, type signatures
   - `RuntimePluginRegistry`: entry point scanner for live modules
   - `ModuleCatalog`: unified view with coupling scores, API surface metrics
3. **Create `src/integration_actions.py`**: `IntegrationCandidateAction` subtypes with `action_vector` property
4. **Extend `src/candidate_generator.py`**: `IntegrationCandidateGenerator` proposing actions from catalog
5. **Extend `src/transition_predictor.py`**: `IntegrationTransitionModel` dual-head (6D core + 4D integration)
6. **Create `src/integration_constraint_gate.py`**: `IntegrationConstraintGate` with API stability, version drift checks
7. **Extend `src/calibration.py`**: `IntegrationCalibrationEngine` for integration transition parameters
8. **Extend `src/validation_receipt.py`**: Add integration fields (`module_id`, `integration_type`, `api_diff_hash`)
9. **Extend `src/runtime_planner.py`**: `IntegrationPlanner` class coordinating all components; `step_integration()` method
10. **Create `src/integration_planner.py`**: Main `IntegrationPlanner.predict_integration_roadmap()` entry point
11. **Create `tests/test_integration_planner.py`**: 20+ unit tests + 1 benchmark test
12. **Run tests**: `pytest tests/test_integration_planner.py -q`
13. **Run lint**: `ruff check src/integration_*.py src/runtime_*.py tests/test_integration_planner.py`
14. **Benchmark**: 1000 trial stochastic validation (target MAE < 0.15, CVR == 0)

---

## Open questions (out of scope)

- None blocking. Future: multi-repo integration prediction, cross-language ABI compatibility forecasting, hardware-specific integration constraints (e.g., NPU memory layout).