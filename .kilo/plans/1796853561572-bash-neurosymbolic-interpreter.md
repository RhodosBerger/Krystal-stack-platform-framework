# Plan: Neurosymbolic Bash Interpreter & Strategy Mapping Pipeline

**Target:** New modules `src/bash_semantic_analyzer.py`, `src/bash_strategy_mapper.py`, `src/bash_pipeline_orchestrator.py`  
**Depends on:** `krystal_kernel/krystal_query1_neurosymbolic_engine.py`, `projects/last_tribe_vulkan_hybrid_showcase/terminal_script_llm_assistant.py`, `projects/last_tribe_vulkan_hybrid_showcase/skills_library.py`, `krystal_kernel/sovereign_bot_scale_dimensioner.py`, `krystal_kernel/sovereign_layer_auditor.py`  
**Pattern:** Two-phase static analysis → constrained execution sandbox with rollback

---

## Decisions (resolved)

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | **Scope**: Bash command semantic decomposition + strategy mapping | User selected: parse -> decompose -> tag -> strategy mapping |
| 2 | **Strategy taxonomy**: Krystal Stack L0-L8 layer mapping (from sovereign_bot_scale_dimensioner) | User selected: map bash ops to L0-L8 architectural layers with layer affinity |
| 3 | **Pipeline architecture**: Two-phase: static analysis → constrained execution sandbox | User selected: Phase 1 safe static analysis; Phase 2 sandboxed execution with rollback |
| 4 | **Output artifacts**: Structured JSONL receipts + Markdown docs + Executable skill templates | User selected: full documentation + skill templates for skills_library.py |
| 5 | **Integration points**: ConstraintGate (UMA<0.78, VITAL_MAX_HP=6), skills_library (SKILL_BASH_*), Query-1 fact engine (StoredFacts) | Full closed loop with existing Krystal Stack infrastructure |

---

## Affected boundaries

| File | Purpose |
|------|---------|
| **New** `src/bash_semantic_analyzer.py` | Bash AST parser + semantic primitive extractor (file ops, process control, pipes, redirections, network, packages) |
| **New** `src/bash_strategy_mapper.py` | Maps semantic primitives → L0-L8 layer affinity + strategy tier + constraint bounds + rollback plan |
| **New** `src/bash_pipeline_orchestrator.py` | Two-phase orchestrator: Phase 1 static analysis, Phase 2 constrained sandbox execution |
| **New** `src/bash_receipt_serializer.py` | JSONL receipts (semantic AST, strategy tags, risk score, rollback plan) + Markdown docs + skill templates |
| **Extend** `projects/last_tribe_vulkan_hybrid_showcase/skills_library.py` | Add `SKILL_BASH_*` templates generated from pipeline |
| **Extend** `krystal_kernel/krystal_query1_neurosymbolic_engine.py` | Add `OP_BASH_ANALYZE`, `OP_BASH_EXEC`, `OP_BASH_ROLLBACK` opcodes |
| **Tests** `tests/test_bash_neurosymbolic_pipeline.py` | Unit tests for analyzer, mapper, orchestrator, receipts |

---

## Data flow

```
Phase 1: Static Analysis (Delta S = 0, no mutation)
─────────────────────────────────────────────────
Bash Command / Script
         │
         ▼
bash_semantic_analyzer.parse(command: str) → BashAST
         │
         ▼
bash_semantic_analyzer.decompose(ast: BashAST) → List[SemanticPrimitive]
         │    SemanticPrimitive: {op_type, args, flags, position, raw_text}
         │    op_types: FILE_READ, FILE_WRITE, PROCESS_SPAWN, PIPE, REDIRECT, NETWORK, PACKAGE, VARIABLE, CONTROL_FLOW
         ▼
bash_strategy_mapper.map(primitives: List[SemanticPrimitive]) → List[StrategyTag]
         │    StrategyTag: {primitive_id, layer_affinity: LayerSystemId, strategy_tier: StrategyTier,
         │                  constraint_bounds: Dict, rollback_plan: str, risk_score: float}
         ▼
bash_receipt_serializer.emit(primitives, tags) → BashAnalysisReceipt (JSONL + Markdown + SkillTemplate)
         │
         ▼
[If user requests execution & constraint gate approves] → Phase 2

Phase 2: Constrained Execution Sandbox
──────────────────────────────────────
SandboxExecutor.execute(tags: List[StrategyTag], dry_run: bool = True) → ExecutionResult
         │
         ├─ ConstraintGate: UMA < 0.78, VITAL_MAX_HP == 6, thermal < 75°C
         ├─ LayerBudget: per L0-L8 max concurrent ops (from sovereign_bot_scale_dimensioner)
         ├─ Rollback: each MUTATING op has pre-exec snapshot + inverse command
         └─ Audit: ValidationReceipt with actual vs predicted state delta
```

---

## Strategy taxonomy (L0-L8 layer affinity)

| Layer | Description | Bash semantic primitives | Max concurrency | Latency budget |
|-------|-------------|--------------------------|-----------------|----------------|
| L0_SILICON_PDN | Hardware, PDN, voltage, thermals | CPU-intensive ops (compilation, crypto, compression) | 1024 | 50 ns |
| L1_CHRONO_UMA | Display timing, VBlank, UMA bus | Memory-heavy ops (large file I/O, mmap, shared memory) | 256 | 3.5 ms |
| L2_SPATIAL_SYMPLECTIC | D6 Hex-HSL, symplectic | Spatial/geometry ops (3D transforms, mesh processing) | 64 | 16.66 ms |
| L3_COGNITIVE_CADENCE | Inertial hysteresis, cadence | Long-running pipelines, batch processing | 64 | 200 ms |
| L4_COORDINATION_FABRIC | SPSC 128B channels, IPC | Inter-process pipes, subprocess spawning, IPC | 16 | 1.5 ms |
| L5_CONSTITUTIONAL_GATE | ArtifactGate, VITAL_MAX_HP=6 | Privileged ops (sudo, system config, kernel modules) | 16 | 5000 ms |
| L6_EXECUTION_FABRIC | NPU, SIMD, OpenVINO | GPU/NPU compute, tensor ops, inference | 16 | 16.66 ms |
| L7_BACKPRESSURE_CONTROLLER | Fluid throttle, raymarch LOD | Network I/O, streaming, backpressure-sensitive | 16 | 1.5 ms |
| L8_TRANSACTIONAL_COMMIT_LEDGER | 2PC, Merkle, double-entry | Atomic transactions, git commits, DB migrations | 16 | 2.5 ms |

**StrategyTier** (derived from layer + op_type): `READ_ONLY`, `MUTATING_LOCAL`, `MUTATING_SYSTEM`, `PRIVILEGED`, `LONG_RUNNING`

---

## Semantic primitive taxonomy

| op_type | Examples | Default layer | Default tier | Constraint bounds |
|---------|----------|---------------|--------------|-------------------|
| FILE_READ | `cat`, `head`, `grep`, `awk` (read) | L1 | READ_ONLY | max_memory 0.5, max_latency 100ms |
| FILE_WRITE | `tee`, `>`, `>>`, `sed -i`, `cp`, `mv` | L1 | MUTATING_LOCAL | max_memory 0.6, rollback: backup + restore |
| PROCESS_SPAWN | `cmd &`, `subprocess`, `nohup` | L4 | MUTATING_LOCAL | max_concurrency 4, timeout 300s |
| PIPE | `\|`, `tee`, `xargs` | L4 | MUTATING_LOCAL | max_latency 500ms |
| REDIRECT | `>`, `2>`, `&>`, `<`, `<<` | L1 | MUTATING_LOCAL | same as FILE_WRITE/READ |
| NETWORK | `curl`, `wget`, `ssh`, `nc` | L7 | MUTATING_SYSTEM | max_latency 5s, UMA<0.78 |
| PACKAGE | `apt`, `pip`, `npm`, `cargo` | L5 | PRIVILEGED | requires sudo, rollback: package removal |
| VARIABLE | `export`, `VAR=`, `source` | L3 | READ_ONLY | env scope only |
| CONTROL_FLOW | `if`, `for`, `while`, `case` | L3 | LONG_RUNNING | max_iterations 10000, timeout |

---

## Failure modes & mitigations

| Failure mode | Mitigation |
|---|---|
| Shell injection via crafted bash | `_DANGEROUS_SHELL_RE` screening (from terminal_script_llm_assistant); reject `;`, `&`, `\|`, backticks, `$()`, `rm -rf` |
| Unbounded resource consumption | Per-layer concurrency limits from sovereign_bot_scale_dimensioner; timeout enforcement |
| Mutation without rollback | Every MUTATING op requires pre-exec snapshot + inverse command; dry-run by default |
| Constraint violation at runtime | Pre-execution constraint gate audit (UMA<0.78, VITAL_MAX_HP=6, thermal<75°C) |
| Semantic misclassification | Dual-parser consensus (bashlex + custom); confidence threshold 0.9 |

---

## Validation plan

1. **Unit tests** (`tests/test_bash_neurosymbolic_pipeline.py`):
   - BashAST parsing accuracy on 100+ command corpus
   - Semantic primitive decomposition correctness
   - Strategy tag layer affinity mapping
   - Rollback plan generation for mutating ops
   - Receipt serialization (JSONL + Markdown + skill template)
   - Constraint gate integration (rejects over-budget proposals)

2. **Integration tests**:
   - Phase 1: Static analysis of sample scripts → receipts
   - Phase 2: Sandbox execution with rollback verification
   - Skills library generation: verify SKILL_BASH_* templates render correctly

3. **Benchmark**: 500 bash commands from repo corpus
   - Parse success rate > 99%
   - Strategy tag accuracy > 95% (manual verification sample)
   - Receipt generation < 50ms per command

4. **Lint**: `ruff check src/bash_*.py tests/test_bash_neurosymbolic_pipeline.py`

---

## Ordered tasks

1. **Create `src/bash_semantic_analyzer.py`**:
   - `BashAST` dataclass (using `bashlex` or custom parser)
   - `SemanticPrimitive` dataclass with op_type enum
   - `parse(command: str) → BashAST`
   - `decompose(ast: BashAST) → List[SemanticPrimitive]`
   - Confidence scoring per primitive

2. **Create `src/bash_strategy_mapper.py`**:
   - `StrategyTag` dataclass with layer_affinity, tier, bounds, rollback
   - Mapping table: op_type → (LayerSystemId, StrategyTier, default_bounds)
   - `map(primitives: List[SemanticPrimitive]) → List[StrategyTag]`
   - Risk scoring: `risk = tier_weight * (1 - confidence) + constraint_pressure`

3. **Create `src/bash_pipeline_orchestrator.py`**:
   - `BashPipelineOrchestrator` class
   - `analyze(command: str) → BashAnalysisReceipt` (Phase 1)
   - `execute(receipt: BashAnalysisReceipt, dry_run: bool = True) → ExecutionResult` (Phase 2)
   - `SandboxExecutor` with WSL2/container backend, snapshot + rollback

4. **Create `src/bash_receipt_serializer.py`**:
   - `BashAnalysisReceipt` dataclass (primitives, tags, risk, rollback)
   - `to_jsonl()`, `to_markdown()`, `to_skill_template()`
   - Output to `reports/bash_analysis_<timestamp>.jsonl`

5. **Extend `krystal_kernel/krystal_query1_neurosymbolic_engine.py`**:
   - Add `OP_BASH_ANALYZE`, `OP_BASH_EXEC`, `OP_BASH_ROLLBACK` opcodes
   - `StoredFact` namespace: `bash_analysis`

6. **Extend `projects/last_tribe_vulkan_hybrid_showcase/skills_library.py`**:
   - Add generated `SKILL_BASH_*` templates to `EXECUTABLE_SKILL_LIBRARY`

7. **Create `tests/test_bash_neurosymbolic_pipeline.py`**: 25+ tests

8. **Run tests & lint**: `pytest tests/test_bash_neurosymbolic_pipeline.py -q` + `ruff check`

---

## Open questions (out of scope)

- None blocking. Future: multi-command script flow analysis, cross-script dependency graph, CI/CD integration for bash script validation.