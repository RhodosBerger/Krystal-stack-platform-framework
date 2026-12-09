# Krystal Stack: Engineer Guide to Bounded AI NPC Reasoning, Zero-Copy Patterns & Multi-Variant Expansion

> **Verified Test Suite (`2026-12-09`):** `16 passed in 10.04s` via [tests/test_platform_peak_assets.py](tests/test_platform_peak_assets.py)  
> **Primary Overview:** See [README.md](README.md) · **Variant Roadmap:** [PREDICTED_BENEFITS_AND_VARIANT_EXPANSION_PLAN.md](docs/architecture/PREDICTED_BENEFITS_AND_VARIANT_EXPANSION_PLAN.md) · **Robotics & MLOps Bridge:** [ROBOTICS_AND_MLOPS_THEORY_TO_SIMULATION_PROMPT.md](docs/architecture/ROBOTICS_AND_MLOPS_THEORY_TO_SIMULATION_PROMPT.md)

---

## 1. What Makes Krystal Stack Different for Systems, Game & AI Engineers?

Most AI/NPC frameworks let probabilistic models mutate application state freely, hoping prompts keep behavior sane. **Krystal Stack** enforces a hard mathematical separation across Python, C11, Rust, OpenVINO, and WebGL2/Godot 4:

- **`PROPOSER != EVALUATOR` & `Render(S) != S`:** AI agents, NPC directors, and UIs only *propose* actions; authoritative transitions pass through formal gates ([constants.py](krystal_kernel/constants.py), [claim_promotion_protocol.py](krystal_kernel/claim_promotion_protocol.py)).
- **Constitutional Hard Bounds (`KSPP v1`):** `VITAL_MAX_HP == 6`, `UMA_SATURATION_THRESHOLD < 0.78`, `ARRHENIUS_MAX_TEMP_C <= 75.0 °C`, `FRAME_SIZE_BYTES == 128`, zero bare `assert`s in production paths, and `ΔS = 0` (`ContractViolation` -> HTTP `400`) on any breach.

---

## 2. Inside AI NPC & Scenario Reasoning Behavior

Rather than opaque loop scripting, NPC and scenario reasoning combines four verifiable subsystems:

1. **Fair Synchronized Tactical Kinematics (`TacticalEnemyDirector`):**
   - Implemented in [tactical_enemy_director.py](projects/last_tribe_vulkan_hybrid_showcase/tactical_enemy_director.py) with four distinct movement archetypes: `FLANK_SKIRMISHER`, `HEAVY_BERSERKER`, `CASTER_KITE`, and `APEX_DUELIST` (each parameterized with `preferred_band`, `windup_s`, `lunge_speed`, `stride_arc_m`, `counter_window_s`).
   - Enforces fair single-step budgets (`step_distance <= 1` axial hex), telegraphed future hex coordinates before execution (`telegraphed_next_hex`), and hard non-frustrating counter-damage caps (`<= 2 HP`, never one-shotting full `6/6` HP).
2. **Purposeful Synergy & Decision Tensors (`PurposefulScenarioSynthesizer` & `MLDecisionTensorDirector`):**
   - [purposeful_scenario_synthesizer.py](projects/last_tribe_vulkan_hybrid_showcase/purposeful_scenario_synthesizer.py) binds encounters to explicit purposeful artifact rules (`SYN_TATRY_NOETHER_BASTION`, `SYN_DUNE_THERMAL_SHADOW`, `SYN_FAIRY_CAUSAL_CDT`, `SYN_PODOLIA_DIHEDRAL_SEAL`), while [ml_decision_tensor_director.py](projects/last_tribe_vulkan_hybrid_showcase/ml_decision_tensor_director.py) restricts heuristic mixes strictly to verified IDs `101–108` under Z3 SAT budgeting (`7` concurrent heuristics at `UMA = 0.70 < 0.78`).
3. **5-Plane Biome Environmental Physics (`KBHA v1`):**
   - [biome_environment_interpreter.py](projects/last_tribe_vulkan_hybrid_showcase/biome_environment_interpreter.py) maps `6` cataloged biomes (`TECHNO_MYTHIC_CITADEL`, `TATRA_BASALT_RIFT`, `DANUBE_AMBER_MARSH`, `NOIR_NEON_UNDERGROUND`, `FAIRYWOOD_RELAY_GROVE`, `SOLAR_SHARD_DUNE`) across Chromatic/Ohm fields (`L1`), OpenVINO/thread placement (`L2`), convoy bypass corridors (`L3`), formal safety guards (`L4`), and Kelvin/fog shaders (`L5`).
4. **Unified Control Barrier Lens + Min-Plus Bounded Game Tick (`unified_game_theory_poc.py`):**
   - [unified_game_theory_poc.py](projects/last_tribe_vulkan_hybrid_showcase/unified_game_theory_poc.py) wraps every NPC/player turn inside a discrete-time **Control Barrier Function (`GameControlBarrierLens`)** + **Min-Plus Network Calculus** queue estimator (`D_max = 0.7316 ms`, `95.61%` free 60 Hz frame headroom) and tags every transition with SHA-256 SPIR-V taxonomy logs (`PURPOSE_LOGISTICS_DISPATCH`).

---

## 3. Core Architecture & Verified Benchmarks (`Intel i5-1135G7` Host)

All 7 extracted patterns (`PAT_01–PAT_07`) live as composable Python `ABC / Generic` abstractions in [pattern_algorithm_abstractions.py](projects/last_tribe_vulkan_hybrid_showcase/pattern_algorithm_abstractions.py):
- `BoundedInvariantGate[StateT]` · `AsymmetricHysteresisGovernor[ProfileT]` · `ZeroCopySlabSerializer[FrameT]` · `ContinuousSpatialFieldTransducer[FieldT]` · `PhaseShadowMultiplexer` · `SelfHealingTelemetryLoop` · `MonadicTaxonomyTransmuter[SrcT, DstT]`.

| Measured Layer (`n = 25`, `2026-12-09`) | Observed Median | Speedup / Bound | Source Module |
|---|---:|---:|---|
| **`128B` Zero-Copy SPSC Packer** (`1024` frames) | `0.5920 ms` (`0.0992 ms` @ `256`) | **`9.89×`–`14.19×`** | [platform_peak_assets.py](projects/last_tribe_vulkan_hybrid_showcase/platform_peak_assets.py) |
| **Batched NumPy BLAS Decision Tensor** | `0.0273 ms` | **`357.60×`** (`32.44 GFLOPS`) | [platform_peak_assets.py](projects/last_tribe_vulkan_hybrid_showcase/platform_peak_assets.py) |
| **WebGL2 / Godot `Float32` Instanced Slab** | `0.0097 ms` | **`88.00×`** (`65,536 B`) | [platform_peak_assets.py](projects/last_tribe_vulkan_hybrid_showcase/platform_peak_assets.py) |
| **OpenVINO `2026.4` Cached CPU Probe** | `0.0740 ms` | Live `['CPU', 'GPU']` (`NPU: false`) | [platform_peak_assets.py](projects/last_tribe_vulkan_hybrid_showcase/platform_peak_assets.py) |
| **GraphQL Query & `ΔS = 0` Invariant Veto** | `0.0452 ms` / `0.0078 ms` | Sub-`50 µs` control plane | [openvino_telemetry_graphql_layer.py](projects/last_tribe_vulkan_hybrid_showcase/openvino_telemetry_graphql_layer.py) |
| **WSL2 `Ubuntu` C11 `128B` ABI + `sysbench`** | `483.53 ms` compile & exec | `29,001 MiB/s` memory; `4T` optimal `p95` | [adaptive_threshold_sweep.py](projects/last_tribe_vulkan_hybrid_showcase/adaptive_threshold_sweep.py) |

---

## 4. Quick Start for Engineers Inspecting the Repo

1. **Verify All Core Suites & Live Telemetry Probes:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests\test_platform_peak_assets.py -v
   ```
2. **Explore Interactive Tools & APIs (`/api/showcase/*` via [hub_router.py](projects/last_tribe_vulkan_hybrid_showcase/hub_router.py)):**
   - System Configurator UI, GraphQL Console & Skeuomorphic Brass Gauges: `/api/showcase/system_tuner` ([krystal_system_tuner_ui.html](projects/last_tribe_vulkan_hybrid_showcase/web/krystal_system_tuner_ui.html))
   - GraphQL Telemetry, `sceneBindings`, `biomeEnvironments`, `patternAbstractions`, `unifiedGamePoc`: `/api/showcase/graphql`
   - Audited Community Assets (`32` `.obj` meshes, `6` CC0 KayKit characters) & Open-Source Integration Calculator (`Godot Jolt`, `VMA`, `mimalloc`, `iceoryx2`, `MuJoCo`): `/api/showcase/unified_game_poc`

---

## 5. Planned Variant Expansion Roadmap (Weeks 1–4)

- **Week 1:** Clear the `3` Cohesive Sheaf Distribution Theory (`CSDT`) packaging obstructions in [pyproject.toml](pyproject.toml) / [krystal-vino/core/Cargo.toml](krystal-vino/core/Cargo.toml) (`cech_h1_obstruction_count == 0`) and enable persistent OpenVINO `CACHE_DIR` compilation (`~0.95 s` cold GPU compile $\to$ `< 1 ms` target `[PREDICTED]`).
- **Week 2:** Expand interactive State A/B HUD variants (`Wireframe`, `Skeuomorphic Brass`, `Biome-Adaptive Kelvin`) using [krystal-stitch-mcp-hud-ux-patterns](.agents/skills/krystal-stitch-mcp-hud-ux-patterns/SKILL.md) and component scale tiers `{1..24}` normalized onto `VITAL_MAX_HP == 6`.
- **Week 3:** Bind CC0 meshes (`1536.14 KB`) into `godot_project/` (`Jolt` MIT) and compile native WSL2/Rust allocators with `mimalloc` + Vulkan `VMA`.
- **Week 4+:** Promote `Apache-2.0` Robotics (`MuJoCo`/`Rapier`, `iceoryx2`) and MLOps (`NNCF INT8`) variants through HMAC `ClaimPromotionReceipt` audit gates.
