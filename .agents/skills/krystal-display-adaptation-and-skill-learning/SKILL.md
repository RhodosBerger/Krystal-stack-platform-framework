---
name: krystal-display-adaptation-and-skill-learning
description: Adaptive UI & Display Capabilities architecture paired with CDT-calibrated Skill Learning over Krystal Stack's L0–L8 Sovereign Layers (`GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER`), 5 display modalities, and live `.agents/skills/*/SKILL.md` feedback loops (`VITAL_MAX_HP == 6`, `UMA < 0.78`). Use when diagnosing UI degradation, mapping display capabilities across hardware tiers, or calibrating agent/UI skills via empirical telemetry episodes.
---

# Krystal Display Adaptation Architecture & Precise Skill Learning

Use this skill whenever selecting, downscaling, or certifying how Krystal Stack renders interfaces across L0–L8 hardware and display constraints (`display_adaptation_and_skill_learning.py`).

## 1. Layers Repository Interpretation (`L0_SILICON_PDN` .. `L8_TRANSACTIONAL_COMMIT_LEDGER`)

Inspect live governing variables directly from `GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER`:
- **L0–L1 (Silicon Thermal & Chrono/UMA):** `UMA >= 0.70` triggers `State B` zero-reflow warning + pixel downscale; `UMA >= 0.78` or `Temp > 75.0 C` triggers hard `ContractViolation` (`Delta S == 0`).
- **L2–L3 (Spatial Geometry & 12-Frame Hysteresis):** `PreciseGeometricLayoutSolver` preserves non-overlapping Golden Ratio / Axial Hex frames (`z_sep >= 0.012 m`) with 12-frame dwell hysteresis (`compute_hysteretic_lod_step`) to prevent UI mode flickering.
- **L4–L7 (Coordination, Gate, OpenVINO/Content Libs, Backpressure):** Transitions cleanly across 5 display modalities:
  1. `WEBGL2_INSTANCED_ARENA` (nominal headroom, `UMA <= 0.68`)
  2. `MULTI_WINDOW_COOP_SURFACE` (split Z3 60Hz canvas + Z2/Z4 Win32/GraphQL rails)
  3. `INFINITE_GEOMETRY_DOM` (Golden Bento / Hex SVG+DOM fed by `content_libs/`)
  4. `WIREFRAME_SVG_ZERO_WEBGL` (fallback under `PACING` / `THROTTLED` backpressure)
  5. `GRAPHQL_HEADLESS_PROJECTION` (pure schema packets for CI/agents)
- **L8 (Transactional Commit Ledger):** Emits purposeful taxonomy receipts (`PURPOSE_CLOCK_ACTUATION`) with Brier calibration residual.

## 2. Precise Skill Learning Protocol (CDT Calibration)

Never promote an unverified adaptation heuristic directly to truth:
1. Run `adapt_display_capabilities(...)` against live telemetry (`uma_utilization`, `ambient_temp_c`, `measured_fps`, `dwell_frames`).
2. Record each episode via `GLOBAL_SKILL_LEARNING_ENGINE.record_episode(...)` tracking `brier_error = min(1.0, |pred_fps - obs_fps| / pred_fps)^2` and standard deviation across episodes.
3. **Promotion Gate:** Requires `episode_count >= 3`, `mean_brier_error < 0.08`, zero constitutional violations, and zero recent error spikes (`>= 0.15`) before reaching `SUPPORTED_WITH_SCOPE`.
4. **Error Prevention Rules (`EPR_xxx`):** Any misprediction (`brier_error >= 0.15`) or `THROTTLED` backpressure automatically appends an explicit `ErrorPreventionRule` pinning safe fallback modalities until 12 quiet dwell frames recover.

## 3. Verification Endpoints & GraphQL

- `GET /api/showcase/display_layers_repository` — L0–L8 kernel layer inspection + capability matrix
- `POST /api/showcase/display_adaptation` — evaluate live adaptation plan + optionally record a calibration episode
- `GET /api/showcase/skill_learning` — retrieve `learning_summary`, `error_prevention_rules`, and verified `.agents/skills/*/SKILL.md` disk inventory
- GraphQL: `query { displayLayersRepository { layerCount totalKernelVariables } skillLearningState { episodeCount evidenceStatus diskSkillCount } }`
