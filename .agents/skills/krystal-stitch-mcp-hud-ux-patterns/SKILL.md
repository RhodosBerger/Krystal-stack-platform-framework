---
name: krystal-stitch-mcp-hud-ux-patterns
description: UI and UX skill interpreting stitched designs and world-stitching graphs via MCP (`krystal-antigravity-hybrid`, `krystal-antigravity-sse`, Oxygen MCP, or Stitch MCP exports) into concrete 5-zone HUD visual models, CSS/SVG telemetry gauges, and invariant-locked UX patterns (`VITAL_MAX_HP == 6`, `UMA < 0.78`). Use when translating MCP templates/stitches into HUD interfaces, biomechanical skins, or tactile dashboards.
---

# Krystal Stitch-via-MCP to Concrete HUD Visual Model & UX Patterns

Use this skill whenever interpreting stitched screens, stitched component graphs (`stitch_unified_world_map`, `stitched_segments`), or declarative templates fetched via MCP (`krystal-antigravity-hybrid`, `krystal-antigravity-sse`, `nabytok47` Oxygen MCP, or external Stitch exports) into a concrete Krystal Stack HUD visual model and UX interaction system.

---

## 1. Constitutional HUD & Authority Invariants

1. **Pure Projection (`Render(S) != S`):** The HUD never mutates authoritative kernel/game state directly; every control or card slot submits typed proposals (GraphQL `applyPreset`, `/api/showcase/*`, or `STEP_GATE_PROXY`) that fail cleanly with `ContractViolation` (`delta_s == 0`) on breach.
2. **Locked Bounds:** Display and guard `VITAL_MAX_HP == 6`, `UMA < 0.78` (proactive hysteresis downscale hint at `>= 0.70`), and `TEMP <= 75.0 C` (`ARRHENIUS_MAX_TEMP_C`).
3. **Budget-First Rendering:** Support both **Zero-Bloat Wireframe Mode** (`0` WebGL, `0 box-shadow`, `0 backdrop-filter`, inline SVG + CSS custom properties) and **Rich Vector/Biome Mode** without DOM tree reconstruction.

---

## 2. MCP Stitch-to-HUD Interpretation Pipeline (4 Steps)

### Step 1: Discover & Parse Stitch Artifacts via MCP
- **Krystal Hybrid MCP (`krystal-antigravity-hybrid`):**
  1. Call `krystal-discover-primitives` and `antigravity-compose-template` to inspect structural UI primitives and stitch layout slots.
  2. Call `krystal-declarative-to-scene` / `krystal-read-grams` to resolve component topology, impedance/cost tags, and theme bindings.
- **External Stitch MCP / Showcase API Fallback:**
  - When ingesting Stitch screens or Krystal stitched segments (`stitch_unified_world_map`, `/api/showcase/biome_environments`, `/api/showcase/logistics_language_pack`), normalize every input into the **4-Tuple Stitch Packet**:
    - `regions`: spatial slots (`header`, `left_rail`, `center_canvas`, `right_rail`, `bottom_dock`)
    - `tokens`: `--bg`, `--surface`, `--wire`, `--accent`, `--kelvin`, `--fog-density`
    - `interactions`: `[Q]/[W]/[E]/[R]` skill slots, sliders, GraphQL presets, route switches
    - `constraints`: `{uma_ceiling < 0.78, temp_c <= 75.0, vital_max_hp == 6}`

### Step 2: Project onto the Concrete 5-Zone Visual HUD Graphics Model
Map every parsed Stitch packet strictly onto five fixed spatial zones (`CSS Grid` + inline `<svg>`):

1. **`Z1_TOP_SPINE` (`Identity & Constitutional Bar`):**
   - Breadcrumb (`WORLD -> BIOME -> PRESET`), live `VITAL_MAX_HP == 6` pip bar (6 discrete hex/segment pips), and immutable `ΔS = 0` veto LED.
2. **`Z2_LEFT_RAIL` (`Hardware & Physical Telemetry Strip`):**
   - Compact Win32/OpenVINO gauges (`CPU MHz` per physical core lane `1..4`, thermal fuse meter `< 75.0 °C`, `GPU_USM` vs `CPU` active pill).
3. **`Z3_CENTER_RETICLE` (`Stitched Spatial / Vector Field`):**
   - Central transparent SVG viewport (`37-hex` tactical perception grid or `CONVOY_ROUTES` stitched topology spine) using normalized coordinates (`0..1000` viewBox) so HUD scales cleanly across `1080p` and popout windows.
4. **`Z4_RIGHT_RAIL` (`Purposeful Taxonomy & Diff Queue`):**
   - Live filtered event cards tagged with `purpose_id`, SPIR-V kernel digest (`fp32_poly | int8_dot | branch_heavy | mem_stream`), and GraphQL preset diff preview.
5. **`Z5_BOTTOM_DOCK` (`Skill Slots & Skeuomorphic Actuators`):**
   - `[Q]/[W]/[E]/[R]` slots obeying the deterministic 4-state machine (`READY`, `INSUFFICIENT_FRAMES`, `HARDWARE_VETOED`, `PRECONDITION_LOCKED`), paired with a compact tactile **Skeuomorphic Brass Manometer (`UMA < 0.78`)** and **Thermal Knife-Switch Readout**.

### Step 3: Inject Tokens & Export via MCP
- Use `krystal-insert-theme-tokens` (for Krystal Stack scenes) or `oxygen-insert-stylesheet` / `oxygen-html-to-page` (when projecting onto WordPress/Oxygen MCP targets) to swap `State A` / `State B` via pure CSS custom properties (`body.state-b`) with zero DOM teardown.
- Apply biome-specific skin variables from `KBHA v1` (`biome_environment_interpreter.py`) using `L5_visual_projection` (`kelvin_lighting`, `fog_density`, `atmospheric_shader_hint`).

### Step 4: Preview & Verify
- Preview changes with `krystal-preview-scene` (or `oxygen-preview-element`) and verify:
  1. Zero overflow / overlapping Z-fighting elements (`min_plane_separation_epsilon >= 0.012`),
  2. Live invariant enforcement (`UMA >= 0.78` triggers visible `HARDWARE_VETOED` state rather than silent acceptance),
  3. Zero bare `assert`s in supporting Python adapters.

---

## 3. Core UX Pattern Library (`UX-P1` to `UX-P6`)

| Pattern ID | Name | Visual & Behavioral Contract |
|---|---|---|
| **`UX-P1`** | **Zero-Reflow State A/B Token Switch** | Swaps entire HUD theme (Wireframe Noir $\leftrightarrow$ Rich Brass Skeuomorphic) by toggling one root CSS class updating `--bg`, `--surface`, `--wire`, `--accent`, `--kelvin-tint`. |
| **`UX-P2`** | **Biome-Driven Atmospheric Skinning** | Binds `KBHA v1` L1/L5 metrics (`TATRA_BASALT_RIFT` `4200K` heat-haze amber vs `NOIR_NEON_UNDERGROUND` `6600K` cyan occlusion) directly to SVG gradients and edge vignettes. |
| **`UX-P3`** | **Glance-First Progressive Drawer** | Shows only 3 top-level numbers (`HP 6/6`, `UMA %`, `°C`) during combat/runtime; expands GraphQL query box, per-core MHz bars, and Z3 proofs on explicit click. |
| **`UX-P4`** | **Tactile Invariant Veto (`ΔS = 0`)** | Invalid slider drags or unsafe triggers produce immediate amber/crimson detent stop, explain exact breach (`ERR_UMA_CEILING` / `ERR_THERMAL_VETO`), and keep authoritative state unchanged. |
| **`UX-P5`** | **Multi-Window Rail Offloading** | Separates main `Z3` spatial canvas (`60 Hz` lock window) from `Z2`/`Z4` telemetry & GraphQL tuner popout windows synced cleanly via `/api/showcase/windows_cooperation`. |
| **`UX-P6`** | **Skeuomorphic-Digital Hybrid Dial** | Pairs an SVG analog arc needle (`Brass Pressure Manometer` / `Thermal Breaker`) with a monospace tabular numeric pill so operators perceive margin trends peripherally at a glance. |
