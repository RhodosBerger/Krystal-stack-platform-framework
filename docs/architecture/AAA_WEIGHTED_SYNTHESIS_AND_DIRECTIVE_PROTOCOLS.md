# Krystal Stack AAA Weighted Model Synthesis, Directive Protocols & Multi-Platform Build

**Branch:** `feat/aaa-weighted-md-synthesis`  
**Constitutional Invariants:** `VITAL_MAX_HP == 6`, `UMA < 0.78` ($\neg\text{Valid} \implies \Delta S = 0$), `proposer != evaluator`, zero bare `assert`s.

---

## 1. Prepojenie Starých a Nových Znalostných Báz (.md Pipeline)

| Éra / Zdroj | Overený Dokument | Kľúčový Vstup do Syntézy |
| :--- | :--- | :--- |
| **Staršie základy** | [`FOUNDATION_CHARTER.md`](../../FOUNDATION_CHARTER.md) | Bezpečnosť hardvéru, otvorená evolúcia GAMESA, ekonomická racionalita výpočtu |
| **Staršia genéza** | [`architecture_genealogy.md`](../../architecture_genealogy.md) | Oddelenie `OBS_*` (namerané) vs. `DER_*` (odvodené), DAG kaskády uzlov |
| **Teória výpočtu** | [`reports/master_knowledge_base.md`](../../reports/master_knowledge_base.md) | `TH_01`–`TH_06`, Freivalds verifikácia, hysterézne riadenie, `Render(S) != S` |
| **Pravidlá katalógu** | [`KRYSTAL_PATH_GAME_CATALOG_AND_RULES.md`](../../projects/last_tribe_vulkan_hybrid_showcase/KRYSTAL_PATH_GAME_CATALOG_AND_RULES.md) | Kmeňové identity (*Crystal/Druid/Toxic*), Mulligan, Flag `3+1`, suverénne patenty |
| **XERJ & Tenzorová báza** | [`XERJ_TENSOR_WEIGHTS_AND_PIPELINE_INTEGRATION.md`](./XERJ_TENSOR_WEIGHTS_AND_PIPELINE_INTEGRATION.md) | SHA-256 `weight_fingerprint`, CPU/GPU zero-reload, mikrosekundová telemetria |
| **Art Direction & Systémy** | [`ART_DIRECTOR_CONCEPTS_AND_MODES.md`](../../projects/last_tribe_vulkan_hybrid_showcase/ART_DIRECTOR_CONCEPTS_AND_MODES.md) | 6 hrateľných konceptov, Dota 2 vtáčia kamera (`32° FOV`), RPG dedičnosť plôch, Sims 3 + LLM |

---

## 2. Normalizovaný Váhovaný AAA Model ($W_{\text{AAA}}$, $\sum w_i = 1.00$)

Implemented and continuously verified via `AAAKnowledgePipeline.evaluate_cycle()` in [`aaa_knowledge_pipeline.py`](../../projects/last_tribe_vulkan_hybrid_showcase/aaa_knowledge_pipeline.py):

| Subsystém | Váha $w_i$ | Kľúčové Parametre AAA Renderu & Enginu |
| :--- | :---: | :--- |
| **`render_shader_dota_visuals`** | **0.24** | GLSL ES 3.00 Blinn-Phong + Fresnel + Crevice AO, Dota 2 `fov = 0.56 rad`, `pitch = 1.04 rad`, `2.08×` scale |
| **`authoritative_invariants_zero_copy`** | **0.22** | `VITAL_MAX_HP == 6`, `UMA < 0.78`, `128B / 192B` rámce, nulový `assert` audit |
| **`spatial_combinatorics_and_biome_chunks`** | **0.20** | `14 400` kombinácií uzlov, `7`-hexové Minecraft biomové chunky, `6` sub-slotov na jeden hex |
| **`predictive_player_and_npc_channels`** | **0.14** | 3-krokové stopy hráča aj symetrický koridor NPC + `5` emergentných šablón segmentov |
| **`monotonic_self_calibration`** | **0.10** | Brier/ECE kalibrácia mriežky, dynamický `padding`/`margin` podľa počtu susedov ($0..6$) |
| **`sims3_social_matrices_and_llm_bridge`** | **0.10** | Matice potrieb `[0..100]`, afinita `[-100..+100]`, LLM Gateway s úprimným offline označením |

---

## 3. Protokoly Direktív & Tvorby Skriptov (Podpora viacerých enginov)

1. **Zero Bare Assert Protocol:** Každý produkčný Python skript vyvoláva typovanú výnimku `ContractViolation`, nikdy `assert`.
2. **Engine-Agnostic Template Import:**
   - **WebGL2 / Browser Pod:** [`krystal_stack_webgl2_arena.html`](../../projects/last_tribe_vulkan_hybrid_showcase/web/krystal_stack_webgl2_arena.html) konzumuje rovnaké JSON zmluvy (`/api/showcase/*`) a Wavefront `.obj` modely (`cc0_kaykit_*.obj`, `hero_crystal_valkyrie.obj`, `npc_abyssal_colossus.obj`).
   - **Godot 4 Template:** [`godot_mortar_benchmark_template.py`](../../projects/last_tribe_vulkan_hybrid_showcase/godot_mortar_benchmark_template.py) exportuje/validuje GDScript & `.tscn` mapovanie na `VITAL_MAX_HP == 6`.
3. **Frame-Timeline Live Story Projection ("Živá projekcia príbehu"):** Každý cyklus mapuje aktuálnu snímkovú kadenciu (`120HZ` / `60HZ` / `30HZ`) na synchrónny naratívny beat bez blokovania render vlákna.
4. **Cyklický Promptovací Systém:** `AAAKnowledgePipeline` automaticky generuje prioritizovanú frontu promptov (`P0`/`P1`) podľa aktuálnych úzkych miest a telemetrie snímkovania.

---

## 4. Kontajnerizácia (Docker / WSL) & Natívny Linux Build (Fedora / Debian / Ubuntu)

- **Docker & WSL2:** [`Dockerfile`](../../projects/last_tribe_vulkan_hybrid_showcase/Dockerfile) a [`docker-compose.yml`](../../projects/last_tribe_vulkan_hybrid_showcase/docker-compose.yml) spúšťajú Hub + WebGL2 Arénu na porte `8765`.
- **Natívny čistý Linux (`Fedora`, `Debian`, `Ubuntu`):** [`scripts/build_pure_linux_release.sh`](../../scripts/build_pure_linux_release.sh) deteguje `/etc/os-release`, pripraví systémové knižnice (`dnf` / `apt-get`), virtuálne prostredie a overí plný `run_mvp_ci_gate.py`.
