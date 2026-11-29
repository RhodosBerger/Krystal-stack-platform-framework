# Krystal Stack × Last Tribe — Dizajn Manuál, Osnovy Generovania & Schvaľovacie Línie

**Branch:** `feat/aaa-weighted-md-synthesis`  
**Auditový Strážca:** `MultiStageDesignManualGate` (`proposer != evaluator`, `VITAL_MAX_HP == 6`, `UMA < 0.78`)

---

## 1. Štyri Tematické Presety z Dizajn Manuálov Komerčných Titulov (s Príkladmi)

Definované a strojovo overované v [`COMMERCIAL_MOTIF_PRESETS`](../../projects/last_tribe_vulkan_hybrid_showcase/aaa_knowledge_pipeline.py):

1. **`PRESET_MOBA_LANE_CLARITY` (*MOBA Bird's-Eye Clarity / Dota 2 Motif*):**
   - *Príklad použitia:* Hrdina `STR_KNIGHT` s výbavou `Vanguard Aegis` stojí na vyvýšenom hexe `m3_s0` pod úzkym teleobjektívom (`fov = 0.56 rad ~32°`, `pitch = 1.04 rad ~60°`), zatiaľ čo oproti na `m5_s0` stoja 3 odlíšené NPC jednotky v 6-slotovom sektore mierky `2.08×` s čistým kontrastom línie nad HUD lištou.
2. **`PRESET_CRPG_SURFACE_COMBOS` (*Tactical Elemental Surfaces / CRPG Motif*):**
   - *Príklad použitia:* Seslanie karty na vodivý hex (`TOXIC_SWAMP` / `DESERT`, $R \le 1.0\ \Omega$) spustí operáciu `OP_OHM_SUPERCONDUCT_ARC`, reťazové blesky na 2 susedné polia a vygeneruje koridor `RUNIC_LEY_CONDUIT`.
3. **`PRESET_MYTHIC_NEON_SILHOUETTE` (*High-Contrast Kinetic Rim / Stylized Action Motif*):**
   - *Príklad použitia:* Importovaný vlastný 3D model `hero_crystal_valkyrie.obj` s buildom `Butterfly Glaives` spúšťa rýchle presuny, zanecháva jasné neónové stopy na tmavom obsidiáne (`crevice_ao = 0.90`, `gl_style = 1`) a aktivuje Bullet-Time (`0.25×`).
4. **`PRESET_LIVING_SIM_MATRICES` (*Autonómna Matica Potrieb & Biómov / Simulation Motif*):**
   - *Príklad použitia:* Interakcia *Zdieľať Manu* aktualizuje Sims 3 maticu potrieb a afinitu (`+24`), cez `/api/showcase/sims_llm_dialogue` vygeneruje kontextovú repliku a pri ukončení ťahu vyrastie súvislý lesný biomový chunk (`easeOutBack`).

---

## 2. Osnovy Generovania Kontextu (`GENERATION_OUTLINES`)

| Osnova | Vstupná Štruktúra | Deterministický Výstup & Pravidlo |
| :--- | :--- | :--- |
| **`OUTLINE_1_SPATIAL_BIOME_FIELD`** | `q, r`, sofistikovanosť, kolo | Súvislé `sin/cos` biomové polia, 7-hexové chunky, `t.x + dx` napojenie |
| **`OUTLINE_2_SURFACE_COMBINATORICS`** | `(src_node, dst_node)` z 120 stavov | `OP_*` modifikátory (`14 400` prechodov) s SHA-256 potvrdenkou |
| **`OUTLINE_3_PREDICTIVE_PLAYER_NPC`** | `event_type`, `actor_role` (Hero/NPC) | 3-kroková tieňová trajektória + emergentný segment + stopa na dlaždici |
| **`OUTLINE_4_SIMS_LLM_STORY_BEAT`** | `fps_budget`, `trait_matrix`, `active_op` | Rámcový príbehový beat v HUD (`#live-story-banner`) + dialóg |

---

## 3. Viacstupňové Schvaľovacie Línie (`MultiStageDesignManualGate`)

Žiadny nový mód, osnova ani generovaný kontext nesmie vstúpiť do release buildu bez prechodu cez **4 nezávislé schvaľovacie línie** (`CREATIVE_DIRECTOR != FORMAL_VERIFIER`):
1. **`L1_EPISTEMIC_INVARIANTS_GATE`:** Kontrola ústavných hraníc `VITAL_MAX_HP == 6`, `UMA < 0.78` a `ΔS = 0` pri neplatnom návrhu.
2. **`L2_ART_DIRECTOR_CLARITY_GATE`:** Overenie prítomnosti všetkých 4 komerčných presetov, 4 osnov generovania a čitateľnosti mierky (`>= 1.85×` / 3+ NPC na hex).
3. **`L3_HARDWARE_PERF_BUDGET_GATE`:** Validácia rozpočtu snímok (`16.6 ms / 60 Hz` alebo `8.3 ms / 120 Hz`), časovej osi úloh a ochrany zbernice UMA.
4. **`L4_ZERO_ASSERT_CI_RELEASE_GATE`:** Statická AST kontrola (`0` holých `assert` príkazov naprieč všetkými 9 modulmi) + zelený `run_mvp_ci_gate.py`.
