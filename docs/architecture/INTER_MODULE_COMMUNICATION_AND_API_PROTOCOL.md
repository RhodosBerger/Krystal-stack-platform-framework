# Krystal Stack × Last Tribe — Inter-Module Communication, Semaphores, Zero-Copy Gaming Variants & 10-Day Monetizable MVP Plan

**Branch:** `feat/aaa-weighted-md-synthesis`  
**Verified Zero-Copy Substrate:** `krystal_kernel/zero_copy_contracts.py` (`128B` binary contract frames, `96B` HMAC-SHA256 authenticated prefix, canonical IEEE-754 floats) & `krystal_kernel/zero_copy_ring.py` (Lock-free SPSC `CL0/CL1` ring buffer avoiding false sharing).

---

## 1. Mapa Medzimodulovej Komunikácie & API Volaní (`hub_router.py`)

| Modul & Autoritatívna Metóda | API Endpoint (`http://127.0.0.1:8765`) | Vstupné Parametre | Výstupný Kontrakt & Strážca |
| :--- | :--- | :--- | :--- |
| `SpatialEngine` (`showcase_engine.py`) | `GET /api/showcase/status` | – | Globálny stav & `VITAL_MAX_HP == 6` |
| `FullTurnPipeline` (`hub_router.py`) | `POST /api/showcase/full_turn_pipeline` | `tribe`, `tile_id`, `biome`, `pq/pr/eq/er`, `uma_utilization` | Balistika + AI + 192B syntéza + KB receipt |
| `ProceduralSceneCompositor` (Minecraft Growth) | `GET/POST /api/showcase/minecraft_biome_growth` | `existing_coords`, `sophistication_score`, `incoming_players_count` | 7-hex chunky, `npc_per_polygon == 3`, `UMA < 0.78` |
| `ModularDisplaySystem` (Dynamic Grid) | `GET/POST /api/showcase/display_layout` | `existing_coords`, `padding`, `margin`, `combat_scale` | Hustota susedov `0..6`, `dynamic_grid_scale`, `camera_auto_zoom` |
| `SelfImprovingCalibration` + `PredictiveEventChannel` | `GET/POST /api/showcase/predictive_channel` | `observed_frame_ms`, `event_type`, `npc_event`, `pq/eq` | Brier/ECE + 3-kroková stopa hráča aj NPC + emergentný segment |
| `TransitionCombinatoricsEngine` (14,400 stavov) | `GET/POST /api/showcase/combinatorics_transition` | `sb`, `sa`, `sn`, `db`, `da`, `dn`, `uma` | Operácie `OP_*`, `dmg/move/hp_delta`, SHA-256 receipt |
| `Sims3SocialMatrixAndLLMSubsystem` | `GET/POST /api/showcase/sims_llm_dialogue` | `speaker_id`, `listener_id`, `interaction`, `affinity`, `prompt` | Matica potrieb `[0..100]`, afinita `[-100..+100]`, LLM/template odpoveď |
| `PromptCompositionSolver` (AAA Scene Inference) | `GET/POST /api/showcase/compile_prompt_scene` | `prompt`, `uma_utilization` | `PlacedSlots` (`clearance`), `StitchedSegments`, heuristika & `ground_y=0.0` |
| `SpatialMovementBoundsSolver` + `AdventureParallelAIMicroservice` | `GET/POST /api/showcase/adventure_movement_micro` | `q`, `r`, `biome`, `movement_mode`, `allow_live_llm` | 6 vektorov pohybu v mantineloch + paralelný AI príbeh + Genie export |
| `HardwareSemaphoreScenePipeline` + `UMABandwidthAdaptiveScaler` | `GET/POST /api/showcase/semaphore_and_uma_scaler` | `scene_1_phase`, `scene_1_duty_pct`, `historical_runs_mb`, `scene_2_prompt` | Semafor Scene #2 + EMA predikcia pamäte v MB pod `UMA < 0.78` |
| `AAAKnowledgePipeline` + `MultiStageDesignManualGate` | `GET /api/showcase/aaa_pipeline` | `cycle`, `fps`, `event`, `op`, `biome` | Normalizované váhy ($=1.0$), AST audit (`0` assertov), 4 schvaľovacie línie |
| `Godot Asset & Hero Build Server` | `GET /api/showcase/godot_asset`, `/hero_builds` | `name=*.obj`, `category`, `build` | Overené CC0 KayKit & procedurálne `.obj` modely (`HTTP 200`) |

---

## 2. Hardvérové Semafory, Nezávislý UMA Škálovač & Zero-Copy Herné Varianty

### A. Dvojscénový Semafor + Nezávislý UMA Škálovač
1. Keď **Scéna #1** prejde do ľahkej fázy zobrazovania (`scene_1_phase == "LIGHT_DISPLAY_ONLY"`, záťaž $\le 35\%$), `UMABandwidthAdaptiveScaler` vypočíta bezpečnú alokáciu z historických behov (EMA vyhladenie $\times 1.12$) pri zachovaní `64 MB` rezervy pre `ZeroCopyContractRing` a stropu `UMA < 0.78`.
2. `HardwareSemaphoreScenePipeline` uvoľní neblokujúci `threading.Semaphore(1)` a spustí **paralelný výpočet Scény #2** (`PromptCompositionSolver.compile_from_prompt`), aby hráč nepocítil žiadne seknutie pri prechode!

### B. Overené Zero-Copy Herné Varianty (vychádzajúce z `zero_copy_contracts.py` & `zero_copy_ring.py`)
1. **Rollback Fighting / PvP Sync Netcode Variant:** `128B` fixné stavy bez alokácie stringov umožňujú bitovo presné ukladanie a vracanie posledných 1 024 snímok (`ZeroCopyContractRing`) s kryptografickou detekciou roztrhnutého rámca (`TornFrameDetectedError` / `96B` HMAC).
2. **Engine-Bridge Dual-Process Render (`WebGL2/Godot` <-> `AI Python/Rust`):** Producent (AI taktika / LLM dialóg) zapisuje do zdieľanej `CL0` cache linky a spotrebiteľ (UI / Renderer) číta z oddelenej `CL1` bez lock contention a false sharingu.
3. **Multiplayer Authoritative Lockstep Relay:** Deterministická kanonizácia floatov (`IEEE-754`) zaručuje identický stav medzi Linux (`Fedora/Debian/Ubuntu`), Docker/WSL2 a Windows klientmi.

---

## 3. Fokusovaný 10-Dňový Plán do Monetizovateľného MVP Produktu

Namiesto rozptylu modulov sa všetko spája do jedného uceleného produktu — **Krystal Stack: Sovereign Tactical Arena & Studio Pack**:
- **Produktová línia 1 (B2C Hrateľná Web/Desktop Hra):** Bezplatné demo 63-hexovej arény (`STR/AGI/INT` hrdinovia, `3× NPC` na sektor, Minecraft rast biomov) + platené **Expansion Scenario & Preset Packs** (Ascension Bosses, nové Dota/CRPG sady kariet a vlastné `.obj` postavy).
- **Produktová línia 2 (B2B/Indie Creator SDK cez Docker/Linux):** Hotový kontajner + procedurálny kompozítor + LLM NPC dialógová matica (`Sims 3` vzorce) s garanciou deterministického jadra (`VITAL_MAX_HP == 6`, zero-assert CI brána) pre indie štúdiá.
- **10-Dňová exekučná os:** Dni 1–3 schválenie a zamknutie 4 vizuálnych presetov cez NanoBanana + SVG -> Dni 4–6 balenie Docker + Pure Linux release + Steam/Itch export -> Dni 7–8 živý replayable demo turnaj + LLM trial kľúče -> Dni 9–10 verejné nasadenie MVP a platobná/licenčná brána.
