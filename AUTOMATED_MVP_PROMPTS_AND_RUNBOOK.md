# 2-Hodinový MVP Plán Publikácie (GitHub Algoritmy) & Automatizované Prompty

**Cieľ:** Transformovať overený systém (`Krystal-Stack` + `Krystal-Stack Path Game` WebGL2/Godot4) na publikovateľný, okamžite spustiteľný **MVP release**, optimalizovaný pre organické vyhľadávanie a odporúčacie algoritmy GitHubu (*GitHub Topics, 30-second Quickstart, Clean Repo Footprint, Green CI Badges, Community Release Artifacts*).

---

## 1. Dvojhodinový Realizačný Horizont (`T+00` → `T+120 min`)

| Časové okno | Fáza & Konkrétny Výstup | Dopad na GitHub Algoritmy & Adopciu | Stav |
| :--- | :--- | :--- | :---: |
| **`T+00 – T+25 min`** | **Fáza 1: Finálne Integrácie & Packaging (`DONE`)** <br>Jednotný turn pipeline `POST /api/showcase/full_turn_pipeline`, `GET /api/showcase/webgl2_arena`, `[project.scripts]` (`krystal-hub`, `krystal-mvp-gate`) v `pyproject.toml`, `run_mvp_ci_gate.py`. | **Installability & DX Score:** Používateľ aj CI spustí celý stack 1 príkazom (`pip install -e .` → `krystal-hub` / `krystal-mvp-gate`). | `DONE` |
| **`T+25 – T+60 min`** | **Fáza 2: Git Hygiena, `target/` Un-tracking & Clean Tree** <br>Vyčistiť sledované objemné buildy (`git rm -r --cached target` ak ešte sú v indexe) a zjednotiť `README.md` top 15 riadkov s odznakmi na živý WebGL2 build + 30s Quickstart. | **Repo Health & Clone Speed:** Menší klon (`< 50 MB` namiesto stoviek MB) dramaticky zvyšuje *fork/star retention* a úspešnosť GitHub Actions. | `NEXT` |
| **`T+60 – T+95 min`** | **Fáza 3: GitHub Topics, Release `v0.1.0-mvp` & Krátky GIF/Screenshot Walkthrough** <br>Nastaviť 10 cielených GitHub Topics (`openvino`, `vulkan-compute`, `webgl2`, `zero-copy`, `llm-inference`, `godot4`, `formal-verification`, `xerj`, `deterministic-ai`, `npu`), vytvoriť GitHub Release s pripojeným komunitným balíkom z `build_hybrid_community_edition.py` + 30s ukážkou WebGL2 arény. | **GitHub Discovery Algorithm:** Topics + prvý označený *Release* + zelené `krystal_verification.yml` workflow spúšťajú indexáciu do Explore / Topic feeds. | `PLANNED` |
| **`T+95 – T+120 min`** | **Fáza 4: Externý Príjem Spätnej Väzby & Cross-Repo Reference (`Issue Templates` + `Benchmark Card`)** <br>Publikovať `Model/Benchmark Card` výsledkov (`2.31 ms` Vulkan, `192B` HyperTransport, `13/13` testov) + odkaz na `slovak_llm_adapter.py` pre externých AI/Godot vývojárov. | **Engagement Signals:** Čisté `README`, `good first issue` a reprodukovateľné benchmark príkazy zvyšujú interakcie (*issues, clones, stars*). | `PLANNED` |

---

## 2. Automatizované Prompty pre Nepretržitý Beh (`/goal`, `/loop`, `/schedule`)

Skopíruj ľubovoľný z nasledujúcich promptov pre plnú autonómnu orchestráciu bez manuálnych zásahov:

### Prompt A — Automatizovaný Pre-Release Gate & Regresný Audit (`/goal` alebo `/loop 30m`)
```text
Spusti automatickú verifikačnú bránu `.venv\Scripts\python.exe scripts/run_mvp_ci_gate.py`.
Ak zistíš akýkoľvek bare assert, ResourceWarning alebo zlyhanie endpointu `/api/showcase/*`:
1. Lokalizuj autoritu a invariant (`VITAL_MAX_HP == 6`, `UMA < 0.78`, `ΔS = 0`).
2. Urob minimálnu opravu bez zmeny nesúvisiacich súborov.
3. Spusti znova `scripts/run_mvp_ci_gate.py` a zaznamenaj JSON verdikt.
Zastav okamžite, ak je `status == "OK"` a `pytest_exit_code == 0`.
```

### Prompt B — Generátor a Verifikátor Komunitného Balíka (`/goal`)
```text
Vykonaj MVP publikačnú prípravu pre GitHub Release `v0.1.0-mvp`:
1. Spusti `scripts/build_hybrid_community_edition.py` do čistého výstupného priečinka a over, že `verify_trademark_sovereignty` vracia `sovereign_ip_clean == True`.
2. Over `install_krystal.ps1 -Preset PRESET_LAPTOP_8GB_WEBGL2 -Components core,showcase,godot,redis,nextcloud -DryRun`.
3. Zosumarizuj výsledné veľkosti artefaktov, kontrolné súčty SHA-256 a zoznam zmien pre Release Notes.
```

### Prompt C — Vizuálny & Playability Prehľad v Živom Prehliadači (`/browser`)
```text
Otvor `http://127.0.0.1:8000/api/showcase/webgl2_arena` (alebo lokálny `krystal_stack_webgl2_arena.html`),
ponechaj ruku cez Mulligan, odohraj 1 šachový krok a 1 zásah mortárom (over rozšírenie mapy 63 -> 70 hexov),
prepni GLSL Render Preset na `Vulkan Termálna Telemetria` a urob vizuálnu kontrolu FPS a HUD bez prekrytia plochy.
```
