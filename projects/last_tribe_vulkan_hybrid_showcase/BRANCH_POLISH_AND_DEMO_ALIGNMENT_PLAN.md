# Plán Ladenia Vetiev, Spätného Inžinierstva a DevTools Syntetizátora Promptov
`[BRANCH: feat/last-tribe-vulkan-hybrid-showcase | INTENSIVE_ACTIVE_DEVELOPMENT: true]`

## 1. Konkrétny Akčný Plán Ladenia a „Polishu“ Aktuálnych Git Vetiev

| Priorita | Cieľová Vetva | Zistený Stav / Problém (`LOCAL-MEASURED`) | Presný Ladiaci Postup (Polish) | Overovací Falzifikátor |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | `feat/last-tribe-vulkan-hybrid-showcase` *(nová aktívna vetva z dnešného `HEAD`)* | Odčlenenie hernej demonštrácie, Godot CMS addonov a Babylon.js rozšírení od jadra `krystal_kernel` | Držať všetok herný showcase výhradne v `projects/last_tribe_vulkan_hybrid_showcase/` a v jadre ponechať čistý `intel_vulkan_concurrent_process_sorter.py` | `BranchAlignmentDebugger.audit_workspace_and_branches()["separation_clean"] == True` |
| **P0** | `feat/cyber60s-keras-panopticon-sonic-appimage` | Sledovaný priečinok `target/` (`1 266` súborov, `815.39 MB`) a `backend_run_log*.txt` (`26+ MB`) v Gite | Odstrániť z indexu bez zmazania z disku (`git rm -r --cached target backend_run_log*.txt`) a potvrdiť `.gitignore` | Veľkosť čistého komunitného exportu `< 500 KB` |
| **P0** | `main` | Zlyhanie maticového jobu `test-python (3.13)` vo workflowe `GAMESA CI/CD` (`45432601688`) | Ošetriť voliteľné natívne/PyTorch importy pod Python `3.13` a spúšťať s `--import-mode=importlib` | Zelený beh `test-python (3.11, 3.12, 3.13)` |
| **P1** | `oss/vision-symbol-isa-visualizer` & `oss/relational-mesh-crud-flow` | `30` commitov za `main`, no obsahujú cenný Vulkan memory & ISA symbol inšpektor | Selektívne preniesť ISA vizualizér ako zásuvný widget do `DEMO_02_POLAR_60S_RADAR_CV` bez rebasingu starých konfigurácií | Nulový regres v `3 092` existujúcich testoch |
| **P2** | `claude/*`, `codex/*` (`PR #1–#3`) | `~400` commitov za `main` — riziko prepísania 128B kontraktov pri priamom merge | Vyťažiť len audit závislostí do `scripts/build_hybrid_community_edition.py` a staré PR čisto uzavrieť | `0` porušení `VITAL_MAX_HP == 6` a `0` holých `assert`ov |

---

## 2. Clean-Room Protokol Spätného Inžinierstva & Špekulatívneho Trasovania (`KR-CLEANROOM-TRACE-1.0`)

Náš protokol nenarúša cudzie servery ani ochrany — vykonáva **čisté pozorovanie verejných stavových prechodov a DevTools metrík v prehliadači**:

1. **Zber cez štandardné DevTools API / pluginy:**
   - `PerformanceObserver` (`longtask`, `measure`), `requestAnimationFrame` delta, `WEBGL_debug_renderer_info` a veľkosť JS haldy.
2. **Špekulatívny výpočet réžie (Konkurenčný JSON/GC WebGL vs. Krystal 128B UMA):**
   - Každá udalosť v klasickom stave (`Mulligan`, `Voľný krok`, `Zahrávanie karty`, `Vrátiť ťah`, `Ukončiť ťah`) prenáša a alokuje v bežnom JSON/DOM strome `~1 840 B` s tlakom na Garbage Collector, kým Krystal prenáša fixný **`128 B` zmluvný rámec (`14.38×` úspora pásma)** + `24 B KMB1` mriežkový paket s nulovou alokáciou haldy.
3. **Postup aktívnej interakcie s modelom frameworku (`DevToolsTelemetryPromptSynthesizer`):**
   - Výstup z DevTools sa automaticky skomprimuje do 4-riadkového mikropromptu (`[KR-MICROPROMPT v1]`: `OBS` $\to$ `DIAG` $\to$ `ACT`), ktorý priamo prikáže modelu frameworku presunúť `6D CV`, kalibráciu Mazákovho modelu a maticu questov do neaktívneho okna `„Druid premýšľa...“`.
