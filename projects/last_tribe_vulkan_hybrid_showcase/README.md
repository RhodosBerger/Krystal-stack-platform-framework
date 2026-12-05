# Subprojekt: `last_tribe_vulkan_hybrid_showcase` (Nová Aktívna Vývojová Vetva)

> **STATUS VETVY:** `ACTIVE_INTENSIVE_DEVELOPMENT` (`feat/last-tribe-vulkan-hybrid-showcase`)  
> **HRANICA ARCHITEKTÚRY:** Dôsledne oddelený demonštračný a herno-engino-integračný subprojekt. Pôvodné jadro a dokumentácia `Krystal Stacku` zostávajú nedotknuté; subprojekt volá výhradne verejné akceleračné služby frameworku ([intel_vulkan_concurrent_process_sorter.py](file:///c:/Users/dusan/Documents/GitHub/Krystal-stack-platform-framework/krystal_kernel/intel_vulkan_concurrent_process_sorter.py), `SovereignSubsystemTurnCoordinator`, `DifferentialThreadGearbox`, `GLOBAL_VULKAN_USM_BRIDGE`).  
> **ÚSTAVNÉ KOTVY:** `VITAL_MAX_HP == 6` ($\neg\text{Valid} \implies \Delta S = 0$) · `UMA < 0.78` · $\text{Render}(S) \neq S$ · `0` holých `assert`ov.

---

## 1. Zrkadlové Verzie Dokumentácie (LLM-Efektívny Modulárny Formát)
1. **Pohľad Hardvérového Inžiniera & Projektanta Pokročilých Integrácií:** [MIRROR_01_HARDWARE_ENGINEER_AND_CV_PROJECTION.md](file:///c:/Users/dusan/Documents/GitHub/Krystal-stack-platform-framework/projects/last_tribe_vulkan_hybrid_showcase/docs_mirrors/MIRROR_01_HARDWARE_ENGINEER_AND_CV_PROJECTION.md)
2. **Pohľad UX Architekta & Game Mechanics Dizajnéra (`poslednikmen.cz/sk/demo` ↔ Krystal):** [MIRROR_02_UX_AND_GAME_MECHANICS_PATTERNS.md](file:///c:/Users/dusan/Documents/GitHub/Krystal-stack-platform-framework/projects/last_tribe_vulkan_hybrid_showcase/docs_mirrors/MIRROR_02_UX_AND_GAME_MECHANICS_PATTERNS.md)
3. **Plán Ladenia Vetiev, Spätného Inžinierstva a DevTools Syntetizátora Promptov:** [BRANCH_POLISH_AND_DEMO_ALIGNMENT_PLAN.md](file:///c:/Users/dusan/Documents/GitHub/Krystal-stack-platform-framework/projects/last_tribe_vulkan_hybrid_showcase/BRANCH_POLISH_AND_DEMO_ALIGNMENT_PLAN.md)

---

## 2. Prepojenie Teórií Krystal Stacku (`TH_01..TH_08`) so 7 Zákonmi `dusan-game` (`ENGINE_CONSTITUTION.md`)

| Zákon `dusan-game` (`ENGINE_CONSTITUTION.md`) | Zodpovedajúca Teória / Dôkaz `Krystal Stack` | Výsledná Hybridná Schopnosť v Subprojekte |
| :--- | :--- | :--- |
| **1. Sémantická Kontinuita** (*AxiomEngine*) | `TH_06` + `PROOF_04` (*Grammar-Masked Zero Fabrication*) | Každý objekt, quest a replika dabingu je deterministicky odvodená z axiómu bez halucinácií. |
| **2. Kombinatorická Jedinečnosť** (*Unikátny hash*) | `TH_02` (*Cacheline Quotient Provenance*) | `PersistentSceneMemoryGenerator` ukladá `SHA-256` každej scény a extrahovaných parametrov do SQLite WAL. |
| **3. Adaptívna Rezolúcia** (*6 tierov kvality*) | `PROOF_03` + `DifferentialThreadGearbox` | Automatické delenie medzi oklieštený prehliadač (`State B SVG` / `WebGL2`) a `WSL Vulkan Power Profile`. |
| **4. Morálna Entropia** (*Každá akcia mení svet*) | `TH_08` (*Homotopic Conflict Immunity*) | Vetvenie karmy a polaritných zrážok (`Crystal ⊗ Toxic + Jantár`) bez tichého spriemerovania stavov. |
| **5. Prediktívna Expanzia** (*Svet pred pohľadom*) | `TH_03` + **Parabola prerenderu** $y(z) = 148 - 0.0382 z^2$ | Počas okna `„Druid premýšľa...“` NPU a WSL dopredu vyrenderujú a nakešujú celú parabolickú obálku čankov. |
| **6. Osem-Smerová / Zónová Súvislosť** | `24B KMB1` Bitboard + `IsomorphicContextProjector` | Ten istý stav $S$ sa bez zmeny pravidiel zobrazí ako `2×3` 6-zónový stôl z `/sk/demo` aj ako `37/63-hex` aréna. |
| **7. LLM-Augmentácia pod Ľudskou Kontrolou** | `PROPOSER != VERIFIER` (`8-Gate Turn Coordinator`) | Nekonečné LLM questy nad Markovovou maticou archetypov, kde riešenia vyšších levelov zdieľa komunita. |

---

## 3. Dva Kľúčové Body Dvojvrstvovej Licenčnej Monetizácie (`Dual-Licensing Model`)

1. **Bod M1 — Dual-License Runtime & Hardware Acceleration Tier (Open-Source Hra & Mod SDK vs. Komerčná Krystal Vulkan/Intel Pro Licencia):**
   - *Vrstva A (Komunitná / MIT + Apache-2.0):* Samotný herný showcase, Godot 4 CMS addony, Babylon.js oklieštený klient a komunitný register riešení questov slúžia ako virálny akvizičný lievik pre vývojárov a modderov.
   - *Vrstva B (Komerčná B2B / Studio Licencia v 2-mesačných inovačných vlnách):* Štúdiá a prevádzkovatelia dedikovaných serverov licencujú uzavreté akceleračné profily (`Vulkan Power Profile` nad Intel Xeon/Arc/Iris Xe, `16 KB BAR0` telemetriu, automatický DevTools $\to$ Microprompt optimalizátor a garantované zníženie serverových nákladov na slot).
2. **Bod M2 — Licencovaný Content-Creation & Predictive Campaign Cloud (`Krystal CMS + Infinite Matrix Hub`):**
   - *Dvojzmyselná hodnota (pre hráčske klany aj B2B tvorcov hier):* Základný offline sandbox a 1vAI demo sú zadarmo (presne ako na `poslednikmen.cz/sk/demo`), zatiaľ čo **živé sezónne maticové ťaženia (Level 20–40), hlasový formantový dabing postáv/rozhodcu (`KR-DUB-LLM-1.0`) a white-label Krystal CMS synchronizácia pre Godot/Babylon tímy** bežia na predplatnom s dvojmesačným vydávaním certifikovaných expanzných balíkov.
3. **Bod M3 — Herný Marketingový Lievik (*Witcher × Tatry & Multi-Mode Browser Showcase*):**
   - *Verejná akvizícia sledovateľov cez prehliadač na `127.0.0.1:8080`:* Hrateľné **zaklínačské kontrakty, alchymistické oleje, symplektická choreografia súbojov oboch bojovníkov (`APEX_DUELIST`, `HEAVY_BERSERKER`, `CASTER_KITE`) a prepínanie 4 projekcií jedného stavu (`/api/showcase/mode_showcase`)** slúžia ako priama vizitka pre komunitu, tvorcov videí a GitHub sledovateľov s prechodom na Indie Pro (`€19/mo`) a Enterprise licencie.

---

## 4. Živé Overené Rendery & Rýchle Nasadenie (`scripts/deploy_krystal_stack.ps1`)
- **Hlavný Design System v2.0 Hub:** ![Krystal Hub](../../docs/assets/renders/krystal_hub_design_manual_v2.png)
- **3D Súboj & Zaklínačský Kontrakt:** ![Witcher Battle](../../docs/assets/renders/krystal_engine_v2_witcher_battle.png)
- **Nasadenie & Verifikácia:** Spusti `powershell -ExecutionPolicy Bypass -File scripts/deploy_krystal_stack.ps1` alebo `docker compose -f projects/last_tribe_vulkan_hybrid_showcase/docker-compose.yml up -d`.
