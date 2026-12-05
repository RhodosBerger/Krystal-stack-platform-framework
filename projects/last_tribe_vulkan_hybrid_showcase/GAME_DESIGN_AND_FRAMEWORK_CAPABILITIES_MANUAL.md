# Krystal-Stack Path Game — Finálny Dizajn Manuál, WebGL2 UX & Plán MVP Publikácie

**Kód verzie:** `FINAL_UNIFIED_V4_MVP`  
**Konštitučné invarianty:** `VITAL_MAX_HP == 6`, `UMA < 0.78`, $\neg\text{Valid}(A) \implies \Delta S = 0$, $\text{Render}(S) \neq S$.

---

## 1. Filozofia Rozhrania: 60 FPS Výkon, Maximálne Plátno & Bokeh-Overlay Monitor
Aby rozhranie pôsobilo ako plnohodnotná hra a zároveň ukážkový benchmark technológií Krystal Stack:
1. **Defaultný stav čistého plátna (`~90 %` viditeľnej mapy):** Postranné panely (`Konfigurácia & Režimy`, `Geometria & Ohm`, `Krystal Chatbot & Lore-Quest`, `Merače Výkonu`) sú v základnom zobrazení **zbalené do kompaktných horných prepínačov**.
2. **Optimalizácia na stabilných 60 FPS:** Predpočítané statické vrcholy hexov bez per-frame alokácií objektov, ohraničený adaptívny DPI faktor (`DPR <= 1.5`) a voliteľná eliminácia nákladných canvas shadow filtrov umožňujú plynulý beh pri `60 FPS` (`<= 16.6 ms / snímku`).
3. **Bokeh-Overlay Režim (`🎛️ Architektúra & Bokeh` v menu Merače Výkonu):** Otvára priehľadnú vrstvu rozostreného pozadia (`backdrop-filter: blur(18px)`) nad živou scénou, ktorá priamo spája **dva nástroje**:
   * **Architecture State Diff Monitor („Čo robí a čo mení“):** V reálnom čase porovnáva poslednú a aktuálnu snímku autoritatívneho stavu $S_{t-1} \to S_t$ (pozícia figúrky, delta HP, obsadenie `UMA`, vlnová anomália $\Delta\Psi$, vetva scenára `R0..R3`, aktivácia `KMTTM-16D` lane a potvrdenie `ΔS = 0` pri odmietnutí).
   * **Konfigurátor vplyvu na dej a hru:** Interaktívne ovládače pre **Vlnovú poruchu $\Delta\Psi$** (mení dejovú vetvu a naratívny stav), **Zmenu biómu ostrova**, **Gravitáciu mortáru $g$** (mení balistickú eleváciu $\theta$ a dostrel) a **Agresiu AI nepriateľov** (mení tlak protiútokov v každom ťahu).

---

## 2. Šachovo Inšpirovaná Animácia Prekladu Figúrok po Osi Mortáru
Pohyb hrdinu a figúrok medzi hexami kombinuje **hmatový pocit stolového šachu** s **balistickou osou mortáru**:
1. **Zdvih figúrky (*Chess Pick-Up*):** Pri zadaní kroku alebo zahratí pohybovej karty sa 3D hranol figúrky najprv plynule zdvihne (`lift_y`) nad východiskový hex, zatiaľ čo pod ním ostáva na doske zmenšujúci sa tieň.
2. **Translácia po osi mortáru (*Mortar-Axis Glide*):** Počas letu sa figúrka nakloní pozdĺž vektora $(\Delta x, \Delta z)$ a sleduje vyhladenú parabolickú krivku $y(t) = y_0 + H_{\text{lift}} \cdot \sin(\pi t)$ presne v osi mierenia mortáru $\sin(2\theta) = \frac{g R}{v^2}$.
3. **Dosadnutie a spätná väzba (*Settle & Impact Ring*):** Pri dopade ($t = 1$) sa spustí koncentrický prstenec dopadu v akcente kmeňa (`#2dd3f1` / `#acf227`), aktualizuje sa stopa posledných 2 hexov a stav sa zapíše do reverzibilného Undo zásobníka ($\Delta S = 0$).

---

## 3. Integrované Schopnosti (Capabilities) & Živé Merače Výkonu v Hre
Jediná aplikácia priamo sprístupňuje a v reálnom čase meria 5 vrstiev platformy Krystal Stack:

| Vrstva / Capability | Backend Modul & Endpoint | Živý Merač v Hre |
| :--- | :--- | :--- |
| **1. Real-Time FPS & Render Budget** | [`intel_vulkan_concurrent_process_sorter.py`](../../krystal_kernel/intel_vulkan_concurrent_process_sorter.py) | `FPS`, čas snímky (`ms` vs `8.33 ms @ 120Hz`), počet 3D polygónov, `0 GPU` Wireframe mód |
| **2. Balistické Zameriavanie Mortáru** | [`goniometric_proposer_kernel.py`](../../krystal_kernel/goniometric_proposer_kernel.py) · `/api/showcase/mortar_hex_benchmark` | Elevácia $\theta \ge 45^\circ$, čas letu $t_f$, vrchol $h_{\max}$, počet hexov v dostrele (37-hex board) |
| **3. Tenzorový Model & UMA Strážca** | [`showcase_engine.py`](showcase_engine.py) (`KMTTM-16D`) · `/api/showcase/pvp_step` | Stopa `38.4 KB L1d`, živý slider `UMA` s tvrdým `ContractViolation` vetom pri $\ge 0.78$ |
| **4. Integrovaný Krystal Chatbot & Lore** | [`slovak_llm_adapter.py`](../../krystal_kernel/slovak_llm_adapter.py) + [`senior_prompt_lore_quest_engine.py`](../../krystal_kernel/senior_prompt_lore_quest_engine.py) · `/api/showcase/chatbot` | SHA-256 `weight_fingerprint`, `TTFT (µs)`, Semantic Mirror (SK próza + formálny dôkaz) |
| **5. Godot 4 & Google Maps AR Bridge** | [`KrystalMortarHexBenchmarkTemplate.gd`](godot_addons/templates/KrystalMortarHexBenchmarkTemplate.gd) · `/api/showcase/gmaps_ar` | Dihedrálne $D_6 / D_8$ zloženie Bratislavy a Prahy priamo nad hernou doskou |

---

## 4. Responzívne Breakpointy (`Mobile / Tablet / Desktop`) & Univerzálne Hardvérové Presety
* **Mobile (`< 768 px`):** Ovládanie v zóne palca, výsuvný spodný panel kariet `2×2`, dotykový presun/útok a zbaliteľné zásuvky (otvára sa vždy max. 1 panel cez celú šírku).
* **Tablet (`768 px – 1199 px`):** Delený spodný dok + kompaktný horný pás so zameriavačom mortáru a rýchlymi prepínačmi panelov.
* **Desktop (`>= 1200 px`):** Plne rozbaliteľné ľavé/pravé krídla nad 63-hexovým 3D ostrovom s minimálnym zakrytím hracej plochy v základnom stave.
* **Univerzálne hardvérové presety:** Uložené v [`configs/universal_hardware_presets.json`](configs/universal_hardware_presets.json) (`PRESET_ULTRA_LOW_WEB_SVG`, `PRESET_LAPTOP_8GB_WEBGL2`, `PRESET_INTEL_UMA_24GB_120HZ`, `PRESET_WORKSTATION_DGPU_ARC`).

---

## 5. Odhad Minimálnych Hardvérových Požiadaviek
* **Samotný herný klient + `KMTTM-16D` (`PRESET_ULTRA_LOW_WEB_SVG`, bez živého LLM adaptéra):** `38.4 KB` L1d + ~`291.5 MB` RAM stopa (`MODEL OUTPUT` z `LocalComputeUtilizationPredictor`); v 0-GPU wireframe režime plynulé aj na `2–4 GB RAM` mobile/tablete alebo staršom iGPU notebooku.
* **Plný showcase vrátane lokálneho `SlovakLLMAdapter` (`2B Q4_K_M`):** `[LOCAL-MEASURED]` vyžaduje `1 618.26 MB` (vrátane `512 MiB` KV cache) + `256 MiB` OS rezervu $\implies$ reálne minimum **4 GB voľnej RAM (odporúčané 8 GB systémovej RAM)**; pre `120 Hz` s NPU tieňovaním `16–24 GB UMA`.

---

## 6. Strategické Ciele Transformácie na Aplikačné Vrstvy (`G1–G5`) a Pridaná Hodnota

### Čo prináša Krystal Stack platforme navyše?
Na rozdiel od bežných LLM alebo herných wrapperov pridáva Krystal Stack 4 deterministické vrstvy:
1. **Autoritatívna stavová bezpečnosť ($\neg\text{Valid}(A) \implies \Delta S = 0$):** Žiadny klientský alebo LLM návrh nemôže poškodiť pamäť, prekročiť `VITAL_MAX_HP == 6` ani presýtiť zbernicu nad `UMA >= 0.78`.
2. **Deterministická L1d mikro-architektúra:** Jadro `KMTTM-16D` sa zmestí do `38.4 KB L1d` bez garbage-collector pauz, čo garantuje stabilný budget aj pri súbežnom LLM + 3D renderovaní.
3. **Multi-plane kontinuita (`Kernel <-> C11 ABI <-> Web Hub <-> Godot 4`):** Jedna akcia v UI sa premieta na jeden a ten istý invariant v Rust/C11 jadre, Python hub routeri aj Godot `MultiMeshInstance3D` scéne.
4. **Automatizovaný Zero-to-Hero Setup pre IT & Hry:** Jeden terminálový inštalátor ([`install_krystal.ps1`](../../install_krystal.ps1) / [`install_krystal.sh`](../../install_krystal.sh)) vie na čistom systéme dobudovať Python, `.venv`, Godot šablóny, OpenVINO aj enterprise IT stack (**Redis + Nextcloud**).

### Ciele produkčnej transformácie pre jednotlivé segmenty
| Cieľ | Cieľový segment | Finálna aplikačná vrstva | Merateľná podmienka prijatia (DoD) & Falzifikátor |
| :--- | :--- | :--- | :--- |
| **G1: Herný & XR Benchmark SDK** | Herné štúdiá & Godot 4 vývojári | `Krystal-Stack Path Game` šablóna + GDExtension SPSC bridge | Stabilných `60–120 FPS` na iGPU/UMA (`UMA < 0.78`), deterministická replikácia z `seed S_0`; *Falzifikátor:* frame time > `16.6 ms` pri `PRESET_LAPTOP_8GB_WEBGL2` alebo nesúlad trajektórie. |
| **G2: Suverénne Enterprise IT** | Firemné infraštruktúry (Nextcloud + Redis) | Redis stavový cache/queue profil + Nextcloud WebDAV artifact sync | Automatická replikácia experimentálnych logov & scenárov z `.venv` inštalátora s čistým rollbackom; *Falzifikátor:* strata účtenky zmeny stavu alebo `ContractViolation` pri synchronizácii. |
| **G3: Edge & Lokálna AI bez Cloudu** | Priemysel, zdravotníctvo, offline asistenti | `SlovakLLMAdapter` + OpenVINO CPU/NPU shadow offloading | `TTFT` lokálne merané v µs, kryptografický `weight_fingerprint` na každej odpovedi; *Falzifikátor:* nepodpísaná odpoveď alebo prekročenie pamäťového limitu. |
| **G4: Digitálne Dvojičky & AR Mapy** | Mestské plánovanie & logistika | `/api/showcase/gmaps_ar` dihedrálna $D_6 / D_8$ kalibračná vrstva | Sub-percentná odchýlka pri mapovaní GPS súradníc na axiálne hexy; *Falzifikátor:* drift súradnicového rámca pri $D_n$ transformácii. |
| **G5: Kontinuálna Verifikačná Brána** | Kritické inžinierstvo & CI/CD | Zero-assert runtime kontrakty + izolovaný pre-commit loop | `0` bare `assert` príkazov, `100 %` izolované testy bez `ResourceWarning`; *Falzifikátor:* tiché zlyhanie mutácie pri neplatnom vstupe. |

---

## 7. Plán Integrácie do Godot 4 Engine (`P0 -> P3`)
1. **`P0` — HTTP Telemetry & Hub Bridge (`DONE`):** Godot 4 scény ([`KrystalMortarHexBenchmarkTemplate.gd`](godot_addons/templates/KrystalMortarHexBenchmarkTemplate.gd)) komunikujú s `/api/showcase/mortar_hex_benchmark` a `/api/showcase/pvp_step` pre výpočet trajektórií, hexovej cesty a `VITAL_MAX_HP == 6` validáciu.
2. **`P1` — Live Architecture Diff & Bokeh HUD (`DONE`):** Prenos stavových delta snímok ($S_{t-1} \to S_t$) a synchronizovaných AI dotazov (`/api/showcase/enemy_strategy`, `architecture_diff_emitted`, `glsl_vulkan_style_preset`) priamo do Godot `CanvasLayer` / `KrystalMortarHexBenchmarkTemplate.gd` spolu s ovládačmi $\Delta\Psi$ a gravitácie $g$.
3. **`P2` — Natívny C11/GDExtension 128B SPSC Ring (`PLANNED`):** Náhrada HTTP pollingu za zero-copy 128B SPSC zdieľanú pamäť (`_Alignas(64)`) pre `< 50 µs` synchronizáciu fyziky figúrok pri `120+ FPS`.
4. **`P3` — MultiMeshInstance3D Biome & Weather Sync (`PLANNED`):** GPU inštancovanie všetkých 63 hexov, ľadových kryštálov a častíc výbuchov mortáru priamo podľa zvoleného hardvérového presetu z [`universal_hardware_presets.json`](configs/universal_hardware_presets.json).

---

## 8. Rozšírená Ponuka Povrchových Materiálov, Node Editor & Synchronizovaná AI

### A. Rozšírený Kánon Povrchových Materiálov (Material Node Presets)
Render engine podporuje 5 vizuálnych štýlov (`PAINTED_REALM`, `NOIR_ARCHITECT`, `THERMAL_IR_PULSE`, `SOLAR_AMBER_CITADEL`, `CYBER_WIREFRAME_0GPU`) a interaktívny **Material Node Editor** (`Surface Base -> Roughness/Specular PBR -> Subsurface Emission -> Bevel Contour -> Hex Output`), ktorý rozširuje materiálovú knižnicu o 6 fyzikálne konzistentných povrchov:
* **`Matte Carved Basalt` (`roughness 0.85`, `specular 0.16`):** Hlboký matný sopečný čadič s výrazným hranovým čítaním terénu.
* **`Glacial Cryo-Obsidian` (`roughness 0.18`, `fresnel 0.78`, `sss 0.55`):** Vysoký zrkadlový lesk a podpovrchové kryštalické vyžarovanie.
* **`Bioluminescent Mycelium Bark` (`sss 0.72`, `roughness 0.62`):** Organický machový povrch pre lesné a živé biómy.
* **`Vitreous Acid Ceramic` (`roughness 0.28`, `specular 0.80`, `sss 0.44`):** Sklovitý toxický povlak pre priemyselné a acid sektory.
* **`Gilded Sandstone Alloy` (`bevel 0.90`, `specular 0.76`):** Púštny a citadelský kovovo-pieskovcový kontrast.
* **`Anodized Telemetry Titanium` (`specular 0.95`, `bevel 0.95`):** Technický povrch pre CAD/AR a digitálne dvojičky.

### B. Synchronizovaná Taktická AI na Prijateľnej Obtiažnosti (`TacticalEnemyDirector`)
* Modul [`tactical_enemy_director.py`](tactical_enemy_director.py) riadi koordinovaný pohyb nepriateľa po hexovej mriežke (`step_hexes <= 1` za kolo), udržiava férovú taktickú vzdialenosť (`2–3` hexy), dopredu telegrafuje zámer (`telegraphed_target`) a chráni hráča pred jednorazovým zničením z plného zdravia (`VITAL_MAX_HP == 6`).

---

## 9. Odvodené I/O Moduly Herných Patternov & Alternatívne Herné Systémy
Na rovnakej kontraktovej báze (`VITAL_MAX_HP == 6`, `UMA < 0.78`, $\Delta S = 0$) sú z jadra `krystal_kernel` odvodené 4 špecializované I/O moduly v [`derived_game_pattern_io_modules.py`](derived_game_pattern_io_modules.py) (`/api/showcase/pattern_io`):
1. **`HexHslSpectrumPatternIO`** *(z `cartesian_hex_hsl_grid.py`)*: Transformuje súradnice `(q, r)`, eleváciu a $\Delta\Psi$ na 6-sektorové spektrum `0x10..0x60` a farbu `#RRGGBB`.
2. **`ReactiveInterruptTimingPatternIO`** *(z `audiovisual_graph_diagnostics.py`)*: Časová brána okamžitej reakcie hráča (`PERFECT_PARRY <= 220 ms` $\to 0\text{ dmg}$ + harmonický tón `880 Hz`, `DEFLECT_DODGE <= 520 ms`, inak `DIRECT_HIT`).
3. **`SpatialFieldSurfacePatternIO`** *(z `augmented_spatial_socket_engine.py`)*: Mení mechaniku samotných plôch podľa aktívneho herného systému.
4. **`MomentumSurgeTelemetryIO`** *(z `adrenalin_design_and_unique_sentence_compiler.py`)*: Počíta adrenalínový combo multiplikátor (`1.0×–2.25×`), otras kamery a slovenské hlásenia.

### Alternatívne Dizajny Hracieho Systému & Fungovania Plôch *(inšpirované taktickou arénou `poslednykmen.cz`)*
* **`ARENA_REACTIVE_SKIRMISH` (Reakčná Aréna):** Okamžitá časovaná obrana/úhyb pri protiútoku súpera, kombinovanie kariet v jednom ťahu a asymetrické kmene (`Crystal / Druid / Toxic`).
* **`OHM_CONDUIT_SURGE` (Vodivé Plochy):** Plochy s odporom $R \le 1.0\,\Omega$ vedú reťazové elektrické výboje medzi až 3 susednými hexami.
* **`SEISMIC_SHIFTING_PLATES` (Seizmické Plošiny & Portály):** Hexy dynamicky menia výšku (`+1 dmg` z vyvýšenia) a centrálny portál `m4_s0` umožňuje taktický teleport na okraj arény.
* **`PORTAL_DOMINION_BLITZ` (Dominion & Combo Overdrive):** Obsadzovanie centrálneho uzla (`0/5` bodov) a násobenie adrenalínového combo zásahu pod bullet-time efektom.

---

## 10. Finálne Prepojenie WebGL2, Jednotného Turn Pipeline & Spustenie MVP
* **WebGL2 GPU Engine (`GET /api/showcase/webgl2_arena`):** Obsahuje procedurálnu hviezdnu oblohu (`GL_POINTS`), skosené 3D hexy s kryštálovými koreňmi, rázové vlny dopadu, výberový prstenec cieľa, Mulligan, Vlajku (`3+1`), Globálny efekt a živú integráciu na `POST /api/showcase/full_turn_pipeline`.
* **Jednotný MVP CI Gate & Automatizovaný Runbook:** Pozri [AUTOMATED_MVP_PROMPTS_AND_RUNBOOK.md](../../AUTOMATED_MVP_PROMPTS_AND_RUNBOOK.md) a spusti:
```bash
.venv\Scripts\python.exe scripts\run_mvp_ci_gate.py
```
