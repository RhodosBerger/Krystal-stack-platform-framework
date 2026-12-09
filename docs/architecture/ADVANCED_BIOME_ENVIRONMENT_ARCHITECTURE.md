# Krystal 5-Plane Biome-Hardware-Ecology Architecture (`KBHA v1`)

**Dátum:** `2026-12-09`  
**Implementovaný modul:** [`biome_environment_interpreter.py`](../../projects/last_tribe_vulkan_hybrid_showcase/biome_environment_interpreter.py) (`interpret_biome_environment`, `interpret_all_biome_environments`)  
**HTTP & GraphQL rozhranie:** `/api/showcase/biome_environments` a GraphQL pole `biomeEnvironments`

---

## 1. Epistemická klasifikácia
- **Komponenty prevzaté z existujúcich modulov (`VERIFIED-CODEBASE`):** `BIOME_CATALOG` a `ALLOWED_HEURISTIC_NUMERICS` ([`ml_decision_tensor_director.py`](../../projects/last_tribe_vulkan_hybrid_showcase/ml_decision_tensor_director.py)), `HexHslSpectrumPatternIO` ([`derived_game_pattern_io_modules.py`](../../projects/last_tribe_vulkan_hybrid_showcase/derived_game_pattern_io_modules.py)), `PRESET_OPENWORLD_BIOME_8K` ([`scene_constructor_presets.py`](../../krystal_kernel/scene_constructor_presets.py)), `CONVOY_ROUTES` ([`lost_heaven_scenarios.py`](../../projects/last_tribe_vulkan_hybrid_showcase/lost_heaven_scenarios.py)) a `runtime_manifest.json`.
- **Syntéza väzieb (`PATTERN_CANDIDATE`):** Prepojenie fyzikálnych vlastností biómov na hardvérovú alokáciu a OpenVINO/Win32 politiku je označené ako `PATTERN_CANDIDATE`, pričom hardvérové stropy (`4` fyzické jadrá, `UMA < 0.78`, `T <= 75.0 °C`) vychádzajú z našich priamych meraní (`LOCAL-MEASURED`).

---

## 2. 5-vrstvová konkrétna architektúra interpretácie prostredia

```mermaid
flowchart TD
    L0["BIOME_CATALOG + Hex (q,r) + Telemetry (UMA, °C)"] --> L1["L1: Chromatic & Impedance Field (HexHSL + Ohm + Thermal Offset)"]
    L1 --> L2["L2: Hardware Placement (4-Core Optimum, 64B Float32 Slab, OpenVINO CPU/GPU)"]
    L1 --> L3["L3: Logistics & Ecological Automata (Totems, Convoy Bypass, Osmotic/Thermal Rules)"]
    L2 --> L4["L4: Formal Guardrail (VITAL_MAX_HP == 6, UMA < 0.78, T <= 75°C -> ΔS = 0)"]
    L3 --> L4
    L4 --> L5["L5: Passive Projection Render(S) != S (Kelvin, Volumetric Fog, WebGL2/Vulkan Hints)"]
```

### Mapa 6 pokročilých interpretácií prostredia

| Bióm (`BIOME_CATALOG`) | Vyspelá interpretácia prostredia | L1 Fyzika (`Ω` / `ΔT`) | L2 Hardvér & Taxonómia | L3 Logistická ekológia & L5 Vizuál |
|---|---|---|---|---|
| `TECHNO_MYTHIC_CITADEL` | **Synchronizovaná fázová akropola (60 Hz Scanout Core)** | `0.65 Ω`, `+1.5 °C` | `fp32_poly`, `GPU` USM, `mimalloc`, `4` vlákna | Zber harmonických z relé veží; `PRIMARY_CENTRAL_CORRIDOR`; `5800 K`, mosadzné odlesky |
| `TATRA_BASALT_RIFT` | **Geotermálna zlomová roklina** | `1.35 Ω`, `+5.5 °C` | `branch_heavy`, **`CPU` offload**, `ARENA_BUMP`, `4` vlákna | Geotermálny náraz tlačí záťaž z GPU na CPU pod `75 °C`; `BACKUP_FOUNDRY_BYPASS`; `4200 K` |
| `DANUBE_AMBER_MARSH` | **Osmotická viskózna panva (Katalytický tlmič)** | `0.92 Ω`, **`-2.0 °C`**, vlhkosť `0.84` | `int8_dot`, `CPU`, `/dev/shm` THP, `4` vlákna | Chladiaca osmotická hmla stabilizuje INT8 alchýmiu; `4900 K`, volumetrická hmla `0.046` |
| `NOIR_NEON_UNDERGROUND` | **Indukčný labyrint podzemnej zbernice (VBlank Shadow)** | `0.55 Ω`, `+2.5 °C` | `mem_stream`, `GPU` USM, `mimalloc`, `4` vlákna | Indukčné úniky poháňajú `128B` SPSC kanály vo VBlank tieni; `BACKUP_FOUNDRY_BYPASS`; `6600 K` |
| `FAIRYWOOD_RELAY_GROVE` | **Bio-fotonická koreňová svätyňa** | `0.78 Ω`, **`-3.0 °C`** | `int8_dot`, `CPU`, **`1` vlákno** (min. jitter `0.0238 ms`) | Koreňová miazga udržiava pokojovú harmóniu a `VITAL_MAX_HP == 6`; `5200 K`, subsurface rozptyl |
| `SOLAR_SHARD_DUNE` | **Kondenzátorová púšť s vysokým albedom** | `1.45 Ω`, `+4.0 °C` | `fp32_poly`, `GPU` / `2 MiB` Flatcar, `4` vlákna | Prísne prídely energie a automatické zníženie LOD pri `UMA >= 0.70`; `6200 K` |

---

## 3. Hysterézne pravidlo prechodu (`L4 Gate -> Delta S = 0`)
Keď `uma_utilization >= 0.70` (`HYSTERESIS_UPSCALE_RATIO`) alebo `effective_temp_c >= 72.5 °C`, vrstva `L2` automaticky znižuje geometrický rozpočet z `10,000` na `6,000` inštancií (`384 KB` slab), prehodí OpenVINO cieľ na `CPU` a presmeruje konvoj na `BACKUP_FOUNDRY_BYPASS`. Ak vstup prekročí `UMA >= 0.78`, `T > 75.0 °C` alebo `vital_hp > 6`, brána vyvolá `ContractViolation` s nulovou zmenou stavu (`ΔS = 0`).
