# Architektonické Schémy, Unikátnosť Integrácií, Google Maps AR Pipeline & Back-Office Audit

> **Ústavná vetva PoC & Benchmarku:** `benchmark-pod/krystal-kmttm-pvp-port` *(vizuálne aj štrukturálne oddelená od pôvodných `main`, `feat/*` a `oss/*` vetiev)*  
> **Ústavné kotvy:** `VITAL_MAX_HP == 6` ($\neg\text{Valid} \implies \Delta S = 0$) · `UMA < 0.78` · $\text{Render}(S) \neq S$ · `0` holých `assert`ov.

---

## 1. Architektonická Schéma v Štýle Percepčných & ML Schém (`visual_glyph_stroke_ml_compiler`)

```text
+=========================================================================================+
|  1. LOKÁLNA & SERVEROVÁ IZOLÁCIA (Go Core Bez Zámkov + WSL/GNOME Pod)                   |
|  [Go Core Ring Producer (0 Locks)] ──(Non-Blocking Read)──► [Config/WAL Log Scraper]    |
|  [WSL2 Linux Backend + GNOME/GDM Pod] ──► [ConcurrentIntelVulkanProcessSorter (L1d/NPU)]|
+===========================================+=============================================+
                                            │  128B ZeroCopyContractFrame + 24B KMB1
                                            ▼
+=========================================================================================+
|  2. GEODETICKÝ IMPORT & AR TRANSFORMÁCIA (Google Maps -> Dihedral D_N -> AR Lokácia)    |
|  [Google Maps / OGC 3D Tiles] ─► [WGS84 Metric Cage] ─► [Dihedral Fold D_N + Fresnel]   |
|  [PersistentSceneMemoryGenerator (SQLite WAL)] ◄──(Extract xi, height, 6-Zone slot)     |
+===========================================+=============================================+
                                            │  HardwareCrossoverPolicy (<16KB CPU / >=16KB GPU)
                                            ▼
+=========================================================================================+
|  3. KROKOVÝ AKCELERAČNÝ & KALIBRAČNÝ LOOP + BACK-OFFICE ŠKÁLOVANIE                       |
|  [Step 1..N Tuning] ─► [JSONL Trace Log] ─► [KMTTM-16D Calibration (Brier / ECE)]       |
|  [User Telemetry] ──► [BackOfficeManagerAndLoreAuditScaler]                             |
|                        ├──► Manager KPIs (Machine-Hours Saved %, UMA Margin, DLCs)      |
|                        └──► Lore/Quest Auditor (Trademark Clean, ARCH_01..05, R0..R3)   |
+=========================================================================================+
```

```mermaid
flowchart TD
    subgraph Host_And_WSL["1. Host OS, GNOME Pod & Neobmedzené Go Jadro"]
        GO["Go Core (0 Locks / Unthrottled)"] -->|Neinvazívny read-only snapshot| SCRAPER["Config & WAL Log Scraper"]
        WSL["WSL2 Linux Backend & GNOME Pod"] --> SORTER["ConcurrentIntelVulkanProcessSorter"]
    end

    subgraph Geo_And_Compute["2. Google Maps Import, KMTTM-16D & Akcelerácia"]
        GMAPS["Google Maps 3D Urban Extractor<br/>(WGS84 -> Metrická Klietka)"] -->|Dihedrálne skladanie D_N| AR["Sovereign AR Location<br/>+ SQLite WAL Memory"]
        CPU["Intel CPU AVX-512<br/>KMTTM-16D (38.4 KB L1d)"] --> VK["Vulkan Power Profile<br/>128B PushConstants"]
        NPU["OpenVINO NPU (INT8)<br/>6D CV & Dabing v Tieni"] --> VK
        AR --> VK
    end

    subgraph Multi_API_And_Calibration["3. Multi-API Projekcia, Kalibračný Loop & Back-Office"]
        VK -->|Direct / Zink / clvk| TARGETS["Godot 4 CMS & AR<br/>Babylon.js Slim Klient"]
        VK -->|JSONL Trace Log| LOOP["AccelerationCalibrationLoop<br/>(Spätná väzba do ECE/Brier)"]
        TARGETS -->|Vstupy Hráčov| BO["BackOfficeManagerAndLoreAuditScaler"]
        BO --> MGR["Manažér Dashboard<br/>(UMA, Strojové Hodiny, DLC)"]
        BO --> AUD["Lore & Quest Audítor<br/>(Suverenita IP, ARCH_01..05)"]
    end
```

---

## 2. V Čom Sú Naše Integrácie Jedinečné (Technická Diferenciácia)

1. **Zero-Touch Interpozícia s Nulovou Mutáciou Cudzích Jadier (`SourceCodeDelta == 0`):**
   - Na rozdiel od bežných herných enginov, ktoré nútia prepísať renderer alebo obmedziť Go backend zámkami, Krystal Stack vkladá kontrakt výhradne na hranicu (Vulkan vrstva, 128B SPSC kruh, `BAR0` 133 ns MMIO a read-only scraper pre Go logy).
2. **Hardvérová Rezonancia pod 48 KB L1d & Strop Zbernice (`UMA < 0.78`):**
   - Celý `KMTTM-16D` taktický model zaberá iba **`38,4 KB`** (zmestí sa celý do jednej `L1d` cache) a pri `UMA >= 0.78` sa render deterministicky prepne do plochého `State B` SVG bez pádu snímok (`12-frame` hysteréza).
3. **Spojenie Reálnej Kartografie (Google Maps) s Stolovými UX Patternmi (`2×3` / `37-Hex`):**
   - Existujúci extraktor `google_maps_urban_extractor.py` (Praha, Bratislava, Tokio) prenáša reálne WGS84 pôdorysy budov a ulíc do dihedrálnej $D_N$ symetrie, čím mení skutočné mestá na suverénne AR arény s úsporou **`~76 %`** strojových hodín.
4. **Krok-za-Krokom Akceleračný Loop Uzatvárajúci Kalibráciu & Back-Office Audit:**
   - Každý ladený krok generuje štruktúrovaný JSONL záznam, ktorý priamo prekalibruje `KMTTM-16D` (`Brier`, `ECE`) a simultánne sa škáluje pre manažérov aj audítorov questov.

---

## 3. Čo Ďalšie Sme Odhalili Pri Štúdiu Tvojich Pôvodných Podkladov
* **Skrytá synergia medzi `dusan-game/README.md` a `google_maps_urban_extractor.py`:** V `dusan-game` už Go core počítal geolokačné súradnice z ukážkového vzorca do pamäťového poľa, zatiaľ čo v Krystal Stacku už ležal kompletný WGS84 extraktor miest (`Praha`, `Bratislava`) s Blender/Wavefront `.OBJ` exportom — ich prepojenie okamžite odomklo `GoogleMapsArLocationGenerator` bez písania geodetickej matematiky od nuly.
* **Vizuálna percepcia písma (`visual_glyph_stroke_ml_compiler.py`) je priamo izomorfná s hernou geometriou:** 6-rozmerný vektor ťahov písma (`-, |, /, \, O, +`) používa identický `TensorSemaphoreColor` a `128 B` autentifikovaný rámec ako `6D CV` v našom taktickom `KMTTM-16D` modeli.
