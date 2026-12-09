# Audit Platformy: Čistenie Dead Kódu, Reorganizácia & Znovupoužitie Starých Konštruktov

**Účel:** Objektívny, meraním podložený audit repozitára (`Krystal-stack-platform-framework`) s dôrazom na odstránenie/izoláciu zastaraných častí a transformáciu cenných starších konštruktov do nového kontextu **Krystal-Stack Path Game**.

---

## 1. Zmeraný Rozsah Platformy & Kde sa Nachádza Záťaž / Dead Code
*(Merané priamym statickým skenom súborového systému bez slepého hádania)*

| Oblasť repozitára | Počet súborov *(lokálne)* | Status & Diagnostika | Odporúčaný zásah |
| :--- | :---: | :--- | :--- |
| `.venv-keras/` a `venv/` | `19 813` + `12 977` | **Redundantné virtuálne prostredia** vedľa hlavného `.venv/` | Vylúčiť zo záloh a CI; ponechať len jednotný `.venv/` riadený cez `install_krystal.ps1` / `.sh`. |
| Koreňový adresár (`.`) | `118` | **Koreňový neporiadok:** desiatky jednorazových `verify_*.py`, `demo_*.py`, `test_*.py` a logy (`test_venv_server.log`, `verify_rag_debug.log`) | Postupne presunúť ad-hoc skripty pod `scripts/legacy_probes/` a udržať čistý koreň (`README.md`, `install_krystal.*`, `pyproject.toml`, `docker-compose.yml`). |
| `legacy_docs/` & `scratch/` | `86` + `534` | Archívne poznámky a pracovné experimenty mimo hlavnej runtime cesty | Ponechať mimo produkčných importov; `scratch/` ostáva git-ignored. |
| `advanced_cnc_copilot/` | `965` *(vrátane `dist/`)* | Paralelná doména CNC + zdvojená `dist/` kópia buildov | Oddeliť ako nezávislý sub-balík alebo udržiavať `dist/` striktne mimo zdrojových kontrol. |
| `brain_cortex_v3/` & `gamesa_cortex_v2/` | `56` + `57` | Staršie iterácie cortex architektúry | Nekopírovať slepo; vyťažiť iba použiteľné algoritmické vzory (pozri nižšie). |
| `projects/last_tribe_vulkan_hybrid_showcase/` | `30` *(vrátane novovytvoreného jadra)* | **Aktívne jadro `Krystal-Stack Path Game`** | Všetky moduly aktívne testované v `tests/test_kmttm_pvp_hybrid_community_build.py` bez dead-code balastu. |

> **Odpoveď na otázku „Je tam veľa dead kódu a ktorých častí sa to dotkne?“:**
> Áno — najväčší objem mŕtveho alebo redundantného obsahu nie je v novom jadre (`showcase` má 30 súborov), ale v **koreňových jednorazových skriptoch (`118` súborov)**, **duplicitných build/cache adresároch (`advanced_cnc_copilot/dist`, `exports/`, `reports/`)**, **dvoch nadbytočných venv prostrediach (`.venv-keras` + `venv` = ~32 790 súborov)** a archívnych priečinkoch (`legacy_docs`, `gamesa_cortex_v2`, `brain_cortex_v3`). Priama konsolidácia sa preto najprv dotkne koreňa repozitára, duplicitných prostredí a starých `verify_*`/`demo_*` skriptov bez narušenia aktívneho jadra `krystal_kernel` ani `projects/last_tribe_vulkan_hybrid_showcase`.

---

## 2. Čo Vytvoriť v Novom Kontexte zo Starých Konštruktov?
Starý kód nie je potrebné len vymazať — najhodnotnejšie architektonické vzory zo starších modulov sme priamo identifikovali na renesanciu v **Krystal-Stack Path Game**:

1. **`brain_cortex_v3/advice_grid.py` & `cortex_3d_grid.py` $\longrightarrow$ Synchronizovaná Taktická AI a Telegrafovanie Ťahov (`TacticalEnemyDirector`):**
   * Pôvodná mriežková rada pre 3D bunky sa v novom kontexte mení na **čitateľného strategického súpera**, ktorý počíta ideálnu bezpečnú vzdialenosť na hexovej mape (`2–3 hexy`), synchronizuje obkľúčenie a dopredu kreslí svoj úmysel hráčovi pri prijateľnej obtiažnosti.
2. **`krystal_janet/cnc_differential_thermal_orchestrator.janet` $\longrightarrow$ Render Preset `THERMAL_IR_PULSE` & Materiálový Node Editor:**
   * Myšlienka termálneho gradientu z CNC simulácie prechádza priamo do render enginu ako **infračervený shaderový preset**, kde teplota a lesk hexu vizualizujú elektrický/výpočtový odpor ($R\ \Omega$) a `UMA` zaťaženie v reálnom čase.
3. **`krystal_janet/aerial_balloons_and_mortars.janet` $\longrightarrow$ Vysokouhlový Balistický Mortár + Bullet-Time Kamera:**
   * Starší Janet prototyp delostreleckých oblúkov našiel priame uplatnenie v goniometrickom riešiči (`sin(2θ) = gR/v²`) a šachovom preklade figúrok pozdĺž osi mortáru.
4. **`advanced_cnc_copilot/.../element_template_engine.py` $\longrightarrow$ Deklaratívne Presety & Node Materiálové Šablóny:**
   * Šablónový motor pre komponenty je pretransformovaný do modulárneho **PBR Material Node Editora** v prehliadači aj v `universal_hardware_presets.json`.
