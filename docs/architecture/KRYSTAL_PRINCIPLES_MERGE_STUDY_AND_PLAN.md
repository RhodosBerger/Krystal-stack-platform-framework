# Krystal Stack: Súhrnná štúdia a plán zjednotenia existujúcich informácií nad základnými princípmi projektu

**Dátum:** `2026-12-08`  
**Epistemická autorita:** `KSPP v1` ([KRYSTAL_SOVEREIGN_PRINCIPLE_PACK.md](./KRYSTAL_SOVEREIGN_PRINCIPLE_PACK.md)), [`AGENTS.md`](../../AGENTS.md) & [`krystal_kernel/constants.py`](../../krystal_kernel/constants.py)  
**Cieľ:** Zjednotiť rozptýlené špecifikácie, otvorené SDK, Windows/WSL2 nástroje, výkonnostné aktíva a UI rozhrania pod **jediný bezrozporový kanonický model riadený 10 suverénnymi princípmi (`P1–P10`)**.

---

## I. Diagnóza súčasného stavu: Čo je zjednotené a kde sú ostrovy nesúladu

1. **Silné ústavné jadro (Už existuje v kóde):**
   - Konštanty a výnimky sú formalizované v [`krystal_kernel/constants.py`](../../krystal_kernel/constants.py): `VITAL_MAX_HP = 6`, `FRAME_SIZE_BYTES = 128`, `CACHE_LINE_BYTES = 64`, `UMA_SATURATION_THRESHOLD = 0.78`, `HYSTERESIS_DWELL_FRAMES = 12`, `ARRHENIUS_MAX_TEMP_C = 75.0`, `ContractViolation`.
   - Kryptografické povýšenie dôkazov je implementované v [`krystal_kernel/claim_promotion_protocol.py`](../../krystal_kernel/claim_promotion_protocol.py) (`ClaimPromotionReceipt`).
2. **Zistené ostrovy nesúladu a technologické dlhy (na zjednotenie):**
   - **Fragmentácia dokumentácie:** Koreňový `README.md` je zosúladený s decembrom 2026 (`9833dccd`), kým preklady `docs/i18n/{sk,de,cs}/README.md` sú staršie a nespomínajú nové rozhrania.
   - **Nezjednotený kompilátorový mostík na Windows:** Hostiteľ nemá MSVC Build Tools ani LLVM v `PATH`, no má **`C:\VulkanSDK\1.4.357.0`** (`Include/vma/vk_mem_alloc.h`), **Rust `1.100.0`** v `~/.cargo/bin` a plne funkčné **WSL2 Ubuntu s `gcc 15.2.0`**! Chýbal mostík, ktorý automaticky využije WSL2 GCC pre C11 ABI kompiláciu a kontrolu 128B zarovnania.
   - **Dvojitá definícia presetov a rozptýlené štúdiá:** Presety 3D scény ([`scene_constructor_presets.py`](../../krystal_kernel/scene_constructor_presets.py)) neboli donedávna prepojené s OpenVINO/Win32 profilmi a GraphQL dopytovaním.
   - **Chýbajúca živá RAPL / Joule telemetria na neprivilegovanom Windows:** Zatiaľ čo teplotný senzor (`Win32 ThermalZoneInformation`, napr. `65.05 °C`) a per-core MHz (`CallNtPowerInformation`, `8 × 2419 MHz`) sú čitateľné natívne, tvrdé Joule registre z CPU vyžadujú buď elevovaný MSR prístup, alebo Linux `powercap`.

---

## II. Matica zjednotenia existujúcich modulov nad 10 suverénnymi princípmi (`P1–P10`)

| Princíp KSPP v1 | Existujúca & nová implementácia v sklade | Chýbajúci diel / cieľový merge | Falzifikátor princípu |
|---|---|---|---|
| **P1 Zero-Touch Interposition** | `hub_router.py` izolovaný od `krystal_kernel`, `vulkan_openvino_usm_bridge.py`, Win32 procesné prioritizovanie bez zmeny cudzích bináriek | Zapojiť `VMA` (`vk_mem_alloc.h`) bez úprav zdrojákov RenderDoc/Godot | Modifikácia kódu externého OSS modulu (`SourceCodeDelta != 0`) |
| **P2 Universal 128B Lingua Franca** | `FRAME_SIZE_BYTES = 128`, `platform_peak_assets.py` (`ASSET_01` `11.27×`), WSL2 C11 `_Static_assert(sizeof==128)` | Napojiť `iceoryx2` / `io_uring` zdieľaný SPSC ring medzi WSL2 a Win32 | Nezarovnaný rámec alebo JSON na kritickej IPC ceste |
| **P3 Chronometric Shadow Multiplexing** | `windows_timer_subsystem.py` (`QPC`, `timeBeginPeriod`, MMCSS), `uma_ceiling < 0.78`, Worker Lane Affinity | Synchronizovať WebGL2 VBlank okno s `Cooperation UI` thread schedulerom | `UMA >= 0.78` počas aktívneho scanoutu |
| **P4 Epistemic Type Safety** | `claim_promotion_protocol.py`, prísne štítky `[LOCAL-MEASURED]` vs `[DERIVED]` vs `[UNKNOWN]` | Presadzovať jednotnú validáciu na každom výstupe `/api/showcase/graphql` | Povýšenie simulácie alebo odhadu na `VERIFIED` bez dôkazu |
| **P5 Thermodynamic Hypothesis Metering** | `fetch_thermal_zone_telemetry()` + `ARRHENIUS_MAX_TEMP_C = 75.0 °C` stráž v `openvino_telemetry_graphql_layer.py` | Doplniť Linux `powercap`/RAPL reader vo WSL2/VirtOS namiesto `UNKNOWN` | Prekročenie `75.0 °C` bez okamžitého `THROTTLED_BY_THERMAL_CAP` |
| **P6 Homotopic Conflict Preservation** | Zákaz priemerovania pri rozpore senzorov (`psutil.cpu_freq` vs `CallNtPowerInformation`) | Evidovať spory medzi CPU/GPU/WMI ako oddelené vetvy v GraphQL | Vyhladenie rozporných meraní do jedného čísla |
| **P7 Physical-First Actuation** | `validate_and_export_tuner_config` + `run_openvino_governed_control_step` (`CPU`/`GPU` live meranie pred exportom) | A/B regresný check po aplikácii každého Win32 QoS / power zásahu | Aplikácia zmeny parametra pred prebehnutím fyzickej sondy |
| **P8 Inertial Stability (Hysteréza 12 snímok)** | `render_pipeline_algorithms.py`, `HYSTERESIS_DWELL_FRAMES = 12` | Zdieľať rovnaký hysterézny stav cez `/api/showcase/windows_cooperation` | Kmitanie medzi `GPU`/`CPU` OpenVINO hintmi v rámci 12 cyklov |
| **P9 Full-Frame Provenance** | `ClaimPromotionReceipt` HMAC-SHA256, `96B` autentifikovaný prefix v 128B rámci | Rozšíriť HMAC podpis priamo na `.json` export z `krystal_system_tuner_ui.html` | Neoverený alebo pozmenený konfiguračný balík bez zamietnutia |
| **P10 Noether-Krystal Survival Symmetry** | Všetky neplatné akcie (`uma >= 0.78`, `temp > 75.0`, `hp != 6`) vyvolajú `ContractViolation` s `delta_s == 0` a `HTTP 400` | Nulový počet holých `assert` príkazov naprieč celým `krystal_kernel` | Stavová mutácia (`Delta S != 0`) pri neplatnom vstupe |

---

## III. 4-Fázový plán zjednotenia (Reversible Merge Roadmap)

### Fáza 0: Zamknutie invariantov a čistenie dlhu dokumentácie (`Low Risk`)
- **Akcia:** Auditovať `krystal_kernel/*.py` na výskyt holých `assert`ov (nahradiť za `ContractViolation`) a zjednotiť `docs/i18n/{sk,de,cs}/README.md` odkazom na kanonický `README.md` + túto štúdiu.
- **Akceptačné kritérium (CDT):** AST test prejde so skóre `0` holých `assert`ov v jadrových moduloch.
- **Rollback:** `git checkout` dotknutých súborov dokumentácie.

### Fáza 1: Jediný zdroj pravdy pre presety & GraphQL kontrakty (`Implemented Foundation`)
- **Akcia:** Rozšíriť prepojenie z [`openvino_telemetry_graphql_layer.py`](../../projects/last_tribe_vulkan_hybrid_showcase/openvino_telemetry_graphql_layer.py) tak, aby všetky štúdiá v `krystal_web_hub/server.py` (nielen `/api/showcase/*`) čítali rovnaké `ALL_PRESETS`, OpenVINO profily a `Methodics` cez jednotný endpoint `/api/showcase/graphql`.
- **Akceptačné kritérium (CDT):** Zmena jedného presetu sa okamžite prejaví v `UI` aj `GraphQL` odpovedi bez ručnej synchronizácie dvoch JSONov.

### Fáza 2: Natívna kompilácia cez WSL2 `gcc 15.2.0` + `mimalloc` & `VMA` (`Performance Leap`)
- **Akcia:** Použiť práve zavedený mostík `probe_and_compile_wsl_c11_abi` pre automatické kompilovanie zdieľanej C11 knižnice (`_Alignas(64) ZeroCopyContractFrame`) vo WSL2 a zapojiť `mimalloc` + `C:\VulkanSDK\1.4.357.0\Include\vma\vk_mem_alloc.h` do Rust/natívnych workspace modulov (`Cargo.toml`).
- **Akceptačné kritérium (CDT):** Binárka skompilovaná cez `-Werror` s `_Static_assert(sizeof == 128)` + nameraný p95 benchmark nad baseline (`n >= 25`).
- **Rollback:** Prepnutie na čistý Python/NumPy BLAS fallback, keď WSL2 nie je dostupné (`available: False`).

### Fáza 3: Jednotný „Windows Cooperation Resource Orchestrator“ & Kategóriálny Blueprint
- **Akcia:** Prepojiť `Win32 EcoQoS / Priority / Multi-Window Threading` + `OpenVINO GPU USM` + `WSL2 Coprocessor` cez algebrické efekty (Fáza 5 teórie: čistá separácia *zámeru* alokácie od *OS vykonávateľa*) do jedného ovládacieho panela [`krystal_system_tuner_ui.html`](../../projects/last_tribe_vulkan_hybrid_showcase/web/krystal_system_tuner_ui.html).
- **Akceptačné kritérium (CDT):** A/B test ukáže deterministické pinovanie vlákien na logické jadrá bez porušenia `UMA < 0.78`, `T < 75.0 °C` a `VITAL_MAX_HP == 6`.

---

## IV. Konvergencia modulov kódovej bázy a styčné body s existujúcimi open-source nástrojmi („Reaching Points“)

Na základe živého inventára adresárov repozitára existuje 7 hlavných konvergenčných osí, kde sa moduly Krystal Stack prirodzene stretávajú s bežným open-source ekosystémom (bez úpravy zdrojového kódu OSS podľa **P1 Zero-Touch Interposition**):

| Krystal Stack Moduly & Adresáre (Overené v repozitári) | Existujúce / Kompatibilné OSS nástroje & štandardy | Spoločný styčný bod („Reaching Point“) | Navrhované zjednotenie pod `KSPP v1` |
|---|---|---|---|
| `krystal_kernel/`, `projects/*`, `openvino_oneapi_system/`, `krystal-vino/` | **OpenVINO `2026.4.1`**, **ONNX**, **GGUF / `llama.cpp`**, **`NNCF`**, **NumPy BLAS** | Zdieľané tenzorové deskriptory, `openvino_onnx` / `openvino_gguf` / `openvino_pytorch` frontendy v `.venv`, `GPU_USM_MEMORY` na Iris Xe | Jediný riadiaci graf cez `openvino_telemetry_graphql_layer.py` + INT8 kompresia cez `NNCF` pod termálnou hranicou `< 75.0 °C` (**P5, P7**). |
| `native/`, `src/c/`, `src/shaders/`, `include/`, `C:\VulkanSDK\1.4.357.0` | **Vulkan SDK (`VMA`, `shaderc`, `slang`, `spirv-cross`, `dxc`)**, **WSL2 `gcc 15.2.0`** | C11 `_Alignas(64) ZeroCopyContractFrame` (`128 B`) + Vulkan external memory / SPIR-V shadery | Použiť `wsl_bridge/` + `probe_and_compile_wsl_c11_abi` na overenie `sizeof==128` a napojiť `vk_mem_alloc.h` ako GPU sub-alokátor (**P2, P9**). |
| `rust/`, `src/rust/`, `src/rust-bot/`, `krystal-bitboard/`, `krystal-miner/`, `krystal-ob/`, `gamesa_cortex_v2/` | **Rust `1.100.0` (`serde`, `Cargo` workspace)**, **`mimalloc`**, **`iceoryx2` / `rtrb`**, **`rayon`** | `#[global_allocator]` + lock-free SPSC ringy pre nízkorežijných botov a `epistemic_runtime` (`cdylib`) | Zjednocený `Cargo.toml` workspace s `mimalloc` + `rtrb` zdieľajúcim rovnaký `128B` kontrakt s Pythonom (**P1, P2**). |
| `godot_project/`, `openworld_engine/`, `holographic_engine/`, `ascii_neural_compositor/`, `krystal_web_hub/godot_assets/` | **Godot 4 (`MultiMesh`)**, **Blender `5.2.0`**, **WebGL2**, **`trimesh 5.2.1`**, **glTF/OBJ** | `64B` inštancované `Float32` transform slaby (`ASSET_03`, `82.44×`) a `ALL_PRESETS` zo `scene_constructor_presets.py` | Zosúladiť `ALL_PRESETS` a `GraphQL sceneBindings` tak, aby Godot 4, Blender aj WebGL2 čítali jednotný geometrický rozpočet (**P3, P8**). |
| `krystal_bot/`, `augmented_LLM_generator_system/`, `brain_cortex_v3/`, `cognitive_forge_foundation/`, `krystal_theory/` | **Z3 (`5.4.1.0`)**, **SymPy (`1.14`)**, **NetworkX (`3.7`)**, **FastAPI**, **OpenTelemetry (`1.45.2`)**, **MCP** | Formálne dôkazy (`Z3`), ENLG gramatiky, `ClaimPromotionReceipt` a MCP JSON-RPC nástroje | Smerovať všetky návrhy agentov cez `ArtifactGate` a GraphQL `/api/showcase/graphql` pred zápisom do pamäte (**P4, P6, P10**). |
| `wsl_bridge/`, `krystal_kernel/wsl_*.py`, `docker/`, `deploy/`, `krystal_powershell/` | **Windows 11 Win32 API**, **WSL2 Ubuntu (`Linux 6.18`)**, **`io_uring`**, **`cgroups v2`**, **Docker** | Dual-OS preklad: Win32 `VirtualAlloc` / `CallNtPowerInformation` / `EnumWindows` $\leftrightarrow$ Linux `mmap` / `/dev/shm` / `gcc` | „Windows Cooperation UI“ (`/api/showcase/windows_cooperation`) ako jednotný orchestrátor vlákien, okien a WSL2 kompilácie (**P3, P7**). |
| `krystal_web_hub/`, `wordpress_plugin_krystal/`, `monetizacia/`, `advanced_cnc_copilot/` | **WordPress + Oxygen Builder (MCP)**, **OpenAPI `3.1.0`**, **GraphQL**, **SVG/CSS HUD** | Publikačné a priemyselné rozhrania (`openapi_spec.py`, `/api/showcase/*`, WordPress/Oxygen MCP adaptér) | Exponovať „Methodics over Data“ cez jednotné schéma OpenAPI/GraphQL naprieč web hubom aj externým CMS/CNC uzlami (**P1, P4**). |

> **Hlavné zistenie konvergencie:** Kódová báza už pokrýva všetky vrstvy od silikónu (`Win32`/`WSL2`/`Vulkan`) až po webové štúdiá a WordPress/Oxygen; najslabším spojovacím miestom nie je nedostatok modulov, ale **chýbajúca jednotná zbernica kontraktov** — preto zavedenie GraphQL presetov, `sceneBindings` a `Windows Cooperation Resource Matrix` znižuje počet izolovaných ostrovov bez zásahu do existujúcich jadier.

