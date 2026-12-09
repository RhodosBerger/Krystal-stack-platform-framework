# Krystal Stack: Hĺbkový prieskum nástrojov ladenia, otvorených SDK, alokácie v OS, Windows API akcelerácie a dátových endpointov

**Dátum overenia:** `2026-12-08`  
**Repozitár / Vetva:** `feat/lost-heaven-krystal-hybrid` @ `9833dccd9bc5c77f71091ece916c357ba05d4fc5` (`0` / `0` oproti `origin/feat/lost-heaven-krystal-hybrid`)  
**Epistemický protokol:** Striktné oddelenie `[LOCAL-MEASURED]` (namerané na tomto Windows hosti), `[VERIFIED-HOST-INVENTORY]` (reálne prítomné v `.venv`/SDK), `[DERIVED / HYPOTHESIS]` (teoretické modely a externé SDK bez lokálneho behu) a `[UNKNOWN]` (neoverené bez fyzického merača).

---

## 1. Stav synchronizácie dokumentácie a repozitára (`VERIFIED-HOST-INVENTORY`)

- **Aktuálny stav `git`:** `feat/lost-heaven-krystal-hybrid` je plne zosynchronizovaná s `origin/feat/lost-heaven-krystal-hybrid` (`0 0`).
- **Commit `9833dccd` (`evenig`, Dec 5 2026):** už obsahuje aktualizovaný koreňový `README.md`, `AI_STUDIO_EXACT_VISUAL_PROMPTS.md`, Blender 5.2 rendery, `configs/combinatorial_variations_matrix.json`, `configs/visual_engine_narrative_protocols.json`, `ubuntu_virtos_builder.py` a `krystal_virtos_shell.html`.
- **Zistený dlh dokumentácie:** Jazykové mutácie `docs/i18n/sk/README.md`, `docs/i18n/de/README.md` a `docs/i18n/cs/README.md` časovo zaostávajú za decembrovými aktualizáciami koreňového `README.md`.

---

## 2. Audit open-source nástrojov, SDK a chýbajúcich dielov skladačky

### 2.1 Overené prítomné nástroje na hosti (`Intel i5-1135G7 @ 2.40 GHz`, 4 jadrá / 8 vlákien, L2 5120 KB, L3 8192 KB, 23.7 GB RAM)
- **Python `.venv`:** `openvino==2026.4.1`, `openvino-telemetry==2025.2.0`, `numpy==2.5.4`, `z3-solver==5.4.1.0`, `psutil==7.2.2`, `py-cpuinfo==9.0.0`, `opentelemetry-api==1.45.2`, `opencv-python-headless==5.0.0.93`, `trimesh==5.2.1`, `sympy==1.14.0`, `networkx==3.7`, `pydantic_core==2.50.4`, `fastapi==0.162.7`, `uvicorn==0.54.0`, `pytest==9.2.0` + `cProfile`/`pstats`/`tracemalloc`/`struct`.
- **Natívne SDK na disku:**
  - `C:\VulkanSDK\1.4.357.0` (overená prítomnosť `Include/vma/vk_mem_alloc.h` — **Vulkan Memory Allocator**, `shaderc`, `glslang`, `slang`, `spirv-cross`, `dxc`, `SDL2`, `SDL3`, `Volk`).
  - Rust toolchain v `C:\Users\dusan\.cargo\bin` (`rustc 1.100.0`, `cargo.exe`, `cargo-clippy.exe`, `cargo-miri.exe` — *dôležité zistenie*: nie je v predvolenom shell `PATH`, nutné volať explicitne alebo pridať do `PATH`).
  - `Blender 5.2.0 LTS`, `Node.js`, lokálne Win32 jadro v [`krystal_kernel/windows_timer_subsystem.py`](../../krystal_kernel/windows_timer_subsystem.py) (`QPC`, `CreateWaitableTimerExW`, `timeBeginPeriod`, `AvSetMmThreadCharacteristicsW` MMCSS).

### 2.2 Chýbajúce diely skladačky a otvorené SDK (čo zapadá a čo zatiaľ chýba)
| Kategória | Nástroj / SDK (Open Source) | Stav na hosti | Ako zapadá do Krystal Stack skladačky |
|---|---|---|---|
| **C/Rust CPU Alokátor** | **`mimalloc`** (MIT, Microsoft Research), prípadne `rpmalloc` / `jemalloc` / `snmalloc` | **CHÝBA** v `Cargo.toml` (`#[global_allocator]` ostáva systémový) | Bezlockové thread-local free-listy, nízka fragmentácia a voliteľná podpora `MEM_LARGE_PAGES` / huge pages pre `epistemic_runtime` a `rust-bot`. |
| **GPU Alokátor** | **VMA (`vk_mem_alloc.h`)** + `gpu-allocator` crate | **PRÍTOMNÝ** v `C:\VulkanSDK\1.4.357.0\Include\vma\`, nezapojený do Rust/C buildu | Sub-alokácia `VkDeviceMemory` blokov bez drahých driver volaní; znižuje fragmentáciu GPU pamäte pri Vulkan render passoch. |
| **Zero-Copy IPC & I/O** | **`iceoryx2`** (Apache-2.0) / `rtrb`, **`liburing` (`io_uring`)** | **CHÝBA** | Štrukturálne zapadá priamo na P2 (`128B ZeroCopyContractFrame`): zdieľané kruhové buffery (`/dev/shm` na Ubuntu VirtOS) bez kopírovania cez sokety; `io_uring` odstraňuje syscall overhead pri I/O. |
| **Topológia & Work-Stealing** | **`hwloc`**, **`oneTBB`**, Rust **`rayon`** / `crossbeam` | **CHÝBA** | Presné mapovanie L1/L2/L3 cache domén a hybridných P/E jadier tak, aby 8-vláknové plánovanie nespôsobovalo cache-line bouncing. |
| **AI Kompresia & Profiling** | **`nncf`** (OpenVINO INT8/INT4 PTQ), **`Tracy`**, **`RenderDoc`**, **`PresentMon`**, **`py-spy`**, **`scalene`** | **CHÝBA** v `.venv` / PATH | `nncf` zníži pamäťový footprint OpenVINO grafov (menej prenosov cez UMA zbernicu); `Tracy`/`PresentMon` merajú reálny scanout a synchronizačné bubliny namiesto odhadov. |
| **Win Natívny Kompilátor** | **`LLVM/Clang` (`clang-cl`)**, **MSVC Build Tools / Windows Kits** | **CHÝBA** (`MISSING` z diskového auditu) | Bez nich nemožno natívne kompilovať C11/C++ kód s VMA na Windows (`C:\VulkanSDK`); momentálne je natívnou kompilovanou cestou buď inštalácia LLVM, alebo Rust `rustc 1.100.0` cez MSVC linker. |

---

## 3. Energetická efektívnosť alokácie v Jouloch (`J`) — teória vs. lokálna merateľnosť

Podľa fyzikálneho modelu pamäťovej hierarchie (Mark Horowitz, ISSCC 2014 *„Computing’s Energy Problem“*, pomery na 45 nm technológii ako architektonický prior `[DERIVED]`):
- **32-bit ALU operácia:** ~`1 – 5 pJ`
- **Register File:** ~`6 pJ`
- **L1 Cache zásah:** ~`25 pJ`
- **Riadiaca réžia (dekódovanie, pipeline):** ~`70+ pJ`
- **Prístup do externej DRAM:** **`1 000 – 2 000 pJ` (`1 – 2 nJ`)** — rádovo **~100× drahšie** než lokálny výpočet.

**Prečo „funkčné“ / arena / slab / zero-copy alokácie teoreticky vykazujú vyšší výkon na Joule (`Performance / J` a nižší `Energy-Delay Product`):**
1. **Priestorová a časová lokalita (`L1/L2` namiesto DRAM):** Súvislé `Float32` slaby a zarovnané `128B` štruktúry (`_Alignas(64)`) držia aktívny working-set v `L2 (5 MB) / L3 (8 MB)`, čím nahrádzajú `1–2 nJ` DRAM row-miss operácie za ~`25 pJ` L1 zásahy.
2. **Eliminácia GC / Linked-List Pointer Chasing:** Funkčná / region-based (Arena / Bump) alokácia vytvára objekty sekvenčne v súvislom bloku a uvoľňuje celú arénu naraz v $O(1)$ posunom jediného ukazovateľa — bez atomických zámkov a bez prechádzania rozptýleného grafu v DRAM pri garbage collection.
3. **Koalescencia zápisov a nulové kopírovanie (`P2 Zero-Copy`):** Priamy zápis do predalokovaného ring buffera eliminuje duplicitné alokácie a `memcpy` cykly cez zbernicu, čím znižuje dynamickú energiu UMA aj zahrievanie pod limitom `ARRHENIUS_MAX_TEMP_C = 75.0 °C`.

> **Epistemická bariéra (`UNKNOWN` na tomto hosti):** Neprivilegovaný WMI (`MSAcpi_ThermalZoneTemperature`) ani štandardné OS rozhrania na tomto Windows hosti nevrátili živé RAPL Joule registre. Skutočná úspora v **Jouloch (`J`)** je preto zatiaľ klasifikovaná ako `[DERIVED / HYPOTHESIS]`; lokálne máme priamo namerané iba rýchlostné skrátenie času a zmenšenie dátových štruktúr (`E = ∫ P dt`).

---

## 4. Ako alokácia súvisí s prostrediami operačných systémov (Windows vs. Ubuntu VirtOS)

| Vrstva pamäte / OS | Windows (Hostiteľ) | Linux / Ubuntu VirtOS (Cieľový sandbox) | Praktický dopad pre Krystal Stack |
|---|---|---|---|
| **Základná alokácia virtuálnej pamäte** | `VirtualAlloc` (`MEM_RESERVE` + `MEM_COMMIT` oddelene) | `mmap(MAP_ANONYMOUS)` s optimistickým commitom (Lazy page fault + OOM killer) | Windows vyžaduje explicitný commit alebo `MIMALLOC_ARENA_EAGER_COMMIT`; Linux alokuje fyzické stránky až pri prvom zápise. |
| **Veľké stránky (TLB optimalizácia)** | `MEM_LARGE_PAGES` (`2 MiB`, lokálne overené `GetLargePageMinimum() == 2097152`) — **vyžaduje** privilégium `SeLockMemoryPrivilege` | `MAP_HUGETLB` alebo `madvise(MADV_HUGEPAGE)` (Transparent Huge Pages) | Redukuje počet TLB missov pri maticiach a modeloch zo 4 KiB stránok na 2 MiB stránky (`512×` menší tlak na TLB). |
| **Zdieľaná pamäť pre `128B` IPC** | `CreateFileMappingW` + `MapViewOfFile` (alebo `MapViewOfFileNuma2`) | `/dev/shm` (`shm_open`) alebo anonymné `memfd_create` + `mmap` | Umožňuje jednotný Zero-Copy SPSC kruh medzi Python/Rust/Web vrstvou bez sieťového kopírovania. |
| **Plánovanie jadier & QoS pamäte** | `SetProcessInformation(ProcessPowerThrottling)` + `SetThreadInformation(MemoryPriority)` | `cgroups v2` (`memory.high`, `cpu.weight`) + `sched_setaffinity` / `mbind` | Zabraňuje degradácii výpočtových vlákien do úsporného režimu (EcoQoS / E-cores) na úkor priepustnosti. |

---

## 5. Windows API akcelerácia a vplyv na Geekbench (`LOCAL-MEASURED` vs. limity)

**Priame meranie stavu Windows API na tomto hosti (`2026-12-08`):**
- `powercfg /getactivescheme`: `8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c (High performance)`
- `NtQueryTimerResolution`: `timer_cur_ms = 1.0 ms` (`timer_min_ms = 15.625 ms`, `timer_max_ms = 0.5 ms`)
- `GetLargePageMinimum()`: `2097152 B` (`2 MiB`)
- `GetPriorityClass`: `0x20` (`NORMAL_PRIORITY_CLASS`)
- `GetProcessAffinityMask`: `0b11111111` (`8` logických vlákien dostupných)
- `whoami /priv`: `SeLockMemoryPrivilege` **nie je prítomné** v bežnom neprivilegovanom tokene (`MEM_LARGE_PAGES` zatiaľ zablokované bez elevácie politiky *Lock pages in memory*).

**Čo reálne dokáže Windows API urýchliť (a čo NIE):**
1. **Čo funguje legálne a fyzikálne (`~0–5 %` stabilizácia skóre podľa východiskového stavu OS):**
   - `SetProcessInformation(..., ProcessPowerThrottling, StateMask=0)` vypne **EcoQoS** (`PROCESS_POWER_THROTTLING_EXECUTION_SPEED`), takže Windows neodsunie vlákna na úsporné jadrá ani nepriškrtí turbo takt.
   - `SetPriorityClass(HIGH_PRIORITY_CLASS)` + MMCSS (`AvSetMmThreadCharacteristicsW` už existuje v [`windows_timer_subsystem.py`](../../krystal_kernel/windows_timer_subsystem.py)) zníži preemption jitter počas merania.
   - `NtSetTimerResolution` (`0.5 ms` vs `1.0 ms` vs `15.625 ms`) zníži oneskorenie prebudenia vlákien pri bariérach.
   - `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` zabráni prechodu do spánku / core-parkingu.
2. **Epistemická pravda ku Geekbenchu (Falsifier!):**
   - Externá binárka ako `geekbench6.exe` si spravuje svoj vlastný haldový alokátor (`HeapAlloc`/interný C++ allocator), takže zmena alokátora (`mimalloc`, `MEM_LARGE_PAGES`) **v našom Python/Rust procese nezrýchli cudzí proces Geekbenchu**.
   - Jediný čestný spôsob, ako cez Windows API pomôcť aj externému benchmarku, je **systémová hygiena OS**: udržať plánovač na `High performance`, odstrihnúť EcoQoS throttling, uvoľniť zbytočnú pamäť v pozadí (znížiť tlak na Standby/Pagefile), zabrániť tepelnému throttlingu pod `75 °C` a nepoužívať žiadne falšovanie časovačov (`QPC`/TSC spoofing je neprípustný).
   - Naopak, pre **vlastné Krystal Stack benchmarky a enginy** prináša kombinácia zero-copy zbernice, BLAS vektorizácie a veľkých stránok dramatické skoky (pozri nižšie).

---

## 6. Namerané špičkové výkonnostné aktíva (`LOCAL-MEASURED`, `n = 25`)

Všetky merania prebehli v [`platform_peak_assets.py`](../../projects/last_tribe_vulkan_hybrid_showcase/platform_peak_assets.py) nad reálnym hardvérom (`8` logických CPU, `23.7 GB` RAM / `8.4 GB` voľných):

| ID Aktíva | Cieľová dátová platforma | Naivný baseline (medián) | Peak Asset (medián) | Namarené zrýchlenie / výsledok |
|---|---|---|---|---|
| `ASSET_01_ZERO_COPY_128B_PACKER` | C-ABI / Rust SPSC Shared Memory (`1024 × 128B`) | `4.1453 ms` (`p95: 4.5822 ms`, `stdev: 0.3321`) | **`0.3678 ms`** (`p95: 0.5288 ms`, `stdev: 0.0949`) | **`11.27×`** rýchlejšie |
| `ASSET_02_BATCHED_BLAS_TENSOR` | Python NumPy BLAS / Decision Tensor (`1024 × 64`) | `6.2508 ms` (`p95: 7.0536 ms`, `stdev: 0.4489`) | **`0.0201 ms`** (`p95: 0.0209 ms`, `stdev: 0.001`) | **`310.99×`** rýchlejšie |
| `ASSET_03_INSTANCED_F32_SLAB` | WebGL2 `InstancedMesh` / Godot 4 `MultiMesh` (`1024` dlaždíc = `65536 B`) | `0.5606 ms` (`p95: 0.6963 ms`, `stdev: 0.1157`) | **`0.0068 ms`** (`p95: 0.0068 ms`, `stdev: 0.0001`) | **`82.44×`** rýchlejšie |
| `ASSET_04_Z3_FORMAL_BOUND_PROVER` | Z3 SMT Formálna brána (`UMA < 0.78`, `VITAL_MAX_HP == 6`) | — | **`sat`** | **`7`** súbežných heuristík (`UMA = 0.70 < 0.78`) |
| `ASSET_05_OPENVINO_RUNTIME_PROBE` | Intel OpenVINO Runtime `2026.4` (`[64, 22]`) | — | **`0.0436 ms`** (`p95: 0.0768 ms`, `stdev: 0.03`) | Zariadenia: `['CPU', 'GPU']`, aktívne `CPU`, `npu_present_on_host: false` |

---

## 7. Čo všetko vieme robiť s existujúcimi endpointmi a ako cez dáta sťahovať našu metodiku („Methodics over Data“)

Hub v [`krystal_web_hub/server.py`](../../krystal_web_hub/server.py) a izolovaný router [`hub_router.py`](../../projects/last_tribe_vulkan_hybrid_showcase/hub_router.py) neposkytujú iba statické HTML stránky, ale **strojovo čitateľnú riadiacu a epistemickú zbernicu**:

### 7.1 Mapa endpointov podľa účelu
1. **Strojová zmluva & schémy (`Discovery`):**
   - `GET /api/openapi.json` (alebo `/openapi.json`) — kompletná OpenAPI 3.1.0 špecifikácia ([`openapi_spec.py`](../../krystal_kernel/openapi_spec.py)).
   - `GET /ontology` / `/api/llm/context` / `/llm.md` — kontextová ontológia a zmluvné hranice pre agentov.
   - `GET /api/mcp/tools` a stream `GET /api/mcp/sse` — živý zoznam MCP nástrojov a udalostí v reálnom čase.
2. **Epistemická metodika & kalibrácia cez dáta (`Methodics-over-Data`):**
   - `GET /api/cortex/tier-verification-matrix` — porovnáva `T0 (DIRECTSIM_REFERENCE)` proti `T1 (CPU_AVX512_VNNI)` a `T2 (IRIS_XE_VULKAN_DP4A)` vrátane MAE chyby a fyzickej dostupnosti `T3 (NPU)` (`PHYSICALLY_UNAVAILABLE`).
   - `GET /api/cortex/calibration/metrics` & `GET /api/cortex/calibration/distributions` — empirické ECE, regret a distribúcie podľa tried záťaže.
   - `GET /api/cortex/integrity` a `POST /api/cortex/prioritize` — rozhodovanie Cortexu a priame volanie Win32 prioritizácie (`SetPriorityClass`, `SetProcessAffinityMask`).
3. **Hardvérová telemetria, UMA a špičkové aktíva (`Performance Telemetry & Config`):**
   - `GET /api/hw-monitor/allocation` a `/api/hw-monitor/categories` — živé rozloženie pamäte a kategórií záťaže.
   - `GET /api/showcase/semaphore_and_uma_scaler`, `GET /api/showcase/render_pipeline`, `GET /api/showcase/uma_connector`, `GET /api/showcase/telemetry_track` — stráženie `UMA < 0.78` a `VITAL_MAX_HP == 6` (`HTTP 400 ContractViolation, delta_s: 0` pri porušení!).
   - **Nové konfiguračné a benchmarkové endpointy:** `GET/POST /api/showcase/peak_assets` (spustí/vráti `ASSET_01..05` + Win32 sondu) a `GET/POST /api/showcase/system_tuner` (servuje používateľské UI a validuje/exportuje konfiguráciu cez `ArtifactGate`).

### 7.2 Praktický vzor: Sťahovanie a overovanie metodiky cez dáta (Python)
Každý klient, CI skript alebo dashboard si vie vytiahnuť metodiku ako štruktúrovaný 6-článkový reťazec (`CLAIM -> EVIDENCE -> AUTHORITY -> INVARIANT -> FALSIFIER -> VERDICT`) priamo z endpointov:

```python
import json, urllib.request

BASE = "http://localhost:8080"

def fetch_json(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))

matrix = fetch_json("/api/cortex/tier-verification-matrix")
calib  = fetch_json("/api/cortex/calibration/metrics")
peaks  = fetch_json("/api/showcase/peak_assets")

verdict_packet = {
    "claim": "Tier T1/T2 preserves invariant VITAL_MAX_HP == 6 with bounded MAE vs T0",
    "authority": "krystal_web_hub + Z3 Formal Gate",
    "invariant": {"vital_max_hp": peaks["vital_max_hp"], "uma_ceiling": 0.78},
    "evidence": {
        "t1_mae": matrix["T0_vs_T1"]["mean_absolute_error"],
        "t1_verified": matrix["T0_vs_T1"]["verified"],
        "openvino_devices": peaks["assets"][4]["available_devices"],
        "calib_metrics": calib["calibration_metrics"],
    },
    "falsifier": "T0_vs_T1.verified == False OR vital_max_hp != 6",
}
```
Presne takýmto spôsobom dokážeme automatizovane porovnávať konfigurácie pred zmenou a po nej (A/B regresná brána) bez manuálneho klikania alebo dohadov.

---

## 8. Nové teórie pre budúci blueprint integrácií (`[THEORY / PATTERN_CANDIDATE]`)

Pre ďalšiu evolúciu architektúry nad rámec súčasných modulov (v stave hypotéz čakajúcich na CDT test) identifikujeme 5 formálnych teoretických pilierov pre kyber-fyzikálnu integráciu:

1. **Categorical Systems Theory & Bidirekčné šošovky (Lenses / Wiring Diagrams):** Modeluje subsystémy (`Kernel`, `OpenVINO`, `WebGL2`, `Rust Bot`) ako funktorálne operácie na káblových diagramoch (*wiring diagrams*), kde dopredný prechod šíri stav $S_t \to O_t$ a spätný prechod šíri validované delty/chyby bez tichej zmeny autority ($\neg \text{Valid} \implies \Delta S = 0$).
2. **Algebraic Effects & Effect Handlers pre telemetriu a I/O:** Striktne oddeľuje *čo* chce výpočet vykonať (`ReadClock`, `AllocateSlab`, `EmitFrame`) od *ako* sa efekt interpretuje na konkrétnom OS (Win32 `CallNtPowerInformation` + `VirtualAlloc` vs. Ubuntu VirtOS `mmap` + `io_uring`).
3. **Linear Regions & Piecewise-Affine Hybrid Envelopes:** Rozdelenie spojitej fyzikálnej dynamiky (teplota $\to 75\,^\circ\text{C}$, UMA zaťaženie $\to 0.78$, boost frekvencie MHz) na polyedrické lineárne regióny, ktoré sú rozhodnuteľné v Z3 a lineárnej optimalizácii namiesto nekontrolovaného nelineárneho driftu.
4. **Kahn Process Networks (KPN) & Min-Plus Network Calculus:** Matematické horné ohraničenie najhoršej latencie frontov ($D_{\max}$ a backlog $B_{\max}$) medzi producentom `128B` rámcov a OpenVINO/Vulkan konzumentom cez servisné a príchodové krivky (*arrival / service curves*).
5. **Linear / Region Ownership & Landauer-Horowitz Co-Scheduling:** Statické spriahnutie doživotia alokačných regiónov s termodynamickým rozpočtom (minimalizácia presunov bajtov mimo `L1/L2` z `1–2 nJ` DRAM prístupov na ~`25 pJ` cache zásahy).

---

## 9. Katalóg vytvorených a upravených funkcií a endpointov (`VERIFIED`)

- [`projects/last_tribe_vulkan_hybrid_showcase/platform_peak_assets.py`](../../projects/last_tribe_vulkan_hybrid_showcase/platform_peak_assets.py):
  - `run_asset_01_ipc_packer_benchmark`
  - `run_asset_02_blas_tensor_benchmark`
  - `build_packed_instanced_float32_slab`
  - `prove_max_safe_heuristic_count_z3`
  - `benchmark_openvino_native_tensor_graph`
  - `run_all_platform_peak_assets`
- [`projects/last_tribe_vulkan_hybrid_showcase/openvino_telemetry_graphql_layer.py`](../../projects/last_tribe_vulkan_hybrid_showcase/openvino_telemetry_graphql_layer.py):
  - `fetch_per_clock_mhz_telemetry` (per-core `CallNtPowerInformation(11)`)
  - `fetch_win32_process_tuning_probe` (`NtQueryTimerResolution`, `GetLargePageMinimum`, `GetPriorityClass`, `GetProcessAffinityMask`)
  - `fetch_thermal_zone_telemetry` (`Win32_PerfFormattedData_Counters_ThermalZoneInformation`)
  - `validate_and_export_tuner_config` (`VITAL_MAX_HP == 6`, `UMA < 0.78`, `temp <= 75.0 °C`)
  - `run_openvino_governed_control_step` (OpenVINO `CPU`/`GPU` riadenie nad `128B` a `Float32` dátovými štruktúrami)
  - `build_integrated_structural_bridge` a `list_scene_preset_bindings` (mapovanie na `ALL_PRESETS` z `krystal_kernel/scene_constructor_presets.py`)
  - `execute_graphql_preset_operation` (GraphQL Query/Mutation vrátane `presets`, `telemetry`, `methodics`, `sceneBindings`, `applyPreset`)
- [`projects/last_tribe_vulkan_hybrid_showcase/hub_router.py`](../../projects/last_tribe_vulkan_hybrid_showcase/hub_router.py):
  - Rozšírený `handle_showcase_request` o `/api/showcase/system_tuner`, `/api/showcase/peak_assets` a `/api/showcase/graphql`
- [`projects/last_tribe_vulkan_hybrid_showcase/web/krystal_system_tuner_ui.html`](../../projects/last_tribe_vulkan_hybrid_showcase/web/krystal_system_tuner_ui.html):
  - Používateľské GUI s posuvníkmi, presetmi, živým zobrazením jadier MHz, teploty, GraphQL konzolou a exportom `.json`/`.env` (`syncForm`, `applyNamedPreset`, `validateWithBackend`, `runGraphqlBox`, `triggerInvalidVetoTest`).
- [`tests/test_platform_peak_assets.py`](../../tests/test_platform_peak_assets.py):
  - `7` testov (`test_zero_bare_asserts_in_platform_peak_assets`, `test_zero_copy_128b_and_blas_peak_assets_outperform_naive_baselines`, `test_z3_formal_prover_and_live_openvino_tensor_graph`, `test_zero_bare_asserts_in_openvino_graphql_layer`, `test_per_clock_mhz_win32_probe_and_openvino_control_step`, `test_graphql_presets_scene_bindings_and_invariant_veto`, `test_showcase_tuner_ui_and_graphql_routes`) — **všetkých 7 prešlo (`7 passed in 9.03s`)**.

