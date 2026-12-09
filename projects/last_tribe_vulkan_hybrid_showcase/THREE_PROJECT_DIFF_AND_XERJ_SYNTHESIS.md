# 3-Way Diff Research (`Krystal-Stack` × `last_tribe` × `dusan-game`) + `xerj.org` & `X.Org DRI3` Syntéza

**Dátum:** `2026-11-29`  
**Epistemický štandard:** Striktne oddeľujeme aktuálne integrovaný kód v repozitári (`CODE-PRESENT / TEST-VERIFIED`) od novo odvodených modelových syntéz (`PATTERN_CANDIDATE`).

---

## 1. Diferenčná Matica Troch Projektov (Čo je Aktuálne Integrované)

| Dimenzia | **1. `Krystal-Stack` (`krystal_kernel`)** *(Aktuálne integrované)* | **2. `last_tribe` (`projects/last_tribe_vulkan_hybrid_showcase`)** *(Aktuálne integrované)* | **3. `dusan-game` Bridge (`dusan_game_vulkan_power_tensor_bridge.py` & Babylon JS)** |
| :--- | :--- | :--- | :--- |
| **Ústavné invarianty** | `VITAL_MAX_HP == 6`, `UMA < 0.78`, zero bare `assert` | Plne zdedené + vynucované HTTP 400 Veto (`ΔS = 0`) | `VITAL_MAX_HP == 6`, navyše **Ohmov strop `I = V / R <= 8.0 A`** |
| **Tensor & Pamäť** | `slovak_llm_adapter.py` (OpenVINO `opset13`, SHA-256 váhy), `double_time_coefficient_emulator.py` (`999 -> 39` tok AST) | `KMTTM-16D` (`38.4 KB L1d`), `ActionKnowledgeBase` (`63 -> 84` hexov) | `AlgebraicActionTensor3D` $T_{i,j,k}$ + `24B KMB1` + **`192B` (`64B WNTC + 128B KPKT`)** |
| **Grafika & Prezentácia** | `cartesian_hex_hsl_grid.py` (`0x10..0x60` HSL), `intel_vulkan_concurrent_process_sorter.py` (`2.31 ms` Vulkan) | **Natívny WebGL2 GLSL ES 3.00** (`krystal_stack_webgl2_arena.html`) + 5 shader presetov + Material Node Editor + Godot 4 `.gd/.tscn` | Babylon.js `ConnectionEngine` (`initial_map`, `state_resolved`, `instruction_compiling`) + `PL1/PL2` Watt budget |
| **Herná logika & AI** | `goniometric_proposer_kernel.py` (balistika $\sin(2\theta)=gR/v^2$), `audiovisual_graph_diagnostics.py` | `TacticalEnemyDirector` (férová AI), `derived_game_pattern_io_modules.py`, Mulligan, Vlajka `3+1`, `2×3 ↔ 63-Hex` | `OhmGridEvaluator` a `AethericDiceEngine` (pôvodne oddelené v TS vrstve `dusan-game`) |

---

## 2. Koncepty z `xerj.org` a `X.Org / DRI3` + 3 Unikátne Modelové Feature (`PATTERN_CANDIDATE`)

Na základe preskúmania `xerj.org` *(Rust jedno-binárny hybridný vyhľadávací engine s `tree-sitter` AST indexom a MCP serverom pre deterministický prístup bez halucinácií)* a `X.Org / DRI3` *(Direct Rendering Infrastructure 3 + Vulkan presentation surface synchronizácia na VBlank hranici)* sme v [`xerj_dusan_krystal_synthesis.py`](projects/last_tribe_vulkan_hybrid_showcase/xerj_dusan_krystal_synthesis.py) implementovali 3 syntetické modelové feature (`/api/showcase/synthesis_diff`):

### Feature 1 (`PATTERN_CANDIDATE`): `XerjAstZeroTokenTurnCompiler`
* **6-zložková evidencia:** ⟨*Kompilácia herného ťahu do deterministického AST dotazu (`11` symbolických jednotiek, SHA-256 odtlačok) bez pálivých LLM RAG tokenov* | *`xerj.org` AST + `Krystal Query-1` + `dusan-game` Ohm* | *Hot-loop herného ťahu* | *`CODE-PRESENT / UNIT-TESTED` (`PATTERN_CANDIDATE`)* | *Platí pre validné karty s $I \le 8.0\,\text{A}$* | *Závisí od `CRITICAL_CURRENT_THRESHOLD_AMPS`*⟩.

### Feature 2 (`PATTERN_CANDIDATE`): `OhmHyperTransportRing192B`
* **6-zložková evidencia:** ⟨*Binárne zabalenie hráčovho HP, `UMA`, Ohmovho prúdu `I` a súradníc `(q, r)` do fixného `192B` (`64B WNTC + 128B KPKT + CRC32`) paketu* | *`dusan-game` + `Krystal HyperTransport` + `last_tribe`* | *Medziprocesová IPC zbernica* | *`CODE-PRESENT / UNIT-TESTED` (`PATTERN_CANDIDATE`)* | *Blokuje zápis pri `HP > 6`, `UMA >= 0.78` alebo `I > 8.0A`* | *Endian-konzistentná `struct.pack` štruktúra*⟩.

### Feature 3 (`PATTERN_CANDIDATE`): `VBlankShadowDeterministicMatcher`
* **6-zložková evidencia:** ⟨*Dynamické prideľovanie výpočtového okna pre AI a kompiláciu výhradne do VBlank tieňa po odpočítaní `render_pass_ms` (napr. `8.333 - 2.31 = 6.023 ms @ 120 Hz`)* | *`X.Org DRI3` + `Krystal Chronometric Shadow` + `last_tribe`* | *Plánovanie pozadia pri 60/120 Hz* | *`CODE-PRESENT / UNIT-TESTED` (`PATTERN_CANDIDATE`)* | *Pri `UMA >= 0.78` okamžite zhodí kredity (`shadow = 0.0 ms`, `ΔS = 0`)* | *Počíta sa z cieľového `refresh_hz`*⟩.
