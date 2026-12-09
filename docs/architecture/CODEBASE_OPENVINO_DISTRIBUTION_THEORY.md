# Cohesive Sheaf Distribution Theory (CSDT): Požiadavky kódovej bázy a cieľové riešenie OpenVINO / Multi-Platform distribúcie

**Dátum:** `2026-12-08`  
**Implementovaný overovač:** [`fetch_codebase_distribution_requirements`](../../projects/last_tribe_vulkan_hybrid_showcase/openvino_telemetry_graphql_layer.py) & `evaluate_distribution_sheaf_theory` (endpoint `/api/showcase/distribution_theory` a GraphQL pole `distributionTheory`).

---

## 1. Teoretický model: Cohesive Sheaf Distribution Theory (CSDT)

Každú distribúciu Krystal Stacku — od historických balíkov (`dist/`, `legacy_docs/`) až po súčasné OpenVINO `2026.4.1` a WSL2 runtime — modelujeme ako **zväzok (*presheaf*) nad bázovým grafom 4 vlákien (*fibers*)** pod ústavnými reštrikciami `KSPP v1` (`VITAL_MAX_HP == 6`, `FRAME_SIZE_BYTES == 128`, `UMA < 0.78`, `T < 75.0 °C`):

1. **`F1_WIN32_PYTHON_OPENVINO`:** Windows Python `.venv` (`openvino==2026.4.1`, `openvino_c.dll`, frontendy pre `ONNX`/`GGUF`/`PyTorch`/`TensorFlow`/`JAX`, zariadenia `['CPU', 'GPU']`).
2. **`F2_RUST_CORE_VINO`:** Rust workspace (`krystal-vino/core/Cargo.toml`, `epistemic_runtime`, `rust-bot`).
3. **`F3_LINUX_DIST_BUNDLES`:** Balíky v `dist/` (`gamesa-cortex-v2_0.1.0_all.deb`, `Krystal-Sovereign-Cyber60s-x86_64.AppImage`, `ubuntu_appimage`, `taxonomy_hybrid_runtime`).
4. **`F4_WSL2_C11_COMPILER_BRIDGE`:** Lokálne WSL2 Ubuntu (`gcc 15.2.0`), schopné natívne kompilovať C11 ELF a overovať `_Static_assert(sizeof == 128)`.

**Axióma zlepenia (Gluing Axiom):** Globálna distribúcia je konzistentná (*Global Section Exists*) **len vtedy**, ak všetky 4 vlákna súhlasia na hraniciach reštrikcie (identická veľkosť IPC rámca, deklarované závislosti pokrývajú skutočné importy a každý artefakt nesie kryptografický HMAC/SHA-256 podpis). Každý nesúlad medzi manifestmi vytvára tzv. Čechovu $H^1$ obštrukciu (`OBSTRUCTION_DETECTED`).

---

## 2. Fetched Požiadavky a reálne obštrukcie zistené v kódovej báze

Prímym zberom zo živých súborov (`pyproject.toml`, `krystal-vino/core/Cargo.toml`, `constants.py`, `dist/`, `legacy_docs/`, `openvino.libs`) boli automaticky identifikované 3 konkrétne obštrukcie:
1. **`OBSTRUCTION_IPC_FRAME_DRIFT` (`HIGH`):** `pyproject.toml` uvádza v opise `192B Zero-Copy IPC`, pričom `krystal_kernel/constants.py` ústavne vynucuje `FRAME_SIZE_BYTES == 128` (a rovnako `128B` C11 ABI vo WSL2).
2. **`OBSTRUCTION_UNDECLARED_OPENVINO_DEP` (`MEDIUM`):** `pyproject.toml` nemá `openvino` v `[project].dependencies` (ani ako `[project.optional-dependencies]`), hoci jadrové moduly importujú `openvino==2026.4.1`.
3. **`OBSTRUCTION_RUST_VINO_STUBBED` (`MEDIUM`):** `krystal-vino/core/Cargo.toml` má zakomentované `# openvino = "0.4"`, kým `.venv` už fyzicky dodáva natívnu C-ABI knižnicu `openvino_c.dll`.

---

## 3. Očakávané riešenie (Target Distribution Blueprint)

- **Zjednotenie kontraktov (`128B` ako jediná pravda):** Upraviť metadáta `pyproject.toml` na `128B` a pridať deklarovanú skupinu `inference` (`openvino>=2026.4`, voliteľne `nncf`).
- **Jednotná OpenVINO C-ABI zbernica (`openvino_c`):** Využiť prítomné `openvino_c.dll` (Win32) a `libopenvino_c.so` (WSL2 / Ubuntu AppImage / `.deb`) ako spoločný FFI mostík pre Rust `krystal-vino` aj WSL2 C11 binárky — namiesto duplicitného balenia modelov.
- **Kryptografický manifest distribúcie (P9):** Generovať z `/api/showcase/distribution_theory` strojový zoznam (`requirements_snapshot`, `distribution_fibers`, `cech_h1_obstruction_count`), ktorým CI brána overí, že `.deb`, `AppImage`, Windows `.venv` aj WSL2 nesú rovnaký `128B` ABI kontrakt pred vydaním každého releasu.
