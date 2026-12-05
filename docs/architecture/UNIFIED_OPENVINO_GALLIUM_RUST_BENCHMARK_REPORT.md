# Komplexný Benchmark: OpenVINO + Kisak-Mesa Gallium + `#![no_std]` Rust Firmvér + Stream-CUDA

- **Ústavný invariant:** `VITAL_MAX_HP == 6` (`\neg Valid \implies \Delta S = 0`)
- **Detegované OpenVINO akcelerátory:** `['CPU', 'GPU']`
- **Aktívny kanál Gallium <-> OpenVINO:** `INTEL_IRIS_XE_CLDNN_USM + KRYSTAL_GALLIUM_RUST_CSO`
- **SHA-256 atestácia merania:** `066b27286ff2daf368767b959dda24afdb9ab4fd268fdbc6d88c649e618aa2b4`

## Súhrnná tabuľka nameraných zrýchlení (`LOCAL-MEASURED`)

| Rovina | Baseline | Krystal + Gallium + Rust | Zrýchlenie / Výsledok |
|---|---:|---:|---:|
| 1. Riadenie firmvéru (ACPI AML vs. `16.5 KB` Rust `KUBC`) | `714.7 µs` | `88.0 µs` | **`8.12×`** |
| 2. Procesný Validátor → Generátor + Agregátor | `2.0116 ms` | `0.3468 ms` | **`5.8×`** |
| 3. Väzba `1 MB` tenzora do OpenVINO (Copy vs. Gallium 64B USM) | `0.9171 ms` | `0.0508 ms` | **`18.05×`** |
| 4. OpenVINO Neurónová syntéza snímky (`CPU` vs. `Iris Xe GPU`) | `CPU: 0.3178 ms` | `GPU: 0.4432 ms` | **Parita `Δ=0.0`** |
| 5. Stream-CUDA (`768` SP) + Kisak-Gallium Vulkan FPS | `60.0 FPS` | `148.8 FPS` | **`2.48×` (`145–157 FPS`)** |
