# Stock Baseline Solutions vs. Krystal Stack Platform — Measured Benchmark Differences

> **Constitutional Invariant:** `VITAL_MAX_HP == 6` | **Hardware Scope:** `4C/8T`, OpenVINO `['CPU', 'GPU']` | **Evidence Level:** `LOCAL_MEASURED`

## 1. Head-to-Head Measured Difference Table (`BM_01..BM_08`)

| ID | Subsystem Domain | Stock Median (`P95`) | Krystal Median (`P95`) | Exact Difference (`Krystal - Stock`) | Gain / Ratio | Winner |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `BM_01_OPENVINO_ZERO_COPY_4T_INFER` | OpenVINO Inference & Memory Handoff (`[64x512] -> [64x256]`) | `0.2917 ms` (`0.8203`) | **`0.2177 ms`** (`0.2718`) | `-0.074 ms` (`+25.37%`) | **`1.34x`** | `KRYSTAL_PLATFORM` |
| `BM_02_IEEE754_SUBNORMAL_BOUNDARY_GUARD` | x86-64 FPU / SIMD Underflow & Decay Resilience (`N = 16,384`) | `126.4 us` (`155.1`) | **`9.3 us`** (`12.3`) | `-117.1 us` (`+92.64%`) | **`13.59x`** | `KRYSTAL_PLATFORM` |
| `BM_03_FREIVALDS_AUDIT_VS_FULL_RECOMPUTE` | Epistemic Tensor Result Verification (`256 x 256` GEMM Audit) | `554.9 us` (`28912.5`) | **`171.25 us`** (`373.1`) | `-383.65 us` (`+69.14%`) | **`3.24x`** | `KRYSTAL_PLATFORM` |
| `BM_04_IPC_JSON_VS_192B_HYPERTRANSPORT` | Cross-Boundary IPC Serialization & Cryptographic Attestation | `22596.4844 ns/frame` (`29532.0312`) | **`3851.1719 ns/frame`** (`4559.7656`) | `-18745.3125 ns/frame` (`+82.96%`) | **`5.87x`** | `KRYSTAL_PLATFORM` |
| `BM_05_KERNEL_ALLOCATOR_HEAP_VS_BITMAP64_SLAB` | Kernel Resource Slot Allocation & Bitwise Authority Gate (`64` Slots) | `2017.334 ns/op` (`2248.2422`) | **`808.8867 ns/op`** (`981.1523`) | `-1208.4473 ns/op` (`+59.9%`) | **`2.49x`** | `KRYSTAL_PLATFORM` |
| `BM_06_DYNAMIC_4T_LOGGING_MUTEX_VS_SHARDED_SPSC` | 4-Thread Concurrent Telemetry & AI-Chip Connection Logging (`2,048` Events) | `13.4265 ms` (`17.0733`) | **`3.0819 ms`** (`6.016`) | `-10.3446 ms` (`+77.05%`) | **`4.36x`** | `KRYSTAL_PLATFORM` |
| `BM_07_XERJ_AST_FASTPATH_VS_STOCK_RAG_ENVELOPE` | Agent Command Compilation & Token Footprint (Local Envelope + Parse) | `25.2 us` (`73.0`) | **`104.6 us`** (`239.8`) | `+79.4 us` (`-315.08%`) | **`0.24x`** | `STOCK_SOLUTION` |
| `BM_08_HYPERVISOR_JITTER_THRASH_TRANSITIONS` | 64-Frame Noisy OS Telemetry Stability (8 Isolated 1-Tick `0.82` Jitter Spikes) | `16.0 mode_flips` (`16.0`) | **`2.0 mode_flips`** (`2.0`) | `-14.0 mode_flips` (`+87.5%`) | **`8.0x`** | `KRYSTAL_PLATFORM` |

## 2. Summary & Epistemic Interpretation
- **Benchmarks Won by Krystal Platform:** **`7 / 8`** (Stock wins on pure unvalidated string dump if excluding LLM call wait: `1`).
- **Geometric Mean Efficiency Ratio Across All 8 Domains:** **`3.04x`**.
- **Machine-Readable Artifacts Written:**
  - `reports/stock_vs_krystal_benchmark_diff.json`
  - `reports/stock_vs_krystal_benchmark_diff.csv`
