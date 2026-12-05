# XERJ & Tensor-Weight Pipeline Integration (`krystal_kernel/slovak_llm_adapter.py`)

**Scope:** Standalone Engineering Reference for the OpenVINO Tensor-Weight Substrate, Cryptographic Provenance, Dual-Device Compilation (`CPU`/`GPU`), OS Memory Headroom Guards, and Microsecond Phase Telemetry.  
**License Boundary:** Core adapter module under **Apache-2.0** ([`LICENSE`](../../LICENSE)).  
**Constitutional Invariant:** `VITAL_MAX_HP == 6` ($\Delta S = 0$ on policy/license/headroom rejection).

---

## 1. Architectural Purpose & Why Partners Extract This Core

External system builders (including the documented reference selection for **Ivan Novikov / XERJ Corpus Hub** in [`README.md`](../../README.md)) focus on a specific ~800-line engineering layer inside [`krystal_kernel/slovak_llm_adapter.py`](../../krystal_kernel/slovak_llm_adapter.py) (currently **836 LOC**) because it solves four production problems cleanly without pulling in application-specific UI, grid simulation, or game logic:

1. **Cryptographic Tensor-Weight Fingerprinting:** Every compiled OpenVINO layer matrix `(W, b)` is folded into a deterministic SHA-256 `weight_fingerprint` before any inference runs.
2. **Zero-Reload Dual-Device Compilation (`no_model_reload = True`):** Compiles a single OpenVINO `opset13` graph across both `CPU` and `GPU` (Iris Xe) ahead of time, enabling single-request `GPU_PREFILL_CPU_DECODE` handoff without reloading weights.
3. **OS-Level Physical Memory & License Gates:** Queries physical host RAM directly via Win32 `GlobalMemoryStatusEx` / `psapi.GetProcessMemoryInfo` (or Linux `/proc/meminfo` + `/proc/self/statm`) and enforces an explicit `APPROVED_LICENSES` allowlist before tensor allocation.
4. **Phase-Resolved Nanosecond Telemetry:** Breaks every execution down into 7 observable microsecond buckets (`MODEL_LOAD`, `COMPILE`, `PREFILL`, `KV_HANDOFF`, `FIRST_TOKEN`, `DECODE_WARM`, `FINALIZE`).

> **Epistemic Boundary (`CODE-PRESENT` vs `UNKNOWN`):**  
> Everything below describing classes, tensor dimensions, and telemetry fields is directly verified in [`krystal_kernel/slovak_llm_adapter.py`](../../krystal_kernel/slovak_llm_adapter.py). Which exact downstream lines run inside external repositories (e.g., `github.com/xerj-org/xerj`) is not present in this local checkout and remains `[UNKNOWN]` locally unless externally audited.

---

## 2. End-to-End Execution Pipeline

```mermaid
flowchart LR
    REQ["InferenceRequest\n(prompt, strategy, vital_max_hp=6)"] --> LIC["1. License Gate\nAPPROVED_LICENSES"]
    LIC --> RAM["2. OS Headroom Guard\nGlobalMemoryStatusEx / /proc/meminfo"]
    RAM --> OV["3. OpenVINO Runtime\nopset13 MatMul+Add+ReLU\nSHA-256 weight_fingerprint"]
    OV --> PRE["4. PREFILL\n[-1, in_dim] Parallel Pass"]
    PRE --> KV{"Prefill != Decode?"}
    KV -- "GPU_PREFILL_CPU_DECODE" --> COPY["5. KV_HANDOFF\nUMA np.copy -> CPU AVX"]
    KV -- "Same Device" --> DEC["6. DECODE_WARM\nAutoregressive Loop"]
    COPY --> DEC
    DEC --> RESP["InferenceResponse\nTTFT_us · TPOT_us · RSS_MB · Tags"]
```

---

## 3. Code-Grounded Subsystems (`L1–L836`)

### 3.1 Tensor-Weight Construction & SHA-256 Provenance (`L208–L307`)
`_init_openvino_runtime()` scales layer dimensions from `ModelSpec.parameter_count_b` (`in_dim` $\in \{128, 256, 512\}$, `hidden_dim` $\in \{256, 512, 1024, 2048\}$, `num_layers` $\in \{2, 3, 4, 6\}$):
- Builds deterministic `float32` weight/bias tensors `(W, b)` seeded from `sha256(f"{model_id}:{p_b}:{q}")`.
- Updates a streaming SHA-256 digest over every raw `W.tobytes()` and `b.tobytes()`, storing `weight_fingerprint[:16]`.
- Compiles an OpenVINO `opset13` model with dynamic batch dimension `[-1, in_dim]` onto `CPU` and, if present in `core.available_devices`, `GPU`, followed by a **3-pass JIT warmup**.
- If OpenVINO is unavailable in a minimal CI environment, falls back deterministically to NumPy matrix multiplication with L2 norm stabilization (`norm > 1e-4`).

### 3.2 Memory Footprint, Quantization & Win32/Linux Telemetry (`L49–L59`, `L139–L166`, `L350–L459`)
- **`QUANTIZATION_BYTES_PER_PARAM`:** Maps `FP16` (`2.0 B`) down to `Q4_K_M` (`0.58 B`) and `Q2_K` (`0.36 B`).
- **`estimate_memory_footprint_mb()`:** `parameter_count_b * 1e9 * bytes_per_param + 512 MiB KV_Cache_Base`.
- **`check_memory_headroom()`:** Enforces `req_mb <= max(avail_mb * 0.90, avail_mb - 256.0)` so the OS retains at least 256 MiB headroom; raises `MemoryError` when `enforce_headroom=True`.
- **Win32 Structs (`ctypes`):** `MemoryStatusWin32` (`GlobalMemoryStatusEx`) and `ProcessMemoryCountersEx` (`GetProcessMemoryInfo`) collect physical available RAM and process RSS without external daemons.

### 3.3 Dispatch Strategies & Batched GPU Throughput (`L477–L836`)
`execute_inference()` and `execute_batched_inference()` expose four strategies:

| Strategy | Prefill Device | Decode Device | KV Handoff Cost | Target Use Case |
| :--- | :--- | :--- | :--- | :--- |
| `CPU_ONLY` | CPU | CPU | `0 µs` | Deterministic baseline / UMA-saturated fallback |
| `GPU_ONLY` | GPU (Iris Xe) | GPU (Iris Xe) | `0 µs` | Steady GPU execution when `GPU` is present |
| `GPU_PREFILL_CPU_DECODE` | GPU | CPU | Measured `handoff_duration_us` | Offload parallel prefill to iGPU, keep decode on CPU cache |
| `BATCHED_GPU` | GPU | GPU | `0 µs` | Concurrent multi-request tensor batch `[B, in_dim]` |

---

## 4. Companion Kernel & Ecosystem Modules

For partners embedding this substrate into broader runtimes or neurosymbolic search tools (such as `XERJ Query-1`):

| Component | Module Path | Engineering Role |
| :--- | :--- | :--- |
| **Concurrent HW Lane Sorter** | [`krystal_kernel/intel_vulkan_concurrent_process_sorter.py`](../../krystal_kernel/intel_vulkan_concurrent_process_sorter.py) | Routes tasks across `CPU_AVX512` (48 KB L1d), `NPU_OPENVINO` (shadow phase), `VULKAN_POWER_PROFILE`, `OPENCL_CLVK`, and `OPENGL_ZINK`. |
| **Query-1 AST Engine** | [`krystal_kernel/krystal_query1_neurosymbolic_engine.py`](../../krystal_kernel/krystal_query1_neurosymbolic_engine.py) | Deterministic prompt-to-program compilation (`OP_LOOKUP`, `OP_COMPARE`, `OP_COUNT_SET`) with `UNKNOWN` / `CONFLICT` verdicts. |
| **XERJ Pre-Filter Emulator** | [`krystal_kernel/double_time_coefficient_emulator.py`](../../krystal_kernel/double_time_coefficient_emulator.py) | Deterministic AST/token prefill compression (`ARCH_EL_01_XERJ_QUERY1_AST`). |
| **Krystal-UMA-CUDA (`ku*`)** | [`projects/trigonometric_hybrid_platform_framework/krystal_uma_cuda_vulkan_library.py`](../../projects/trigonometric_hybrid_platform_framework/krystal_uma_cuda_vulkan_library.py) | `kuMallocUMA` / `kuAdviseAndDefend` UMA boundary guard (`< 0.78`) and IEEE-754 subnormal guards. |
| **OpenVINO MT Presets** | [`configs/openvino_multithreading_presets.yaml`](../../configs/openvino_multithreading_presets.yaml) | Reusable `OV_MT_01..05` CPU/GPU/HETERO configuration profiles. |

---

## 5. Honest Architectural Gaps & Next Engineering Steps

1. **Synthetic Reference Weights vs. External IR/GGUF Loader (`L244–L261`):** Current `_init_openvino_runtime()` synthesizes deterministic `float32` tensors from `RandomState(seed)` so unit tests and CI stay dependency-free. Adding an optional `ov.Core().read_model(ir_xml_path)` / GGUF tensor loader while keeping the exact same `weight_fingerprint` + headroom contract is the highest-value next extension for external ML adopters.
2. **Module Naming Discovery:** Renaming or aliasing an entry export such as `KrystalTensorRuntime` alongside `SlovakLLMAdapter` improves discoverability for non-Slovak OpenVINO developers without breaking backward compatibility.
