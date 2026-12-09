# External Partner Quickstart & Framework Adoption Playbook

**Goal:** Enable external developers, AI engine authors, and systems partners to run, benchmark, and integrate the pure **Apache-2.0 Krystal Stack Tensor & Hardware-Lane Core** in under 5 minutes—completely decoupled from domain-specific showcases (energy grid simulations or *The Last Tribe* game showcase).

---

## 1. 5-Minute Runnable Quickstart (Zero Domain Coupling)

After cloning the repository and activating the Python environment (`.venv`), run the standalone tensor-weight pipeline and process sorter directly:

```python
from krystal_kernel.slovak_llm_adapter import SlovakLLMAdapter, ModelSpec, InferenceRequest
from krystal_kernel.intel_vulkan_concurrent_process_sorter import (
    ConcurrentIntelVulkanProcessSorter,
    HardwareProcessTask,
)

# 1. Initialize deterministic OpenVINO / NumPy tensor-weight adapter
spec = ModelSpec(model_id="krystal/quickstart-2b", parameter_count_b=2.0, quantization="Q4_K_M", target_device="CPU")
adapter = SlovakLLMAdapter(model_spec=spec)
fits, avail_mb, req_mb = adapter.check_memory_headroom()

# 2. Execute single pass with SHA-256 weight provenance & phase timings
resp = adapter.execute_inference(InferenceRequest(prompt="Overenie pipeline", max_new_tokens=16, target_device="CPU"))
print(f"Fingerprint: {resp.weight_fingerprint} | Device: {resp.actual_device} | TTFT: {resp.ttft_us} us | Headroom OK: {fits}")

# 3. Route heterogeneous compute lanes respecting UMA < 0.78 & VITAL_MAX_HP == 6
sorter = ConcurrentIntelVulkanProcessSorter()
dispatch = sorter.sort_and_assign_lanes(
    [
        HardwareProcessTask("t1_cpu", "AST_CONTROL", 4096, 1200, "CPU_AVX512"),
        HardwareProcessTask("t2_npu", "INFERENCE_INT8", 32768, 3200, "NPU_OPENVINO"),
        HardwareProcessTask("t3_vk", "RENDER_PASS", 98304, 5200, "VULKAN_POWER_PROFILE"),
    ],
    uma_utilization=0.36,
    scanout_active=False,
    npu_available=True,
)
print(f"Lane Sort: {dispatch['sort_execution_us']} us | Digest: {dispatch['schedule_receipt_digest']}")
```

---

## 2. Clean Separation: Core Runtime vs. Domain Showcases

To eliminate confusion for external adopters, use this boundary map when evaluating or packaging Krystal Stack:

| Layer | Paths | License & Target Adopter |
| :--- | :--- | :--- |
| **Pure Tensor & Dispatch Core** | [`krystal_kernel/slovak_llm_adapter.py`](../../krystal_kernel/slovak_llm_adapter.py), [`krystal_kernel/intel_vulkan_concurrent_process_sorter.py`](../../krystal_kernel/intel_vulkan_concurrent_process_sorter.py), [`krystal_kernel/constants.py`](../../krystal_kernel/constants.py) | **Apache-2.0** — ML infra, OpenVINO/Vulkan runtimes, agent tools (e.g., XERJ). |
| **Neurosymbolic Query & AST** | [`krystal_kernel/krystal_query1_neurosymbolic_engine.py`](../../krystal_kernel/krystal_query1_neurosymbolic_engine.py), [`krystal_kernel/double_time_coefficient_emulator.py`](../../krystal_kernel/double_time_coefficient_emulator.py) | **Apache-2.0** — Deterministic prompt-to-program & conflict tracking. |
| **Hardware Presets & Schemas** | [`configs/openvino_multithreading_presets.yaml`](../../configs/openvino_multithreading_presets.yaml), [`docs/architecture/XERJ_TENSOR_WEIGHTS_AND_PIPELINE_INTEGRATION.md`](XERJ_TENSOR_WEIGHTS_AND_PIPELINE_INTEGRATION.md) | **Apache-2.0** — Reproducible OpenVINO `OV_MT_01..05` configs. |
| **Domain Showcases (Isolated)** | [`projects/last_tribe_vulkan_hybrid_showcase/`](../../projects/last_tribe_vulkan_hybrid_showcase/), `demo_*_simulation.py` | Isolated application examples (game AR/PvP PoC, grid/VPP twins). |
| **Proprietary Commercial Extensions** | Specified explicitly in root [`README.md`](../../README.md) (*Intel Adrenalin Panel + Krystal CMS*, `16 KB mmap` MMIO Kernel, Arbitration) | Commercial / owner-approved partner license. |

---

## 3. Playbook for Replicating Future Partner Collaborations

Based on what attracted the XERJ reference integration while resolving the remaining GitHub adoption friction:

1. **Lead with One Reproducible Command & One Metric:** Put the 10-line adapter/sorter quickstart and pytest verification command at the top of `README.md` before deep domain architecture.
2. **Unambiguous Apache-2.0 Core Guarantee:** Ensure external engineers know immediately that evaluating, cloning, and embedding the core runtime (`krystal_kernel/` tensor + sorter modules) requires **zero prior permission** under `Apache-2.0`, while keeping proprietary extensions cleanly separated.
3. **Neutral Runtime Aliasing & Real Weights Support:** Expose an import alias or thin wrapper for real OpenVINO IR (`.xml`/`.bin`) / ONNX models alongside the deterministic synthetic test weights in `SlovakLLMAdapter`.
4. **Keep Root & Default Branch Clean:** Keep build caches (`target/`), logs (`*.log`), and scratch databases out of tracked Git history (as enforced on `benchmark-pod/krystal-kmttm-pvp-port`).
5. **Distill Case-Study Proof Cards:** Document every partner integration with (a) exact files used, (b) reproducible local test commands, and (c) explicit separation between `[LOCAL-MEASURED]` and `[UNKNOWN]` downstream metrics.
