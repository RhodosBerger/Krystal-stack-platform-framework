#!/usr/bin/env python3
"""Tests verifying Peak-Performance Data Assets, Z3 Formal Prover, and OpenVINO Inference."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path

import pytest

from krystal_kernel.constants import ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.hub_router import handle_showcase_request
from projects.last_tribe_vulkan_hybrid_showcase.adaptive_threshold_sweep import (
    run_two_stage_threshold_calibration,
    simulate_positive_threshold_sweep,
)
from projects.last_tribe_vulkan_hybrid_showcase.cross_module_integration_structures import (
    audit_legacy_code_traces,
    build_cross_module_integration_fabric,
    reinterpret_legacy_sdk_state,
)
from projects.last_tribe_vulkan_hybrid_showcase.logistics_os_language_pack import (
    discover_os_features_as_language_pack,
)
from src.python.krystal_sdk import Phase as LegacySdkPhase, State as LegacySdkState
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    build_integrated_structural_bridge,
    emit_purposeful_taxonomy_log,
    evaluate_distribution_sheaf_theory,
    execute_graphql_preset_operation,
    fetch_codebase_distribution_requirements,
    fetch_per_clock_mhz_telemetry,
    fetch_purposeful_taxonomy_logs,
    fetch_win32_process_tuning_probe,
    get_windows_cooperation_resource_matrix,
    inspect_multi_window_and_thread_pool,
    list_scene_preset_bindings,
    probe_and_compile_wsl_c11_abi,
    run_openvino_governed_control_step,
    validate_and_export_tuner_config,
)
from projects.last_tribe_vulkan_hybrid_showcase.platform_peak_assets import (
    FRAME_STRUCT_128B,
    benchmark_openvino_native_tensor_graph,
    build_packed_instanced_float32_slab,
    prove_max_safe_heuristic_count_z3,
    run_asset_01_ipc_packer_benchmark,
    run_asset_02_blas_tensor_benchmark,
)


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "projects"
    / "last_tribe_vulkan_hybrid_showcase"
    / "platform_peak_assets.py"
)


def test_zero_bare_asserts_in_platform_peak_assets() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0


def test_zero_copy_128b_and_blas_peak_assets_outperform_naive_baselines() -> None:
    assert FRAME_STRUCT_128B.size == 128

    ipc = run_asset_01_ipc_packer_benchmark(frame_count=512, iterations=10)
    assert ipc["median_speedup_x"] > 2.0

    blas = run_asset_02_blas_tensor_benchmark(batch_size=512, iterations=10)
    assert blas["median_speedup_x"] > 2.0

    slab = build_packed_instanced_float32_slab(tile_count=512, iterations=10)
    assert slab["slab_bytes"] == 512 * 16 * 4
    assert slab["median_speedup_x"] > 2.0


def test_z3_formal_prover_and_live_openvino_tensor_graph() -> None:
    z3_res = prove_max_safe_heuristic_count_z3()
    assert z3_res["solver_status"] == "sat"
    assert z3_res["proven_uma_total"] < 0.78
    assert z3_res["vital_max_hp_invariant"] == 6

    ov_res = benchmark_openvino_native_tensor_graph(iterations=10)
    assert "CPU" in ov_res["available_devices"]
    assert ov_res["inference_stats"]["median_ms"] > 0.0


def test_zero_bare_asserts_in_openvino_graphql_layer() -> None:
    layer_path = MODULE_PATH.parent / "openvino_telemetry_graphql_layer.py"
    tree = ast.parse(layer_path.read_text(encoding="utf-8"))
    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0


def test_per_clock_mhz_win32_probe_and_openvino_control_step() -> None:
    clocks = fetch_per_clock_mhz_telemetry()
    assert clocks["available"] is True
    assert clocks["logical_cores"] >= 1
    assert all(c["current_mhz"] > 0 for c in clocks["cores"])

    win32 = fetch_win32_process_tuning_probe()
    assert "available" in win32
    if win32["available"]:
        assert win32["large_page_min_bytes"] >= 4096

    ctrl = run_openvino_governed_control_step(probe_wmi_thermal=False)
    assert ctrl["vital_max_hp"] == 6
    assert ctrl["openvino_control"]["compile_and_infer_us"] > 0.0
    assert len(ctrl["openvino_control"]["control_logits"]) == 3


def test_graphql_presets_scene_bindings_and_invariant_veto() -> None:
    bindings = list_scene_preset_bindings()
    assert len(bindings) == 4
    arena = build_integrated_structural_bridge("PRESET_TACTICAL_ARENA_8K")
    assert arena["target_instances"] == 8192
    assert arena["vital_max_hp"] == 6

    with pytest.raises(ContractViolation):
        validate_and_export_tuner_config({"uma_ceiling": 0.79})

    with pytest.raises(ContractViolation):
        validate_and_export_tuner_config({"thermal_limit_c": 82.0})

    q_res = execute_graphql_preset_operation(
        "query { presets { id } telemetry { avgCurrentMhz } methodics { claim verdict } sceneBindings { scenePresetId } }"
    )
    assert len(q_res["data"]["presets"]) == 3
    assert len(q_res["data"]["sceneBindings"]) == 4
    assert q_res["data"]["methodics"]["verdict"] == "SUPPORTED_WITH_SCOPE"

    veto_mut = execute_graphql_preset_operation(
        'mutation { applyPreset(id: "SHADOW_COMPUTE_PEAK", umaCeiling: 0.85) { status deltaS } }'
    )
    assert veto_mut["data"] is None
    assert veto_mut["errors"][0]["extensions"]["deltaS"] == 0


def test_showcase_tuner_ui_and_graphql_routes() -> None:
    ui_path = MODULE_PATH.parent / "web" / "krystal_system_tuner_ui.html"
    assert ui_path.is_file()
    assert "GraphQL" in ui_path.read_text(encoding="utf-8")

    class _MockHandler:
        def __init__(self, path: str, body: dict | None = None) -> None:
            self.path = path
            raw = json.dumps(body or {}).encode("utf-8")
            self.headers = {"Content-Length": str(len(raw))}
            self.rfile = io.BytesIO(raw)
            self.status = None
            self.payload = None
            self.content_type = None

        def send_json(self, obj: dict, status: int = 200) -> None:
            self.status = status
            self.payload = obj
            self.content_type = "application/json"

        def send_text(self, text: str, content_type: str = "text/plain", status: int = 200) -> None:
            self.status = status
            self.payload = text
            self.content_type = content_type

    h_get_ui = _MockHandler("/api/showcase/system_tuner")
    handle_showcase_request(h_get_ui, "GET")
    assert h_get_ui.status == 200
    assert "text/html" in (h_get_ui.content_type or "")

    h_gql = _MockHandler("/api/showcase/graphql", {"query": "query { telemetry { avgCurrentMhz } }"})
    handle_showcase_request(h_gql, "POST")
    assert h_gql.status == 200
    assert h_gql.payload["data"]["telemetry"]["avgCurrentMhz"] > 0

    h_veto = _MockHandler("/api/showcase/system_tuner", {"uma_ceiling": 0.90})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_multi_window_threading_wsl_compilation_and_cooperation_route() -> None:
    pool = inspect_multi_window_and_thread_pool(worker_threads=4)
    assert pool["requested_worker_threads"] == 4
    assert len(pool["lane_assignments"]) == 4

    with pytest.raises(ContractViolation):
        inspect_multi_window_and_thread_pool(worker_threads=0)

    wsl_res = probe_and_compile_wsl_c11_abi(run_compile=True)
    if wsl_res["available"]:
        assert wsl_res["compiled"] is True
        assert wsl_res["abi_verified"] is True

    coop = get_windows_cooperation_resource_matrix(worker_threads=4, probe_wsl=False)
    assert coop["vital_max_hp"] == 6
    assert coop["resources"]["memory_uma"]["total_gb"] > 0

    class _CoopHandler:
        def __init__(self, body: dict) -> None:
            self.path = "/api/showcase/windows_cooperation"
            raw = json.dumps(body).encode("utf-8")
            self.headers = {"Content-Length": str(len(raw))}
            self.rfile = io.BytesIO(raw)
            self.status = None
            self.payload = None

        def send_json(self, obj: dict, status: int = 200) -> None:
            self.status = status
            self.payload = obj

        def send_text(self, text: str, content_type: str = "text/plain", status: int = 200) -> None:
            self.status = status
            self.payload = text

    h_coop = _CoopHandler({"worker_threads": 4, "probe_wsl": False})
    handle_showcase_request(h_coop, "POST")
    assert h_coop.status == 200
    assert h_coop.payload["vital_max_hp"] == 6


def test_distribution_sheaf_theory_requirements_and_route() -> None:
    reqs = fetch_codebase_distribution_requirements()
    assert reqs["constants_frame_bytes"] == 128
    assert reqs["openvino_runtime"]["c_abi_library_present"] is True
    assert len(reqs["dist_artifacts"]) >= 1

    theory = evaluate_distribution_sheaf_theory()
    assert theory["vital_max_hp"] == 6
    assert theory["expected_solution"]["cech_h1_obstruction_count"] >= 1
    assert len(theory["distribution_fibers"]) == 4

    gql = execute_graphql_preset_operation("query { distributionTheory { status } }")
    assert gql["data"]["distributionTheory"]["status"] == "OK"


def test_logistics_os_language_pack_and_skeuomorphic_metaphors() -> None:
    pack_path = MODULE_PATH.parent / "logistics_os_language_pack.py"
    tree = ast.parse(pack_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    res = discover_os_features_as_language_pack(worker_threads=4, probe_wsl=False, probe_wmi_thermal=False)
    assert res["vital_max_hp"] == 6
    assert res["convoy_session"]["active_corridor_key"] in ("PRIMARY_CENTRAL_CORRIDOR", "BACKUP_FOUNDRY_BYPASS")
    lp = res["language_pack"]
    assert lp["lexeme_count"] == 7
    assert "CARGO.SEAL.128B" in [lx["token_id"] for lx in lp["lexemes"]]
    assert all("instrument" in lx["skeuomorphic_metaphor"] for lx in lp["lexemes"])
    assert len(lp["sentence_sk"]) > 20 and len(lp["sentence_en"]) > 20

    class _MockPackHandler:
        def __init__(self, path: str) -> None:
            self.path = path
            self.headers = {"Content-Length": "0"}
            self.rfile = io.BytesIO(b"")
            self.status = None
            self.payload = None

        def send_json(self, obj: dict, status: int = 200) -> None:
            self.status = status
            self.payload = obj

        def send_text(self, text: str, content_type: str = "text/plain", status: int = 200) -> None:
            self.status = status
            self.payload = text

    h_lp = _MockPackHandler("/api/showcase/logistics_language_pack")
    handle_showcase_request(h_lp, "GET")
    assert h_lp.status == 200
    assert h_lp.payload["language_pack"]["lexeme_count"] == 7


def test_purposeful_taxonomy_logs_and_transmuting_communication() -> None:
    rec = emit_purposeful_taxonomy_log(
        purpose_id="PURPOSE_TRANSMUTE_IPC",
        taxonomy_kernel="mem_stream",
        source_domain="Win32.SharedSlab",
        target_domain="WSL2.C11",
        grid_coord=(3, -1),
        uma_utilization=0.42,
        temp_celsius=64.0,
    )
    assert rec["spv_sha256_12"] == "7e3beac959eb"
    assert rec["transmute_edge"] == "Win32.SharedSlab -> WSL2.C11"

    with pytest.raises(ContractViolation):
        emit_purposeful_taxonomy_log(
            purpose_id="PURPOSE_THERMAL_GUARD",
            taxonomy_kernel="int8_dot",
            source_domain="Sensor",
            target_domain="Veto",
            temp_celsius=81.0,
        )

    fetched = fetch_purposeful_taxonomy_logs(purpose_id="PURPOSE_LOGISTICS_DISPATCH", taxonomy_kernel=None)
    assert fetched["matched_count"] >= 1

    gql = execute_graphql_preset_operation(
        "query { taxonomyLogs { matchedCount logs { purposeId taxonomyKernel } } }",
        variables={"purposeId": "PURPOSE_TRANSMUTE_IPC", "taxonomyKernel": "mem_stream"},
    )
    assert gql["data"]["taxonomyLogs"]["matchedCount"] >= 1


def test_cross_module_integration_structures_and_legacy_reinterpretation() -> None:
    mod_path = MODULE_PATH.parent / "cross_module_integration_structures.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    fabric = build_cross_module_integration_fabric()
    assert fabric["vital_max_hp"] == 6
    assert fabric["integration_count"] == 5

    legacy_ok = reinterpret_legacy_sdk_state(
        LegacySdkPhase.LIQUID,
        LegacySdkState.from_dict({"cpu": 0.45, "mem": 0.52, "temp_c": 63.0}),
    )
    assert legacy_ok["packed_frame_bytes"] == 128
    assert legacy_ok["validated_modern_config"]["vital_max_hp"] == 6

    with pytest.raises(ContractViolation):
        reinterpret_legacy_sdk_state(
            LegacySdkPhase.GAS,
            LegacySdkState.from_dict({"cpu": 0.90, "mem": 0.88}),
        )

    audit = audit_legacy_code_traces()
    assert audit["trace_count"] == 5

    gql = execute_graphql_preset_operation("query { crossModuleIntegrations { traceCount } }")
    assert gql["data"]["crossModuleIntegrations"]["traceCount"] == 5

    class _CrossHandler:
        def __init__(self, path: str, body: dict | None = None) -> None:
            self.path = path
            raw = json.dumps(body or {}).encode("utf-8")
            self.headers = {"Content-Length": str(len(raw))}
            self.rfile = io.BytesIO(raw)
            self.status = None
            self.payload = None

        def send_json(self, obj: dict, status: int = 200) -> None:
            self.status = status
            self.payload = obj

        def send_text(self, text: str, content_type: str = "text/plain", status: int = 200) -> None:
            self.status = status
            self.payload = text

    h_get = _CrossHandler("/api/showcase/cross_module_integrations")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["cross_module_fabric"]["integration_count"] == 5

    h_veto = _CrossHandler("/api/showcase/cross_module_integrations", {"legacy_phase": "LIQUID", "values": {"mem": 0.92}})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_simulation_and_hardware_threshold_calibration_sweep() -> None:
    sweep_path = MODULE_PATH.parent / "adaptive_threshold_sweep.py"
    tree = ast.parse(sweep_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    with pytest.raises(ContractViolation):
        simulate_positive_threshold_sweep(variant_scales=(0, 6))

    with pytest.raises(ContractViolation):
        simulate_positive_threshold_sweep(uma_thresholds=(0.82,))

    res = run_two_stage_threshold_calibration(iterations=5, probe_wmi_thermal=False)
    assert res["vital_max_hp"] == 6
    assert res["simulation"]["evidence_level"] == "SIMULATED"
    assert res["simulation"]["point_count"] == 8
    assert res["hardware_verification"]["evidence_level"] == "LOCAL-MEASURED"
    assert len(res["hardware_verification"]["batch_measurements"]) == 5
    assert len(res["hardware_verification"]["thread_measurements"]) == 4
