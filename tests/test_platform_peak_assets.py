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
from projects.last_tribe_vulkan_hybrid_showcase.biome_environment_interpreter import (
    interpret_all_biome_environments,
    interpret_biome_environment,
)
from projects.last_tribe_vulkan_hybrid_showcase.pattern_algorithm_abstractions import (
    KrystalConstitutionalZ3Gate,
    RenderHysteresisGovernorAdapter,
    extract_patterns_and_verify_abstractions,
)
from projects.last_tribe_vulkan_hybrid_showcase.unified_game_theory_poc import (
    calculate_oss_and_community_integration_plan,
    run_unified_game_mechanics_poc_step,
)
from projects.last_tribe_vulkan_hybrid_showcase.content_libs import (
    list_content_libraries,
)
from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import (
    PreciseSkillLearningEngine,
    adapt_display_capabilities,
    inspect_display_layers_repository,
    list_workspace_skill_inventory,
)
from projects.last_tribe_vulkan_hybrid_showcase.asset_timeline_composer import (
    compose_asset_timeline,
    list_shortcut_macros,
    parse_shortcut_sequence,
)
from projects.last_tribe_vulkan_hybrid_showcase.purpose_root_synthesizer import (
    compose_feature_from_purpose_roots,
    infer_purpose_root_from_intent,
    synthesize_purpose_roots_overview,
)
from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine import (
    autocomplete_ui_stream,
    list_layout_loop_library,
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


def test_biome_environment_5_plane_interpreter_and_routes() -> None:
    mod_path = MODULE_PATH.parent / "biome_environment_interpreter.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    atlas = interpret_all_biome_environments(uma_utilization=0.42, ambient_temp_c=64.0)
    assert atlas["biome_count"] == 6
    assert atlas["vital_max_hp"] == 6
    assert atlas["evidence_status"] == "PATTERN_CANDIDATE"

    stressed = interpret_biome_environment(
        biome_id="SOLAR_SHARD_DUNE",
        q=2,
        r=-1,
        uma_utilization=0.73,
        ambient_temp_c=69.5,
    )
    l2 = stressed["architecture_planes"]["L2_hardware_placement"]
    assert l2["hysteresis_downscaled"] is True
    assert l2["active_openvino_device"] == "CPU"
    assert stressed["architecture_planes"]["L3_logistics_ecology"]["active_corridor_key"] == "BACKUP_FOUNDRY_BYPASS"

    with pytest.raises(ContractViolation):
        interpret_biome_environment(biome_id="SOLAR_SHARD_DUNE", uma_utilization=0.81)

    with pytest.raises(ContractViolation):
        interpret_biome_environment(biome_id="SOLAR_SHARD_DUNE", vital_hp=9)

    gql = execute_graphql_preset_operation("query { biomeEnvironments { biomeCount architectureName } }")
    assert gql["data"]["biomeEnvironments"]["biomeCount"] == 6

    class _BiomeHandler:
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

    h_get = _BiomeHandler("/api/showcase/biome_environments")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["biome_count"] == 6

    h_veto = _BiomeHandler("/api/showcase/biome_environments", {"biome_id": "TATRA_BASALT_RIFT", "ambient_temp_c": 82.0})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_extracted_patterns_and_algorithmic_abstractions() -> None:
    mod_path = MODULE_PATH.parent / "pattern_algorithm_abstractions.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    with pytest.raises(ContractViolation):
        KrystalConstitutionalZ3Gate().check_invariants({"vital_max_hp": 6, "uma_utilization": 0.85, "temp_celsius": 60.0})

    hyst_down = RenderHysteresisGovernorAdapter().step_governor("RENDER_ULTRA_GLSL", 0.72, 24.0, 3)
    assert hyst_down["active_profile_id"] != "RENDER_ULTRA_GLSL"
    assert hyst_down["transition"] == "FAST_DOWNSCALE"

    res = extract_patterns_and_verify_abstractions()
    assert res["pattern_count"] == 7
    assert res["vital_max_hp"] == 6
    assert res["live_abstraction_verifications"]["zero_copy_slab_serializer"]["ipc_speedup_x"] > 2.0

    gql = execute_graphql_preset_operation("query { patternAbstractions { patternCount } }")
    assert gql["data"]["patternAbstractions"]["patternCount"] == 7

    class _PatHandler:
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

    h_pat = _PatHandler("/api/showcase/pattern_abstractions")
    handle_showcase_request(h_pat, "GET")
    assert h_pat.status == 200
    assert h_pat.payload["pattern_count"] == 7


def test_unified_game_mechanics_poc_and_community_oss_plan() -> None:
    poc_path = MODULE_PATH.parent / "unified_game_theory_poc.py"
    tree = ast.parse(poc_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    poc = run_unified_game_mechanics_poc_step(biome_id="TATRA_BASALT_RIFT", uma_utilization=0.45)
    assert poc["vital_max_hp"] == 6
    assert poc["entity_state_committed"]["vital_hp"] == 5
    assert poc["lens_hud_projection"]["projection_invariant"] == "Render(S) != S"
    assert poc["network_calculus_bounds"]["worst_case_delay_d_max_ms"] < 2.0

    with pytest.raises(ContractViolation):
        run_unified_game_mechanics_poc_step(uma_utilization=0.81)

    oss = calculate_oss_and_community_integration_plan()
    assert oss["community_assets_on_disk"]["total_obj_count"] == 32
    assert oss["community_assets_on_disk"]["cc0_mesh_count"] == 6
    assert len(oss["oss_integration_matrix"]) == 6

    gql = execute_graphql_preset_operation("query { unifiedGamePoc { boundCommunityMesh } }")
    assert gql["data"]["unifiedGamePoc"]["boundCommunityMesh"] == "cc0_kaykit_barbarian.obj"

    class _PocHandler:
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

    h_get = _PocHandler("/api/showcase/unified_game_poc")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["oss_and_community_plan"]["community_assets_on_disk"]["cc0_mesh_count"] == 6

    h_veto = _PocHandler("/api/showcase/unified_game_poc", {"uma_utilization": 0.90})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_infinite_ui_geometry_loops_and_autocomplete_routes() -> None:
    ui_mod_path = MODULE_PATH.parent / "ui_layout_loop_engine.py"
    tree = ast.parse(ui_mod_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    studio_html = MODULE_PATH.parent / "web" / "infinite_layout_autocomplete_studio.html"
    assert studio_html.is_file()

    lib = list_layout_loop_library()
    assert lib["loop_count"] == 5
    assert lib["vital_max_hp"] == 6

    # Exercise all 5 loop geometries across progressive context expansion batches
    for loop_entry in lib["loops"]:
        lid = loop_entry["loop_id"]
        assert "python_automation_loop" in loop_entry["automation_scripts"]
        b1 = autocomplete_ui_stream(loop_id=lid, content_mode="hybrid", cursor_index=0, batch_size=6)
        b2 = autocomplete_ui_stream(
            loop_id=lid,
            content_mode="hybrid",
            cursor_index=b1["next_cursor_index"],
            batch_size=6,
            context_topic=b1["expanded_context"]["next_topic"],
        )
        assert b1["geometry_audit"]["verified_zero_overlap"] is True
        assert b2["geometry_audit"]["verified_zero_overlap"] is True
        assert b2["next_cursor_index"] == 12
        assert b2["expanded_context"]["context_ring_depth"] > b1["expanded_context"]["context_ring_depth"]

    aff_only = autocomplete_ui_stream(loop_id="LOOP_SPLIT_AFFILIATE_FUNNEL", content_mode="affiliate", batch_size=4)
    assert all(n["content_kind"] == "affiliate" for n in aff_only["nodes"])

    game_only = autocomplete_ui_stream(loop_id="LOOP_ISOMETRIC_BIOME_TILES", content_mode="game", batch_size=4)
    assert all(n["content_kind"] == "game" for n in game_only["nodes"])

    with pytest.raises(ContractViolation):
        autocomplete_ui_stream(uma_utilization=0.80)

    with pytest.raises(ContractViolation):
        autocomplete_ui_stream(min_gap_px=1.0)

    with pytest.raises(ContractViolation):
        autocomplete_ui_stream(loop_id="LOOP_DOES_NOT_EXIST")

    gql = execute_graphql_preset_operation(
        "query { infiniteUiLayout { loopCount sampleStream { nextCursorIndex geometryAudit { verifiedZeroOverlap } } } }"
    )
    assert gql["data"]["infiniteUiLayout"]["loopCount"] == 5
    assert gql["data"]["infiniteUiLayout"]["sampleStream"]["geometryAudit"]["verifiedZeroOverlap"] is True

    class _UiHandler:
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

    h_loops = _UiHandler("/api/showcase/infinite_ui_loops")
    handle_showcase_request(h_loops, "GET")
    assert h_loops.status == 200
    assert h_loops.payload["loop_count"] == 5

    h_html = _UiHandler("/api/showcase/infinite_ui_architect")
    handle_showcase_request(h_html, "GET")
    assert h_html.status == 200
    assert "INFINITE UI GEOMETRY" in h_html.payload

    h_post = _UiHandler(
        "/api/showcase/infinite_ui_architect",
        {"loop_id": "LOOP_HEX_RADIAL_DOCK", "content_mode": "hybrid", "cursor_index": 6, "batch_size": 4},
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.payload["next_cursor_index"] == 10
    assert h_post.payload["geometry_audit"]["verified_zero_overlap"] is True

    h_veto = _UiHandler("/api/showcase/infinite_ui_architect", {"uma_utilization": 0.88})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_multiple_node_based_content_libraries_and_routes() -> None:
    libs_dir = MODULE_PATH.parent / "content_libs"
    py_files = sorted(libs_dir.glob("*.py"))
    assert len(py_files) == 6  # __init__.py + 5 standalone domain libraries
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    catalog = list_content_libraries()
    assert catalog["library_count"] == 5
    assert catalog["vital_max_hp"] == 6

    seen_libs = set()
    for lib_entry in catalog["libraries"]:
        lid = lib_entry["library_id"]
        stream = autocomplete_ui_stream(
            loop_id="LOOP_GOLDEN_BENTO_GRID",
            content_mode="hybrid",
            cursor_index=0,
            batch_size=3,
            content_library_id=lid,
        )
        assert stream["active_content_library"] == lid
        assert all(n["library_id"] == lid for n in stream["nodes"])
        assert stream["geometry_audit"]["verified_zero_overlap"] is True
        seen_libs.add(lid)
    assert len(seen_libs) == 5

    # Round-robin across all 5 libraries when content_library_id="all"
    rr = autocomplete_ui_stream(
        loop_id="LOOP_5ZONE_HUD_CANVAS",
        content_mode="hybrid",
        cursor_index=0,
        batch_size=5,
        content_library_id="all",
    )
    assert len({n["library_id"] for n in rr["nodes"]}) == 5

    with pytest.raises(ContractViolation):
        autocomplete_ui_stream(content_library_id="nonexistent_content_lib")

    gql = execute_graphql_preset_operation("query { contentLibraries { libraryCount libraries { libraryId } } }")
    assert gql["data"]["contentLibraries"]["libraryCount"] == 5

    class _LibsHandler:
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

    h_get = _LibsHandler("/api/showcase/content_libs")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["library_count"] == 5

    h_post = _LibsHandler(
        "/api/showcase/infinite_ui_architect",
        {"loop_id": "LOOP_SPLIT_AFFILIATE_FUNNEL", "content_library_id": "robotics_mlops_edge_lib", "batch_size": 3},
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert all(n["library_id"] == "robotics_mlops_edge_lib" for n in h_post.payload["nodes"])

    h_bad = _LibsHandler("/api/showcase/infinite_ui_architect", {"content_library_id": "bad_lib"})
    handle_showcase_request(h_bad, "POST")
    assert h_bad.status == 400
    assert h_bad.payload["delta_s"] == 0


def test_display_adaptation_layers_repository_and_precise_skill_learning() -> None:
    adapt_path = MODULE_PATH.parent / "display_adaptation_and_skill_learning.py"
    tree = ast.parse(adapt_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    repo = inspect_display_layers_repository()
    assert repo["vital_max_hp"] == 6
    assert repo["layer_count"] == 9  # L0 .. L8
    assert repo["total_kernel_governing_variables"] >= 9
    assert len(repo["display_modalities"]) == 5

    skill_inv = list_workspace_skill_inventory()
    assert skill_inv["skill_count"] >= 7
    assert any(s["skill_id"] == "krystal-display-adaptation-and-skill-learning" for s in skill_inv["skills"])

    nominal = adapt_display_capabilities(uma_utilization=0.40, ambient_temp_c=62.0, measured_fps=59.0)
    assert nominal["css_token_state"] == "A"
    assert nominal["backpressure_state"] == "NOMINAL"

    degraded = adapt_display_capabilities(
        uma_utilization=0.73,
        ambient_temp_c=71.0,
        measured_fps=25.0,
        preferred_modality="WEBGL2_INSTANCED_ARENA",
    )
    assert degraded["css_token_state"] == "B"
    assert degraded["selected_modality"] == "WIREFRAME_SVG_ZERO_WEBGL"
    assert degraded["backpressure_state"] in ("PACING", "THROTTLED")

    with pytest.raises(ContractViolation):
        adapt_display_capabilities(uma_utilization=0.81)

    # CDT Skill Learning calibration promotion vs ErrorPreventionRule emission
    engine = PreciseSkillLearningEngine()
    for fps in (59.0, 58.5, 60.0):
        ep = engine.record_episode(
            skill_id="krystal-display-adaptation-and-skill-learning",
            predicted_fps=60.0,
            observed_fps=fps,
            uma_utilization=0.42,
        )
    assert ep["learning_summary"]["episode_count"] == 3
    assert ep["learning_summary"]["evidence_status"] == "SUPPORTED_WITH_SCOPE"

    drift = engine.record_episode(
        skill_id="krystal-display-adaptation-and-skill-learning",
        predicted_fps=60.0,
        observed_fps=22.0,
        uma_utilization=0.75,
        ambient_temp_c=73.5,
    )
    assert drift["error_prevention_rule_emitted"] is not None
    assert drift["learning_summary"]["evidence_status"] == "RECALIBRATION_REQUIRED"

    gql = execute_graphql_preset_operation(
        "query { displayLayersRepository { layerCount totalKernelVariables } skillLearningState { diskSkillCount evidenceStatus } }"
    )
    assert gql["data"]["displayLayersRepository"]["layerCount"] == 9
    assert gql["data"]["skillLearningState"]["diskSkillCount"] >= 7

    class _AdaptHandler:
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

    h_repo = _AdaptHandler("/api/showcase/display_layers_repository")
    handle_showcase_request(h_repo, "GET")
    assert h_repo.status == 200
    assert h_repo.payload["layer_count"] == 9

    h_adapt = _AdaptHandler(
        "/api/showcase/display_adaptation",
        {"uma_utilization": 0.72, "measured_fps": 26.0, "ambient_temp_c": 66.0},
    )
    handle_showcase_request(h_adapt, "POST")
    assert h_adapt.status == 200
    assert h_adapt.payload["adaptation_decision"]["selected_modality"] == "WIREFRAME_SVG_ZERO_WEBGL"

    h_sk = _AdaptHandler("/api/showcase/skill_learning")
    handle_showcase_request(h_sk, "GET")
    assert h_sk.status == 200
    assert h_sk.payload["learning_summary"]["episode_count"] >= 1

    h_veto = _AdaptHandler("/api/showcase/display_adaptation", {"uma_utilization": 0.88})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_purpose_root_synthesizer_feature_and_routes() -> None:
    pr_path = MODULE_PATH.parent / "purpose_root_synthesizer.py"
    tree = ast.parse(pr_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    ov = synthesize_purpose_roots_overview()
    assert ov["root_count"] == 4
    assert ov["vital_max_hp"] == 6

    assert infer_purpose_root_from_intent("Build affiliate UTM funnel for ROI") == "ROOT_CONVERSION_ENGINE"
    assert infer_purpose_root_from_intent("Spawn KBHA biome hex arena with kaykit meshes") == "ROOT_SPATIAL_SIMULATION"
    assert infer_purpose_root_from_intent("Emergency thermal throttling wireframe guard") == "ROOT_THERMAL_PRESERVATION"
    assert infer_purpose_root_from_intent("Calibrate CDT skill learning brier error for robotics CBF") == "ROOT_SKILL_EVOLUTION"

    # Nominal intent composition -> chooses Conversion funnel + zero-overlap UI nodes
    feat = compose_feature_from_purpose_roots(
        purpose_root_id="AUTO_FROM_INTENT",
        intent_prompt="Maximize affiliate ROI funnel conversion",
        uma_utilization=0.42,
        measured_fps=59.0,
        batch_size=4,
    )
    assert feat["synthesized_root"]["root_id"] == "ROOT_CONVERSION_ENGINE"
    assert feat["preservation_override_applied"] is False
    assert feat["effective_plan"]["content_library_id"] == "affiliate_funnel_lib"
    assert feat["generated_ui_stream"]["geometry_audit"]["verified_zero_overlap"] is True
    assert feat["purposeful_log_receipt"]["purpose_id"] == "PURPOSE_DISTRIBUTION_GATE"

    # Under UMA/thermal pressure, Spatial Simulation automatically yields to Preservation Override!
    hot_feat = compose_feature_from_purpose_roots(
        purpose_root_id="ROOT_SPATIAL_SIMULATION",
        intent_prompt="Heavy 3D biome render",
        uma_utilization=0.73,
        ambient_temp_c=71.0,
        measured_fps=25.0,
    )
    assert hot_feat["preservation_override_applied"] is True
    assert hot_feat["effective_plan"]["selected_modality"] == "WIREFRAME_SVG_ZERO_WEBGL"
    assert hot_feat["effective_plan"]["loop_id"] == "LOOP_5ZONE_HUD_CANVAS"

    with pytest.raises(ContractViolation):
        compose_feature_from_purpose_roots(purpose_root_id="ROOT_UNKNOWN")

    with pytest.raises(ContractViolation):
        compose_feature_from_purpose_roots(uma_utilization=0.82)

    gql = execute_graphql_preset_operation(
        "query { purposeRootFeature { rootCount featureBlueprintId effectivePlan { loopId selectedModality nodeCount } } }"
    )
    assert gql["data"]["purposeRootFeature"]["rootCount"] == 4
    assert gql["data"]["purposeRootFeature"]["effectivePlan"]["nodeCount"] >= 1

    class _PurposeHandler:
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

    h_get = _PurposeHandler("/api/showcase/purpose_roots")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["root_count"] == 4

    h_post = _PurposeHandler(
        "/api/showcase/purpose_roots",
        {"purpose_root_id": "ROOT_SKILL_EVOLUTION", "intent_prompt": "CDT robotics edge monitoring"},
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.payload["effective_plan"]["content_library_id"] == "robotics_mlops_edge_lib"

    h_veto = _PurposeHandler("/api/showcase/purpose_roots", {"uma_utilization": 0.90})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_shortcut_timeline_asset_composer_and_routes() -> None:
    tl_path = MODULE_PATH.parent / "asset_timeline_composer.py"
    tree = ast.parse(tl_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    macros = list_shortcut_macros()
    assert macros["macro_count"] == 7
    assert macros["vital_max_hp"] == 6
    assert all(m["asset_exists_on_disk"] is True for m in macros["macros"])

    assert parse_shortcut_sequence("1 -> 2 -> P") == ["1", "2", "P"]
    assert parse_shortcut_sequence("q,w,e,r") == ["1", "2", "3", "4"]

    tl = compose_asset_timeline(
        shortcut_sequence="1 -> 2 -> 3 -> 4 -> 5 -> P -> H",
        loop_id="LOOP_GOLDEN_BENTO_GRID",
        speed_scale=1.0,
    )
    assert tl["total_keyframes"] == 7
    assert tl["total_duration_s"] == 18.5
    assert len(tl["edl_cutlist"]) == 7
    assert all(kf["asset_exists_on_disk"] is True for kf in tl["keyframes"])
    for idx in range(1, len(tl["keyframes"])):
        assert tl["keyframes"][idx]["t_start_s"] >= tl["keyframes"][idx - 1]["t_end_s"]

    with pytest.raises(ContractViolation):
        parse_shortcut_sequence("1 -> UNKNOWN_KEY")

    with pytest.raises(ContractViolation):
        compose_asset_timeline(uma_utilization=0.83)

    gql = execute_graphql_preset_operation(
        "query { assetTimelineComposer { macroCount totalKeyframes totalDurationS } }"
    )
    assert gql["data"]["assetTimelineComposer"]["macroCount"] == 7
    assert gql["data"]["assetTimelineComposer"]["totalKeyframes"] == 4

    class _TlHandler:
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

    h_get = _TlHandler("/api/showcase/asset_timeline")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["macro_count"] == 7

    h_post = _TlHandler("/api/showcase/asset_timeline", {"shortcut_sequence": "Q -> W -> P", "speed_scale": 2.0})
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.payload["total_keyframes"] == 3
    assert h_post.payload["total_duration_s"] == 4.75

    h_veto = _TlHandler("/api/showcase/asset_timeline", {"shortcut_sequence": "INVALID_SHORTCUT"})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0
