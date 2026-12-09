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
from projects.last_tribe_vulkan_hybrid_showcase.linux_runtime_tuner import (
    LINUX_TUNE_PROFILES,
    inspect_pure_linux_environment,
    run_pure_linux_app_finetune,
)
from projects.last_tribe_vulkan_hybrid_showcase.qualified_extension_sorter import (
    ExtensionDescriptor,
    discover_available_extensions,
    qualify_and_sort_extensions,
)
from projects.last_tribe_vulkan_hybrid_showcase.rubiks_cube_pattern_ruleset import (
    INSERTED_RUBIK_RULESET_IDS,
    RubiksCubeGroupSimulator,
    analyze_rubik_procedural_variations,
    list_rubik_pattern_templates,
)
from projects.last_tribe_vulkan_hybrid_showcase.mortar_timeline_bridge import (
    synchronize_mortar_range_with_timeline,
)
from projects.last_tribe_vulkan_hybrid_showcase.shuffle_mod_ruleset_engine import (
    ShuffleObjectItem,
    SHUFFLE_RULESETS,
    list_shuffle_rulesets,
    run_ruleset_shuffle_mod,
    verify_shuffle_ruleset_invariants,
)
from projects.last_tribe_vulkan_hybrid_showcase.skills_library import (
    list_skills_library,
    render_skill_scripts,
)
from projects.last_tribe_vulkan_hybrid_showcase.main_perception_synthesizer import (
    synthesize_main_perception_display,
)
from projects.last_tribe_vulkan_hybrid_showcase.user_interaction_dialog_system import (
    synthesize_user_interaction_dialog,
)
from projects.last_tribe_vulkan_hybrid_showcase.terminal_script_llm_assistant import (
    configure_terminal_script,
    run_cli,
)
from projects.last_tribe_vulkan_hybrid_showcase.timeline_possibility_autoconfigurator import (
    autoconfigure_possibilities_from_timeline,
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


def test_terminal_script_llm_assistant_cli_and_skills_library() -> None:
    for fname in ("skills_library.py", "terminal_script_llm_assistant.py"):
        fpath = MODULE_PATH.parent / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    slib = list_skills_library()
    assert slib["executable_skill_count"] == 6
    assert slib["workspace_disk_skills"]["skill_count"] >= 8
    assert any(
        s["skill_id"] == "krystal-terminal-script-llm-assistant"
        for s in slib["workspace_disk_skills"]["skills"]
    )

    # Bilingual natural-language prompt configuration + safe execution + UI sync
    tl_cfg = configure_terminal_script(
        prompt_or_command="Nakonfiguruj timeline 1 -> 2 -> P speed=2.0",
        execute_safe=True,
    )
    assert tl_cfg["matched_skill"]["skill_id"] == "SKILL_SHORTCUT_TIMELINE_COMPILER"
    assert tl_cfg["resolved_parameters"]["shortcut_sequence"] == "1 -> 2 -> P"
    assert tl_cfg["resolved_parameters"]["speed_scale"] == 2.0
    assert tl_cfg["execution_result"]["total_keyframes"] == 3
    assert tl_cfg["ui_sync_action"]["recommended_endpoint"] == "/api/showcase/asset_timeline"

    # CLI direct runner returns 0 cleanly
    cli_rc = run_cli(["--skill", "SKILL_DISPLAY_ADAPT_CALIBRATOR", "--param", "uma_utilization=0.72", "--format", "powershell"])
    assert cli_rc == 0

    # Security & Constitutional vetoes
    with pytest.raises(ContractViolation):
        configure_terminal_script(prompt_or_command="Spusti test && rm -rf /")

    with pytest.raises(ContractViolation):
        render_skill_scripts("SKILL_DISPLAY_ADAPT_CALIBRATOR", {"uma_utilization": 0.84})

    gql = execute_graphql_preset_operation(
        "query { skillsLibrary { executableSkillCount diskSkillCount } terminalScriptAssistant { matchedSkillId } }"
    )
    assert gql["data"]["skillsLibrary"]["executableSkillCount"] == 6
    assert gql["data"]["terminalScriptAssistant"]["matchedSkillId"] == "SKILL_SHORTCUT_TIMELINE_COMPILER"

    class _LlmHandler:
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

    h_lib = _LlmHandler("/api/showcase/skills_library")
    handle_showcase_request(h_lib, "GET")
    assert h_lib.status == 200
    assert h_lib.payload["executable_skill_count"] == 6

    h_llm = _LlmHandler(
        "/api/showcase/terminal_llm_assistant",
        {"prompt_or_command": "Adaptuj vrstvy pre uma=0.72 temp=66.0 fps=26.0", "execute_safe": True},
    )
    handle_showcase_request(h_llm, "POST")
    assert h_llm.status == 200
    assert h_llm.payload["matched_skill"]["skill_id"] == "SKILL_DISPLAY_ADAPT_CALIBRATOR"
    assert h_llm.payload["execution_result"]["selected_modality"] == "WIREFRAME_SVG_ZERO_WEBGL"

    h_veto = _LlmHandler(
        "/api/showcase/terminal_llm_assistant",
        {"prompt_or_command": "echo ok; rm -rf /"},
    )
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_timeline_possibility_autoconfigurator_and_routes() -> None:
    auto_path = MODULE_PATH.parent / "timeline_possibility_autoconfigurator.py"
    tree = ast.parse(auto_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    mon = autoconfigure_possibilities_from_timeline(
        shortcut_sequence="1 -> 5 -> 1",
        target_goal="monetization_focus",
        uma_utilization=0.40,
    )
    assert mon["status"] == "OK"
    assert mon["vital_max_hp"] == 6
    assert mon["feasible_count"] == 6
    assert mon["pruned_count"] == 0
    assert mon["selected_possibility"]["possibility_id"] == "POSS_FUNNEL_CONVERSION_BURST"
    assert "powershell" in mon["configured_terminal_scripts"]

    # High UMA pressure prunes WebGL2 & moderate-overhead modalities and selects WIREFRAME_SVG_ZERO_WEBGL!
    hot = autoconfigure_possibilities_from_timeline(
        shortcut_sequence="2 -> 3 -> P",
        target_goal="balanced_auto",
        uma_utilization=0.73,
        ambient_temp_c=71.0,
        measured_fps=25.0,
    )
    assert hot["pruned_count"] >= 2
    assert any(p["prune_reason_code"] == "ERR_MODALITY_UMA_CEILING" for p in hot["pruned_possibilities"])
    assert hot["selected_possibility"]["config"]["modality"] == "WIREFRAME_SVG_ZERO_WEBGL"
    assert hot["selected_possibility"]["config"]["css_token_state"] == "B"

    with pytest.raises(ContractViolation):
        autoconfigure_possibilities_from_timeline(target_goal="INVALID_GOAL")

    with pytest.raises(ContractViolation):
        autoconfigure_possibilities_from_timeline(uma_utilization=0.82)

    gql = execute_graphql_preset_operation(
        "query { timelinePossibilityAutoconfig { autoconfigPlanId feasibleCount prunedCount selectedPossibility { possibilityId modality } } }"
    )
    assert gql["data"]["timelinePossibilityAutoconfig"]["feasibleCount"] == 6

    class _AutoHandler:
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

    h_get = _AutoHandler("/api/showcase/timeline_possibilities")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["feasible_count"] == 6

    h_post = _AutoHandler(
        "/api/showcase/timeline_possibilities",
        {"shortcut_sequence": "2 -> 3", "target_goal": "thermal_safe", "uma_utilization": 0.72, "measured_fps": 26.0},
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.payload["selected_possibility"]["possibility_id"] == "POSS_THERMAL_SAFE_5ZONE_SVG"

    h_veto = _AutoHandler("/api/showcase/timeline_possibilities", {"uma_utilization": 0.91})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_mortar_range_and_timeline_synchronized_bridge() -> None:
    bridge_path = MODULE_PATH.parent / "mortar_timeline_bridge.py"
    tree = ast.parse(bridge_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    synced = synchronize_mortar_range_with_timeline(
        origin_q=-2,
        origin_r=1,
        target_q=2,
        target_r=-1,
        muzzle_velocity_mps=36.0,
        shortcut_sequence="1 -> 2 -> 3 -> 5",
        loop_id="LOOP_HEX_RADIAL_DOCK",
        sync_duration_to_flight=True,
    )
    assert synced["status"] == "OK"
    assert synced["vital_max_hp"] == 6
    assert synced["mortar_ballistics"]["in_range"] is True
    assert synced["mortar_ballistics"]["flight_time_s"] > 3.0
    assert synced["timeline_coupling"]["derived_speed_scale"] > 1.0
    assert synced["timeline_coupling"]["keyframes_within_mortar_envelope"] == 4
    # Mid-flight keyframes must sit cleanly on non-zero parabolic altitude
    assert synced["synchronized_keyframes"][1]["ballistic_sync"]["arc_altitude_m"] > 0.0

    # Ballistic out-of-range veto (muzzle_velocity_mps=15.0 -> max_range ~22.9m < 78.1m)
    with pytest.raises(ContractViolation):
        synchronize_mortar_range_with_timeline(
            origin_q=-2,
            origin_r=1,
            target_q=2,
            target_r=-1,
            muzzle_velocity_mps=15.0,
            reject_out_of_range=True,
        )

    # Hex grid boundary veto (outside radius 3)
    with pytest.raises(ContractViolation):
        synchronize_mortar_range_with_timeline(origin_q=5, origin_r=0)

    gql = execute_graphql_preset_operation(
        "query { mortarTimelineSync { inRange rangeM maxTheoreticalRangeM flightTimeS derivedSpeedScale } }"
    )
    assert gql["data"]["mortarTimelineSync"]["inRange"] is True
    assert gql["data"]["mortarTimelineSync"]["derivedSpeedScale"] > 1.0

    class _MortarTlHandler:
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

    h_get = _MortarTlHandler("/api/showcase/mortar_timeline_sync")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["mortar_ballistics"]["in_range"] is True

    h_post = _MortarTlHandler(
        "/api/showcase/mortar_timeline_sync",
        {"origin_q": -1, "origin_r": 0, "target_q": 2, "target_r": -1, "muzzle_velocity_mps": 40.0},
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.payload["timeline_coupling"]["envelope_coverage_ratio"] == 1.0

    h_veto = _MortarTlHandler(
        "/api/showcase/mortar_timeline_sync",
        {"origin_q": -2, "origin_r": 1, "target_q": 2, "target_r": -1, "muzzle_velocity_mps": 12.0},
    )
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_shuffle_mod_ruleset_of_types_and_objects() -> None:
    shuf_path = MODULE_PATH.parent / "shuffle_mod_ruleset_engine.py"
    tree = ast.parse(shuf_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    cat = list_shuffle_rulesets()
    assert cat["ruleset_count"] == 11  # 5 core rulesets + 6 inserted Rubik orientation rulesets
    assert cat["object_pool_count"] >= 20
    assert cat["vital_max_hp"] == 6

    # Verify deterministic repeatability + rule invariants across all 5 rulesets
    for ruleset_entry in cat["rulesets"]:
        rid = ruleset_entry["ruleset_id"]
        r1 = run_ruleset_shuffle_mod(ruleset_id=rid, seed="alpha-77", draw_count=6)
        r2 = run_ruleset_shuffle_mod(ruleset_id=rid, seed="alpha-77", draw_count=6)
        assert [n["object_id"] for n in r1["shuffled_nodes"]] == [n["object_id"] for n in r2["shuffled_nodes"]]
        assert r1["rule_audit"]["rules_verified"] is True
        assert r1["geometry_audit"]["verified_zero_overlap"] is True
        # Exported shortcut sequence must compile cleanly inside asset_timeline_composer
        tl = compose_asset_timeline(shortcut_sequence=r1["generated_shortcut_sequence"])
        assert tl["total_keyframes"] == 6

    # Manual invariant check catches duplicate consecutive type and unguarded heavy units
    bad_dup = [
        ShuffleObjectItem("A1", "TYPE_AFFILIATE_OFFER", "affiliate", "A1", "1", "a.png", 1.0, False),
        ShuffleObjectItem("A2", "TYPE_AFFILIATE_OFFER", "affiliate", "A2", "1", "a.png", 1.0, False),
    ]
    with pytest.raises(ContractViolation):
        verify_shuffle_ruleset_invariants(bad_dup, SHUFFLE_RULESETS["RULESET_PARITY_ALTERNATE"])

    bad_heavy = [
        ShuffleObjectItem("B1", "TYPE_BIOME_ARENA", "game", "Biome", "2", "b.obj", 1.0, True),
        ShuffleObjectItem("A1", "TYPE_AFFILIATE_OFFER", "affiliate", "Offer", "1", "a.png", 1.0, False),
    ]
    with pytest.raises(ContractViolation):
        verify_shuffle_ruleset_invariants(bad_heavy, SHUFFLE_RULESETS["RULESET_MORTAR_SYNERGY_CAP"])

    with pytest.raises(ContractViolation):
        run_ruleset_shuffle_mod(ruleset_id="RULESET_UNKNOWN")

    gql = execute_graphql_preset_operation(
        "query { shuffleModRulesets { rulesetCount objectPoolCount rulesVerified shuffledItemCount } }"
    )
    assert gql["data"]["shuffleModRulesets"]["rulesetCount"] == 11
    assert gql["data"]["shuffleModRulesets"]["rulesVerified"] is True

    class _ShufHandler:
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

    h_get = _ShufHandler("/api/showcase/shuffle_mod")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["ruleset_count"] == 11

    h_post = _ShufHandler(
        "/api/showcase/shuffle_mod",
        {"ruleset_id": "RULESET_MORTAR_SYNERGY_CAP", "seed": "beta-99", "draw_count": 6},
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.payload["rule_audit"]["rules_verified"] is True

    h_veto = _ShufHandler("/api/showcase/shuffle_mod", {"uma_utilization": 0.90})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_pure_linux_whole_app_tune_and_runtime_finetuner() -> None:
    import gc

    tuner_path = MODULE_PATH.parent / "linux_runtime_tuner.py"
    tree = ast.parse(tuner_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    sh_path = tuner_path.parents[2] / "scripts" / "linux_tune_krystal.sh"
    assert sh_path.is_file()
    assert "\r\n" not in sh_path.read_text(encoding="utf-8")

    env = inspect_pure_linux_environment(run_live_wsl_probe=False)
    assert env["script_present"] is True

    orig_gc = gc.get_threshold()
    try:
        res = run_pure_linux_app_finetune(
            profile_id="LINUX_LOW_LATENCY_60HZ",
            benchmark_iterations=3,
            apply_runtime_gc=True,
            run_live_wsl_probe=False,
        )
        assert res["status"] == "OK"
        assert res["vital_max_hp"] == 6
        assert res["python_gc_tuning"]["applied_thresholds"] == list(LINUX_TUNE_PROFILES["LINUX_LOW_LATENCY_60HZ"].gc_thresholds)
        assert res["whole_app_benchmark"]["baseline"]["median_ms"] > 0.0
        assert res["whole_app_benchmark"]["finetuned"]["median_ms"] > 0.0
        assert "ExecStart=" in res["pure_linux_artifacts"]["systemd_unit"]
    finally:
        gc.set_threshold(*orig_gc)

    with pytest.raises(ContractViolation):
        run_pure_linux_app_finetune(profile_id="LINUX_INVALID")

    with pytest.raises(ContractViolation):
        run_pure_linux_app_finetune(uma_utilization=0.85)

    gql = execute_graphql_preset_operation(
        "query { linuxRuntimeTune { profileId baselineMedianMs finetunedMedianMs scriptPath } }"
    )
    assert gql["data"]["linuxRuntimeTune"]["profileId"] == "LINUX_LOW_LATENCY_60HZ"

    class _LinuxHandler:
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

    h_get = _LinuxHandler("/api/showcase/linux_runtime_tune")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["linux_environment"]["script_present"] is True

    h_post = _LinuxHandler(
        "/api/showcase/linux_runtime_tune",
        {"profile_id": "LINUX_BALANCED_UMA", "benchmark_iterations": 2, "apply_runtime_gc": True},
    )
    try:
        handle_showcase_request(h_post, "POST")
        assert h_post.status == 200
        assert h_post.payload["profile"]["profile_id"] == "LINUX_BALANCED_UMA"
    finally:
        gc.set_threshold(*orig_gc)

    h_veto = _LinuxHandler("/api/showcase/linux_runtime_tune", {"uma_utilization": 0.91})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_qualified_extension_discovery_and_topological_sorter() -> None:
    ext_path = MODULE_PATH.parent / "qualified_extension_sorter.py"
    tree = ast.parse(ext_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    disc = discover_available_extensions()
    assert disc["total_discovered"] == 8
    assert disc["present_on_disk_count"] == 8

    # Verify topological ordering holds across all 4 sort policies
    for policy in ("balanced_readiness", "low_uma_first", "linux_native_priority", "game_render_pipeline"):
        asm = qualify_and_sort_extensions(sort_policy=policy, uma_utilization=0.40, ambient_temp_c=64.0)
        assert asm["qualified_count"] == 8
        assert asm["disqualified_count"] == 0
        pos = {eid: idx for idx, eid in enumerate(asm["ordered_load_sequence"])}
        for entry in asm["qualified_extensions"]:
            for dep in entry["depends_on"]:
                assert pos[dep] < pos[entry["extension_id"]]

    # High thermal stress (73.0 C) disqualifies Blender (71 C) & Vulkan Power Nodes (72 C),
    # and transitively disqualifies Godot CMS Bridge (which depends on Vulkan Power Nodes)
    hot_asm = qualify_and_sort_extensions(uma_utilization=0.40, ambient_temp_c=73.0)
    disq_codes = {d["extension_id"]: d["reason_code"] for d in hot_asm["disqualified_extensions"]}
    assert disq_codes["EXT_BLENDER_CNC_LINK"] == "ERR_EXT_THERMAL_CAP"
    assert disq_codes["EXT_GODOT_VULKAN_POWER_NODES"] == "ERR_EXT_THERMAL_CAP"
    assert disq_codes["EXT_GODOT_CMS_BRIDGE"] == "ERR_EXT_DEPENDENCY_DISQUALIFIED"

    # Strict trust gate disqualifies COMMUNITY_AUDIT_REQUIRED extensions
    strict_asm = qualify_and_sort_extensions(allow_audit_required=False)
    assert any(d["extension_id"] == "EXT_VSCODE_COPILOT_BRIDGE" and d["reason_code"] == "ERR_EXT_TRUST_GATE" for d in strict_asm["disqualified_extensions"])

    # Cycle detection gate
    cyc = [
        ExtensionDescriptor("E1", "E1", "core_bridge", "x", ("linux",), ("E2",), 0.01, 75.0, "CORE_SIGNED", 50, ""),
        ExtensionDescriptor("E2", "E2", "core_bridge", "y", ("linux",), ("E1",), 0.01, 75.0, "CORE_SIGNED", 50, ""),
    ]
    with pytest.raises(ContractViolation):
        qualify_and_sort_extensions(custom_descriptors=cyc)

    gql = execute_graphql_preset_operation(
        "query { qualifiedExtensionsAssembly { assemblyId qualifiedCount disqualifiedCount orderedLoadSequence } }"
    )
    assert gql["data"]["qualifiedExtensionsAssembly"]["qualifiedCount"] == 8

    class _ExtHandler:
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

    h_disc = _ExtHandler("/api/showcase/qualified_extensions?discover=1")
    handle_showcase_request(h_disc, "GET")
    assert h_disc.status == 200
    assert h_disc.payload["present_on_disk_count"] == 8

    h_post = _ExtHandler(
        "/api/showcase/qualified_extensions",
        {"sort_policy": "low_uma_first", "uma_utilization": 0.42, "ambient_temp_c": 73.0},
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.payload["disqualified_count"] >= 3

    h_veto = _ExtHandler("/api/showcase/qualified_extensions", {"uma_utilization": 0.90})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_rubik_cube_group_patterns_procedural_variations_and_ruleset_insertion() -> None:
    rb_path = MODULE_PATH.parent / "rubiks_cube_pattern_ruleset.py"
    tree = ast.parse(rb_path.read_text(encoding="utf-8"))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0

    # Exact group order & parity mathematical verification
    superflip_moves = list_rubik_pattern_templates()["templates"][1]["moves"]
    cube = RubiksCubeGroupSimulator()
    cube.apply_moves(superflip_moves)
    inv_sf = cube.verify_group_invariants()
    assert inv_sf["valid_cube_invariants"] is True
    assert inv_sf["total_flipped_edges"] == 12
    # Applying order-2 Superflip a second time returns strictly to solved identity
    cube.apply_moves(superflip_moves)
    assert all(all(tile == face for tile in cube.faces[face]) for face in cube.faces)

    # Verify all 24 chiral SO(3) cube orientations yield 24 distinct face-center projections
    from projects.last_tribe_vulkan_hybrid_showcase.rubiks_cube_pattern_ruleset import _SO3_24_PATHS
    seen_centers = set()
    for rot in _SO3_24_PATHS:
        rc = RubiksCubeGroupSimulator()
        if rot:
            rc.apply_moves(rot)
        assert rc.verify_group_invariants()["valid_cube_invariants"] is True
        seen_centers.add(tuple(rc.faces[f][4] for f in ("U", "R", "F", "D", "L", "B")))
    assert len(seen_centers) == 24

    # Illegal single-corner twist must raise ContractViolation (ERR_RUBIK_PARITY_INVARIANT)
    broken = RubiksCubeGroupSimulator()
    broken.faces["U"][8], broken.faces["R"][0], broken.faces["F"][2] = (
        broken.faces["R"][0],
        broken.faces["F"][2],
        broken.faces["U"][8],
    )
    with pytest.raises(ContractViolation):
        broken.verify_group_invariants()

    # Inserted Rubik rulesets must execute inside Shuffle Mod cleanly
    assert len(INSERTED_RUBIK_RULESET_IDS) == 6
    shuf_from_rubik = run_ruleset_shuffle_mod(
        ruleset_id="RULESET_RUBIK_CHECKERBOARD_PARITY",
        seed="rubik-chk-1",
        draw_count=4,
    )
    assert shuf_from_rubik["rule_audit"]["rules_verified"] is True

    # Procedural variations simulation & algorithmic analysis
    sim = analyze_rubik_procedural_variations(template_id="RUBIK_CHECKERBOARD_P2", orientation_index=7, variation_count=4)
    assert sim["cube_invariants"]["valid_cube_invariants"] is True
    assert sim["geometry_audit"]["verified_zero_overlap"] is True
    assert len(sim["variations"]) == 4
    assert sim["linked_shuffle_preview"]["ruleset_id"] == "RULESET_RUBIK_CHECKERBOARD_PARITY"

    with pytest.raises(ContractViolation):
        analyze_rubik_procedural_variations(orientation_index=24)

    with pytest.raises(ContractViolation):
        analyze_rubik_procedural_variations(custom_moves="Q2 X_BAD")

    gql = execute_graphql_preset_operation(
        "query { rubikPatternSimulation { templateId validCubeInvariants flippedEdges variationCount } }"
    )
    assert gql["data"]["rubikPatternSimulation"]["validCubeInvariants"] is True
    assert gql["data"]["rubikPatternSimulation"]["flippedEdges"] == 12

    class _RubikHandler:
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

    h_get = _RubikHandler("/api/showcase/rubik_patterns")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["template_count"] == 6
    assert h_get.payload["so3_orientation_count"] == 24

    h_post = _RubikHandler(
        "/api/showcase/rubik_patterns",
        {"template_id": "RUBIK_CUBE_IN_A_CUBE", "orientation_index": 5, "variation_count": 4},
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.payload["linked_shuffle_preview"]["ruleset_id"] == "RULESET_RUBIK_CUBE_IN_CUBE_NEST"

    h_veto = _RubikHandler("/api/showcase/rubik_patterns", {"custom_moves": "BAD_MOVE"})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_main_perception_synthesizer_5tier_display_and_routes() -> None:
    """Verify Main Perception Synthesizer 5-tier HUD projection, zero bare asserts, GraphQL, and HTTP routes."""
    mod_path = Path("projects/last_tribe_vulkan_hybrid_showcase/main_perception_synthesizer.py")
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Found bare assert lines: {bare_asserts}"

    # 1. Nominal 5-tier synthesis
    res = synthesize_main_perception_display(
        uma_utilization=0.44,
        ambient_temp_c=64.0,
        muzzle_velocity_mps=36.0,
        zero_bloat_mode=False,
    )
    assert res["status"] == "OK"
    assert res["vital_max_hp"] == 6
    assert res["projection_invariant"] == "Render(S) != S"
    assert res["tier_1_spine"]["css_token_state"] == "A"
    assert res["tier_1_spine"]["zero_gpu_bloat"] is False
    assert res["tier_3_hex_perception_grid"]["hex_count"] == 37
    assert res["tier_3_hex_perception_grid"]["in_dome_hex_count"] >= 1
    slots_by_key = {s["key"]: s["state"] for s in res["tier_5_skill_slots"]}
    assert slots_by_key == {"Q": "READY", "W": "READY", "E": "READY", "R": "READY"}

    # 2. Mortar precondition lock at low muzzle velocity
    low_vel = synthesize_main_perception_display(
        mortar_origin_q=-2,
        mortar_origin_r=1,
        mortar_target_q=2,
        mortar_target_r=-1,
        muzzle_velocity_mps=12.0,
    )
    low_vel_slots = {s["key"]: s["state"] for s in low_vel["tier_5_skill_slots"]}
    assert low_vel["tier_2_bot_input_tensors"]["mortar_in_range"] is False
    assert low_vel_slots["W"] == "PRECONDITION_LOCKED"

    # 3. Hysteretic Zero-GPU-Bloat State B + hardware veto at UMA=0.73 (< 0.78 ceiling)
    state_b = synthesize_main_perception_display(
        uma_utilization=0.73,
        ambient_temp_c=64.0,
        zero_bloat_mode=False,
    )
    assert state_b["tier_1_spine"]["css_token_state"] == "B"
    assert state_b["tier_1_spine"]["zero_gpu_bloat"] is True
    assert state_b["tier_1_spine"]["render_flags"]["webgl_contexts"] == 0
    assert state_b["tier_1_spine"]["render_flags"]["box_shadow"] is False
    state_b_slots = {s["key"]: s["state"] for s in state_b["tier_5_skill_slots"]}
    assert state_b_slots["W"] == "HARDWARE_VETOED"
    assert state_b_slots["R"] == "HARDWARE_VETOED"

    # 4. Constitutional ContractViolation vetoes (Delta S == 0)
    with pytest.raises(ContractViolation):
        synthesize_main_perception_display(uma_utilization=0.85)
    with pytest.raises(ContractViolation):
        synthesize_main_perception_display(vital_hp=9)

    # 5. GraphQL resolver integration
    from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
        execute_graphql_preset_operation,
    )
    gql = execute_graphql_preset_operation(
        "query { mainPerceptionDisplay { status breadcrumb hexCount usableFrames zeroGpuBloat } }"
    )
    assert gql["data"]["mainPerceptionDisplay"]["status"] == "OK"
    assert gql["data"]["mainPerceptionDisplay"]["hexCount"] == 37
    assert "LOST_HEAVEN_TATRY" in gql["data"]["mainPerceptionDisplay"]["breadcrumb"]

    # 6. HTTP GET, POST, and 400 ContractViolation route checks
    class _PerceptionHandler:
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

    h_get = _PerceptionHandler("/api/showcase/main_perception?zero_bloat=1")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["tier_1_spine"]["zero_gpu_bloat"] is True
    assert h_get.payload["tier_3_hex_perception_grid"]["hex_count"] == 37

    h_post = _PerceptionHandler(
        "/api/showcase/main_perception",
        {"rubik_template_id": "RUBIK_CHECKERBOARD_P2", "rubik_orientation_index": 3, "uma_utilization": 0.44},
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.payload["tier_2_bot_input_tensors"]["rubik_orientation_so3"] == 3

    h_veto = _PerceptionHandler("/api/showcase/main_perception", {"uma_utilization": 0.85})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0


def test_user_interaction_dialog_system_layers_variations_and_routes() -> None:
    """Verify UX Best-Practices Interaction Dialog summarizing L0-L8 layers, inspected variation assets, and timeline adoption."""
    mod_path = Path("projects/last_tribe_vulkan_hybrid_showcase/user_interaction_dialog_system.py")
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Found bare assert lines: {bare_asserts}"

    # 1. Nominal preview inspection
    res = synthesize_user_interaction_dialog(
        adoption_policy="balanced_all_layers",
        rubik_template_id="RUBIK_SUPERFLIP",
        uma_utilization=0.44,
        commit_adoption=False,
    )
    assert res["status"] == "OK"
    assert res["projection_invariant"] == "Render(S) != S"
    assert res["mutation_mode"] == "PREVIEW_ONLY"
    assert res["delta_s_on_cancel"] == 0
    assert res["vital_max_hp"] == 6
    assert len(res["best_practices"]) == 5
    assert res["layer_summary"]["total_layers"] == 9
    assert len(res["layer_summary"]["layers"]) == 9
    assert len(res["inspected_variation_assets"]) == 4
    assert res["timeline_adoption"]["zero_lane_overlap"] is True
    assert res["timeline_adoption"]["total_duration_s"] > 0

    # 2. State B Zero-Bloat eco timeline adoption at UMA 0.72
    eco = synthesize_user_interaction_dialog(
        adoption_policy="zero_bloat_low_uma",
        uma_utilization=0.72,
        commit_adoption=False,
    )
    assert eco["css_token_state"] == "B"
    assert eco["zero_gpu_bloat"] is True
    assert eco["inspected_variation_assets"][0]["inspection_verdict"] == "DEFER_TO_WIREFRAME_STATE_B"
    assert eco["timeline_adoption"]["adopted_shortcut_sequence"].endswith("-> H")

    # 3. Custom variation selection & ContractViolation vetoes (Delta S == 0)
    custom = synthesize_user_interaction_dialog(
        adoption_policy="custom_selection",
        selected_variation_indices=[1, 3],
        commit_adoption=True,
    )
    assert custom["mutation_mode"] == "COMMITTED"
    assert custom["timeline_adoption"]["selected_variation_indices"] == [1, 3]

    with pytest.raises(ContractViolation):
        synthesize_user_interaction_dialog(adoption_policy="custom_selection", selected_variation_indices=[])
    with pytest.raises(ContractViolation):
        synthesize_user_interaction_dialog(uma_utilization=0.85)
    with pytest.raises(ContractViolation):
        synthesize_user_interaction_dialog(vital_hp=9)

    # 4. GraphQL summary
    from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
        execute_graphql_preset_operation,
    )
    gql = execute_graphql_preset_operation(
        "query { interactionDialogSummary { status totalLayers inspectedVariationCount zeroLaneOverlap bestPracticeCount } }"
    )
    assert gql["data"]["interactionDialogSummary"]["status"] == "OK"
    assert gql["data"]["interactionDialogSummary"]["totalLayers"] == 9
    assert gql["data"]["interactionDialogSummary"]["inspectedVariationCount"] == 4
    assert gql["data"]["interactionDialogSummary"]["zeroLaneOverlap"] is True
    assert gql["data"]["interactionDialogSummary"]["bestPracticeCount"] == 5

    # 5. HTTP GET, POST commit, and 400 ContractViolation route checks
    class _DialogHandler:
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

    h_get = _DialogHandler("/api/showcase/interaction_dialog?policy=max_entropy_showcase")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.payload["mutation_mode"] == "PREVIEW_ONLY"
    assert h_get.payload["timeline_adoption"]["adoption_policy"] == "max_entropy_showcase"

    h_post = _DialogHandler(
        "/api/showcase/interaction_dialog",
        {
            "adoption_policy": "custom_selection",
            "selected_variation_indices": [0, 2],
            "commit_adoption": True,
        },
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.payload["mutation_mode"] == "COMMITTED"
    assert len(h_post.payload["timeline_adoption"]["keyframes"]) == 3

    h_veto = _DialogHandler("/api/showcase/interaction_dialog", {"adoption_policy": "custom_selection"})
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.payload["delta_s"] == 0
