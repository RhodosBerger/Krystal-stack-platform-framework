import ast
import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest

from krystal_kernel.constants import VITAL_MAX_HP, ContractViolation
from krystal_web_hub.server import KrystalHubHandler
from krystal_kernel.intel_vulkan_concurrent_process_sorter import (
    ConcurrentIntelVulkanProcessSorter,
    HardwareProcessTask,
)
from projects.last_tribe_vulkan_hybrid_showcase.showcase_engine import (
    AccelerationCalibrationLoop,
    BackOfficeManagerAndLoreAuditScaler,
    BranchAlignmentDebugger,
    DevToolsTelemetryPromptSynthesizer,
    FrameRateSynchronizedScenarioGenerator,
    GoogleMapsArLocationGenerator,
    IsomorphicContextMultiModalProjector,
    KMTTM_PARAMETER_COUNT,
    KrystalMultiLayerShowcasePipeline,
    KrystalMultiTensorTacticalModel,
    LocalComputeUtilizationPredictor,
    OptimalPreRenderParabolaSelector,
    PersistentSceneMemoryGenerator,
    STEPWISE_UX_GAME_MECHANICS_SEQUENCE,
    SovereignScenarioAndDlcHorizonEngine,
    SpatialDirectiveSpec,
    UnthrottledGoCoreObserverAndArCorpusBridge,
)
from scripts.build_hybrid_community_edition import REPO_ROOT, build_hybrid_community_repository


def test_strict_separation_and_concurrent_intel_vulkan_sorter() -> None:
    audit = BranchAlignmentDebugger.audit_workspace_and_branches()
    assert audit["vital_max_hp"] == 6
    assert audit["separation_clean"] is True
    assert audit["godot_addons_present"] is True
    assert audit["babylon_extensions_present"] is True

    sorter = ConcurrentIntelVulkanProcessSorter()
    tasks = [
        HardwareProcessTask("t_render", "RENDER_PASS", 131072, 4000, "VULKAN_POWER_PROFILE"),
        HardwareProcessTask("t_npu_cv", "INFERENCE_INT8", 32768, 3000, "NPU_OPENVINO"),
        HardwareProcessTask("t_l1d_ast", "AST_CONTROL", 4096, 2500, "CPU_AVX512"),
        HardwareProcessTask("t_opencl", "COMPUTE_SHADER", 65536, 5000, "OPENCL_CLVK"),
    ]
    res = sorter.sort_and_assign_lanes(tasks, uma_utilization=0.35, scanout_active=False, npu_available=True)
    assert res["vital_max_hp"] == 6
    assert res["ordered_schedule"][0]["task_id"] == "t_l1d_ast"


def test_rebranded_kmttm_16d_and_local_compute_utilization_predictor() -> None:
    d = SpatialDirectiveSpec("DIR_KMTTM", "DEMO_01_PVP", "crystal", "border", 101, 3, 140.0, 6, 8192, 0.31, 11.4, 1.8)
    eval_res = KrystalMultiTensorTacticalModel.evaluate_and_calibrate(d, bonus_tier=3)

    assert eval_res["model_brand"] == "KMTTM-16D (Krystal Multi-Tensor Tactical Model)"
    assert eval_res["parameter_dimension"] == 16
    assert KMTTM_PARAMETER_COUNT == 16
    assert len(eval_res["sample_16d_vector"]) == 16
    metrics = eval_res["calibration_metrics"]
    assert metrics["kmttm_calibrated_brier"] < metrics["uncalibrated_baseline_brier"]
    assert metrics["kmttm_calibrated_ece"] < metrics["uncalibrated_baseline_ece"]

    local_pred = LocalComputeUtilizationPredictor.predict_local_requirements(target_fps=120, active_pvp_arenas=1)
    assert len(local_pred["profiles"]) == 3
    for prof in local_pred["profiles"]:
        assert prof["fits_48kb_l1d_cache"] is True
        assert prof["under_078_uma_constitutional_cap"] is True
        assert prof["total_local_ram_footprint_mb"] < 350.0


def test_google_maps_ar_calibration_loop_and_backoffice_scaler(tmp_path: Path) -> None:
    gen = PersistentSceneMemoryGenerator(db_path=tmp_path / "scenes.sqlite3")
    ar_loc = GoogleMapsArLocationGenerator.transform_city_to_ar_location(
        city_key="bratislava_castle_danube",
        dihedral_folds_n=6,
        memory_gen=gen,
    )
    assert ar_loc["vital_max_hp"] == 6
    assert ar_loc["dihedral_symmetry_group"] == "D_6"
    assert ar_loc["buildings_transformed"] >= 4
    assert ar_loc["synthesized_mesh_vertices"] > 0
    assert len(gen.recall_stored_scenes()) == 1

    log_file = tmp_path / "cal_trace.jsonl"
    loop_res = AccelerationCalibrationLoop.run_stepwise_loop(steps=4, log_path=log_file)
    assert loop_res["steps_executed"] == 4
    assert log_file.is_file()
    assert len(log_file.read_text(encoding="utf-8").splitlines()) == 4

    bo = BackOfficeManagerAndLoreAuditScaler.scale_user_inputs_for_backoffice(
        [
            {"action": "PLAY_CARD", "wave_disturbance_delta_psi": 0.10, "uma_utilization": 0.30, "owned_dlc": "DLC_00_BASE_CANONICAL_WAVE", "quest_archetype": "ARCH_01_OHM_IMPEDANCE_BRIDGE", "ar_city_key": "bratislava_castle_danube"},
            {"action": "UNDO_TURN", "wave_disturbance_delta_psi": 0.65, "uma_utilization": 0.38, "owned_dlc": "DLC_02_SCHISM_ARCHIPELAGO_PACK", "quest_archetype": "ARCH_04_MORTAR_OVERHANG_BREACH"},
        ]
    )
    assert bo["manager_kpi_summary"]["ar_geospatial_sessions"] == 1
    assert bo["manager_kpi_summary"]["reversible_undo_actions_zero_cost"] == 1
    assert bo["lore_quest_auditor_summary"]["trademark_sovereignty_clean"] is True


def test_standalone_pod_go_observer_and_pipeline(tmp_path: Path) -> None:
    gen = PersistentSceneMemoryGenerator(db_path=tmp_path / "scenes2.sqlite3")
    d = SpatialDirectiveSpec("DIR_SDF", "DEMO_04_SDF", "toxic", "altar", 404, 4, 92.0, 9, 131072, 0.46, 12.4, 1.9, True, True)
    extracted = gen.generate_and_memorize_scene(d)

    fps_gen = FrameRateSynchronizedScenarioGenerator(gen)
    paced_120 = fps_gen.synthesize_into_engine_refresh_rate(refresh_hz=120, mission_seed=77)
    assert paced_120["standalone_pod_ready"] is True

    go_obs = UnthrottledGoCoreObserverAndArCorpusBridge.scrape_isolated_telemetry_snapshot()
    assert go_obs["go_core_execution_mode"] == "UNTHROTTLED_ZERO_LOCK_RING_PRODUCER"

    proj = IsomorphicContextMultiModalProjector.project_same_context_across_modes(extracted)
    assert "TLACENY" in proj["tabletop_demo_modes"]

    parabola = OptimalPreRenderParabolaSelector.select_encompassing_parabola(48.0, 42.0)
    assert parabola["selected_parabola"]["parabola_id"] == "PARABOLA_B_GOLDEN_PRERENDER"

    out = KrystalMultiLayerShowcasePipeline(db_path=tmp_path / "pipe.sqlite3").execute_full_pipeline()
    assert out["model_brand"] == "KMTTM-16D"
    assert len(STEPWISE_UX_GAME_MECHANICS_SEQUENCE) == 8

    synth = DevToolsTelemetryPromptSynthesizer.synthesize_llm_microprompt({"fps": 60.0})
    assert "KR-MICROPROMPT v1" in synth["token_efficient_microprompt"]


def test_contracts_trademark_sovereignty_and_zero_bare_asserts(tmp_path: Path) -> None:
    bad = SpatialDirectiveSpec("BAD", "DEMO_01", "crystal", "base", 1, 3, 120.0, 4, 4096, 0.85, 10.0, 2.0)
    with pytest.raises(ContractViolation):
        KrystalMultiTensorTacticalModel.evaluate_and_calibrate(bad)

    prod_files = [
        REPO_ROOT / "krystal_kernel" / "intel_vulkan_concurrent_process_sorter.py",
        REPO_ROOT / "projects" / "last_tribe_vulkan_hybrid_showcase" / "showcase_engine.py",
        REPO_ROOT / "projects" / "last_tribe_vulkan_hybrid_showcase" / "wsl_gnome_pod_daemon.py",
        REPO_ROOT / "scripts" / "build_hybrid_community_edition.py",
    ]
    for path in prod_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    comm = build_hybrid_community_repository(output_dir=tmp_path / "comm_repo")
    assert comm["curated_files_count"] == 28
    compendium_text = (REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/GAME_DESIGN_AND_BUILDS_COMPENDIUM.md").read_text(encoding="utf-8")
    ip_compendium = SovereignScenarioAndDlcHorizonEngine.verify_trademark_sovereignty(compendium_text)
    assert ip_compendium["sovereign_ip_clean"] is True

    godot_gd = (REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/scenes/ReactivePvpArena.gd").read_text(encoding="utf-8")
    godot_tscn = (REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/scenes/ReactivePvpArena.tscn").read_text(encoding="utf-8")
    assert "mm.instance_count = 37" in godot_gd
    assert "undo_turn_delta_s_zero" in godot_gd
    assert "HexArchipelagoMultiMesh" in godot_tscn
    assert SovereignScenarioAndDlcHorizonEngine.verify_trademark_sovereignty(godot_gd)["sovereign_ip_clean"] is True


def test_sprint_s1_mission_control_hub_endpoints_ephemeral_port() -> None:
    server = HTTPServer(("127.0.0.1", 0), KrystalHubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/showcase/status", timeout=5.0) as resp:
            status_data = json.loads(resp.read().decode("utf-8"))
        assert status_data["status"] == "OK"
        assert status_data["vital_max_hp"] == 6
        assert status_data["branch_audit"]["separation_clean"] is True

        with urllib.request.urlopen(f"{base}/api/showcase/pvp_step?tribe=crystal&bonus_tier=3&uma=0.33", timeout=5.0) as resp:
            pvp_data = json.loads(resp.read().decode("utf-8"))
        assert pvp_data["kmttm_16d"]["parameter_dimension"] == 16
        assert pvp_data["frame_paced_scenario"]["standalone_pod_ready"] is True

        with urllib.request.urlopen(f"{base}/api/showcase/gmaps_ar?city=praha_old_town&folds=8", timeout=5.0) as resp:
            ar_data = json.loads(resp.read().decode("utf-8"))
        assert ar_data["ar_location_id"] == "AR_LOC_PRAHA_OLD_TOWN_D8"
        assert ar_data["dihedral_symmetry_group"] == "D_8"

        bo_req = urllib.request.Request(
            f"{base}/api/showcase/backoffice",
            data=json.dumps(
                {
                    "vital_max_hp": 6,
                    "events": [
                        {"action": "PLAY_CARD", "wave_disturbance_delta_psi": 0.14, "uma_utilization": 0.30, "ar_city_key": "bratislava_castle_danube"}
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(bo_req, timeout=5.0) as resp:
            bo_data = json.loads(resp.read().decode("utf-8"))
        assert bo_data["status"] == "OK"
        assert bo_data["lore_quest_auditor_summary"]["trademark_sovereignty_clean"] is True

        with urllib.request.urlopen(f"{base}/api/showcase/pod_daemon?uma=0.32&gear=3", timeout=5.0) as resp:
            pod_data = json.loads(resp.read().decode("utf-8"))
        assert pod_data["status"] == "OK"
        assert pod_data["vital_max_hp"] == 6
        assert pod_data["ar_ml_corpus_snapshot"]["calibration_trace_samples"] >= 3
        assert pod_data["go_core_probe"]["mode"] in ("LIVE_GO_CORE_UNTHROTTLED", "SANDBOX_FALLBACK_LOCK_FREE")

        # Constitutional Delta S = 0 negative test (vital_max_hp != 6 -> HTTP 400 VETO)
        bad_req = urllib.request.Request(
            f"{base}/api/showcase/calibration_loop",
            data=json.dumps({"steps": 3, "vital_max_hp": 9}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5.0)
        assert exc_info.value.code == 400
        exc_info.value.close()

        # Benchmark Godot 4 + Mortar + Stepwise Hex + LLM Lore-Quest endpoint
        with urllib.request.urlopen(
            f"{base}/api/showcase/mortar_hex_benchmark?oq=-2&or=1&tq=2&tr=-1&biome=GLACIER",
            timeout=10.0,
        ) as resp:
            bench_data = json.loads(resp.read().decode("utf-8"))
        assert bench_data["status"] == "OK"
        assert bench_data["template_id"] == "KRYSTAL_GODOT4_MORTAR_HEX_BENCHMARK_V1"
        assert bench_data["hex_stepwise_plan"]["step_count"] == 4
        assert bench_data["mortar_targeting_design"]["in_range"] is True
        assert bench_data["mortar_targeting_design"]["ballistic_solution"]["high_arc_mortar"]["elevation_deg"] >= 45.0
        assert bench_data["llm_lore_quest_sample"]["llm_runtime_probe"]["executed"] is True

        chat_req = urllib.request.Request(
            f"{base}/api/showcase/chatbot",
            data=json.dumps({"query": "Vysvetli mortar a XERJ tenzor", "biome": "GLACIER", "uma_utilization": 0.34, "vital_max_hp": 6}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(chat_req, timeout=10.0) as resp:
            chat_data = json.loads(resp.read().decode("utf-8"))
        assert chat_data["status"] == "OK"
        assert chat_data["vital_max_hp"] == 6
        assert len(chat_data["active_capabilities"]) == 4
        assert chat_data["telemetry"]["weight_fingerprint"]

        for route in (
            "/api/showcase/knowledge_segments",
            "/api/showcase/enemy_strategy?pq=-2&pr=0&eq=2&er=0",
            "/api/showcase/pattern_io?system=OHM_CONDUIT_SURGE&q=0&r=0",
            "/api/showcase/synthesis_diff?tribe=crystal&tile=m5_s0",
        ):
            with urllib.request.urlopen(f"{base}{route}", timeout=5.0) as resp:
                ep_data = json.loads(resp.read().decode("utf-8"))
            assert ep_data["status"] == "OK"
            assert ep_data["vital_max_hp"] == 6

        with urllib.request.urlopen(f"{base}/api/showcase/webgl2_arena", timeout=5.0) as resp:
            html_payload = resp.read().decode("utf-8")
        assert "Krystal-Stack Sovereign WebGL2 3D Arena" in html_payload

        ft_req = urllib.request.Request(
            f"{base}/api/showcase/full_turn_pipeline",
            data=json.dumps({"tribe": "crystal", "tile_id": "m5_s0", "biome": "TOXIC_SWAMP", "uma_utilization": 0.36}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(ft_req, timeout=10.0) as resp:
            ft_data = json.loads(resp.read().decode("utf-8"))
        assert ft_data["status"] == "OK"
        assert ft_data["vital_max_hp"] == 6
        assert ft_data["synthesis"]["mf2_ohm_hypertransport_192b"]["frame_bytes_total"] == 192
        assert ft_data["knowledge_receipt"]["status"] == "OK"

        with urllib.request.urlopen(f"{base}/api/showcase/scene_compositor?market=MARKET_DARK_FANTASY_DUNGEON&turn=3", timeout=5.0) as resp:
            sc_data = json.loads(resp.read().decode("utf-8"))
        assert sc_data["status"] == "OK"
        assert sc_data["compositor"]["hierarchy"]["H2_shader_protocol"]["crevice_ao"] == 0.92
        assert sc_data["frontier"]["new_tiles_count"] == 7

        with urllib.request.urlopen(f"{base}/api/showcase/chunks_and_characters?tiles=70&scale=1.60", timeout=5.0) as resp:
            chk_data = json.loads(resp.read().decode("utf-8"))
        assert chk_data["status"] == "OK"
        assert chk_data["chunk_count"] == 10
        assert len(chk_data["multi_surface_layers"]) == 3
        assert len(chk_data["combat_sector_slots"]) == 4

        with urllib.request.urlopen(f"{base}/api/showcase/godot_asset?name=acid_slime.obj", timeout=5.0) as resp:
            obj_text = resp.read().decode("utf-8")
        assert "v " in obj_text and "f " in obj_text

        with urllib.request.urlopen(f"{base}/api/showcase/godot_asset?name=cc0_kaykit_knight.obj", timeout=5.0) as resp:
            knight_obj = resp.read().decode("utf-8")
        assert "v " in knight_obj and "f " in knight_obj and len(knight_obj) > 50_000

        with urllib.request.urlopen(f"{base}/api/showcase/godot_asset?name=build_aghanim_gyro_staff.obj", timeout=5.0) as resp:
            staff_obj = resp.read().decode("utf-8")
        assert "o build_aghanim_gyro_staff" in staff_obj and "f " in staff_obj

        with urllib.request.urlopen(
            f"{base}/api/showcase/hero_builds?category=AGI&build=BUTTERFLY_CARRY", timeout=5.0
        ) as resp:
            hb_data = json.loads(resp.read().decode("utf-8"))
        assert hb_data["status"] == "OK"
        assert hb_data["vital_max_hp"] == 6
        assert hb_data["character_asset"]["obj_file"] == "cc0_kaykit_rogue_hooded.obj"
        assert hb_data["build"]["attachment_objs"] == ["build_butterfly_twin_glaives.obj"]

        with urllib.request.urlopen(
            f"{base}/api/showcase/minecraft_biome_growth?sophistication=9&incoming=3", timeout=5.0
        ) as resp:
            mc_data = json.loads(resp.read().decode("utf-8"))
        assert mc_data["status"] == "OK"
        assert mc_data["vital_max_hp"] == 6
        assert mc_data["hex_grid_sides"] == 6
        assert mc_data["npc_per_polygon_capacity"] == 3
        assert mc_data["recommended_combat_scale"] == 1.85
        assert mc_data["growth_points_added"] >= 6
        assert len(mc_data["new_chunks_created"]) >= 1

        for extra_route in (
            "/api/showcase/display_layout?padding=0.08&margin=0.16&scale=2.08",
            "/api/showcase/predictive_channel?event=MORTAR_VOLLEY&iter=2",
            "/api/showcase/art_director_modes",
            "/api/showcase/combinatorics_transition?sb=GLACIER&db=TOXIC_SWAMP",
            "/api/showcase/sims_llm_dialogue?speaker=STR_KNIGHT&interaction=SHARE_CRYSTAL_MANA",
            "/api/showcase/aaa_pipeline?cycle=2&fps=60",
            "/api/showcase/compile_prompt_scene?prompt=AAA+Dota+birds-eye+lush+forest+arena",
            "/api/showcase/adventure_movement_micro?q=1&r=-1&mode=BLINK_LEAP",
            "/api/showcase/semaphore_and_uma_scaler?phase=LIGHT_DISPLAY_ONLY&duty=0.20",
        ):
            with urllib.request.urlopen(f"{base}{extra_route}", timeout=5.0) as resp:
                xr = json.loads(resp.read().decode("utf-8"))
            assert xr["status"] == "OK"
            assert xr["vital_max_hp"] == 6
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_godot_mortar_hex_benchmark_template_and_invariants() -> None:
    from projects.last_tribe_vulkan_hybrid_showcase.godot_mortar_benchmark_template import (
        HexStepwiseMortarBenchmarkTemplate,
    )

    res = HexStepwiseMortarBenchmarkTemplate.evaluate_benchmark_turn(
        origin_q=-2, origin_r=1, target_q=1, target_r=0, biome="TOXIC_SWAMP", tribe="crystal"
    )
    assert res["vital_max_hp"] == 6
    assert res["active_preset"]["preset_id"] == "PRESET_INTEL_UMA_24GB_120HZ"
    assert res["hex_stepwise_plan"]["reachable_this_turn"] is True
    assert len(res["mortar_targeting_design"]["parabolic_arc_samples"]) == 13
    assert res["godot_template_contract"]["script_present"] is True
    assert res["godot_template_contract"]["scene_present"] is True

    ultra_low = HexStepwiseMortarBenchmarkTemplate.evaluate_benchmark_turn(
        preset_id="PRESET_ULTRA_LOW_WEB_SVG", origin_q=-1, origin_r=0, target_q=1, target_r=0
    )
    assert ultra_low["active_preset"]["target_fps"] == 30
    assert ultra_low["llm_lore_quest_sample"]["llm_runtime_probe"]["executed"] is False

    # Negative bounds / UMA veto / unknown preset -> ContractViolation (Delta S = 0)
    with pytest.raises(ContractViolation):
        HexStepwiseMortarBenchmarkTemplate.evaluate_benchmark_turn(uma_utilization=0.82)
    with pytest.raises(ContractViolation):
        HexStepwiseMortarBenchmarkTemplate.evaluate_benchmark_turn(target_q=9, target_r=0)
    with pytest.raises(ContractViolation):
        HexStepwiseMortarBenchmarkTemplate.evaluate_benchmark_turn(preset_id="NONEXISTENT_PRESET")

    tpl_path = REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/godot_mortar_benchmark_template.py"
    tree = ast.parse(tpl_path.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    gd_text = (
        REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/templates/KrystalMortarHexBenchmarkTemplate.gd"
    ).read_text(encoding="utf-8")
    assert "solve_high_arc_mortar" in gd_text
    assert "plan_stepwise_path" in gd_text
    assert SovereignScenarioAndDlcHorizonEngine.verify_trademark_sovereignty(gd_text)["sovereign_ip_clean"] is True


def test_krystal_installer_it_profiles_and_branding(tmp_path: Path) -> None:
    from scripts.install_krystal_benchmark import run_installer

    installer_path = REPO_ROOT / "scripts/install_krystal_benchmark.py"
    tree = ast.parse(installer_path.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    report = run_installer(
        preset_id="PRESET_LAPTOP_8GB_WEBGL2",
        components=["core", "showcase", "godot", "redis", "nextcloud"],
        venv_dir=tmp_path / ".venv",
        dry_run=True,
        verify=True,
    )
    assert report["status"] == "OK"
    assert report["project_brand"] == "Krystal-Stack Path Game"
    assert report["vital_max_hp"] == 6
    assert "redis>=5.0.0" in report["packages"]
    assert "httpx>=0.27.0" in report["packages"]
    assert "redis_cache_queue" in report["it_services_configured"]
    assert "nextcloud_sovereign_it" in report["it_services_configured"]
    assert report["verification"]["verified"] is True


def test_action_knowledge_model_and_progressive_map_expansion() -> None:
    from projects.last_tribe_vulkan_hybrid_showcase.action_knowledge_model import ActionKnowledgeBase

    kb_path = REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/action_knowledge_model.py"
    tree = ast.parse(kb_path.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    kb = ActionKnowledgeBase()
    init = kb.export_summary()
    assert init["project_brand"] == "Krystal-Stack Path Game"
    assert init["active_hex_count"] == 63
    assert len(init["adopter_segments"]) == 4

    s1 = kb.record_action(
        action_type="CHESS_MORTAR_COMBO",
        segment_target="SEG_1_FROST_BASTION",
        uma_utilization=0.36,
        vital_hp=6,
        mission_completed="COMPLETE_MOVE_AND_MORTAR",
    )
    assert s1["active_hex_count"] == 70
    assert "SEG_1_FROST_BASTION" in s1["unlocked_segments"]

    s2 = kb.record_action(
        action_type="BOKEH_STORY_AND_VETO",
        segment_target="SEG_2_TOXIC_FOUNDRY",
        uma_utilization=0.40,
        vital_hp=6,
        mission_completed="BOKEH_STORY_AND_VETO_AUDIT",
    )
    assert s2["active_hex_count"] == 77

    s3 = kb.record_action(
        action_type="HIGH_ARC_FINISH",
        segment_target="SEG_3_SOLAR_ARCHIPELAGO",
        uma_utilization=0.38,
        vital_hp=6,
        mission_completed="DEFEAT_OR_STRIKE_HIGH_ARC",
    )
    assert s3["active_hex_count"] == 84

    # Constitutional invariant rejection (Delta S == 0)
    with pytest.raises(ContractViolation):
        kb.record_action(
            action_type="BAD_UMA",
            segment_target="SEG_1_FROST_BASTION",
            uma_utilization=0.82,
            vital_hp=6,
        )
    assert kb.export_summary()["knowledge_records_count"] == 3


def test_tactical_enemy_director_and_render_material_presets() -> None:
    from projects.last_tribe_vulkan_hybrid_showcase.tactical_enemy_director import TacticalEnemyDirector

    dir_path = REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/tactical_enemy_director.py"
    tree = ast.parse(dir_path.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    turn = TacticalEnemyDirector.evaluate_synchronized_turn(
        player_q=-3,
        player_r=0,
        enemy_q=3,
        enemy_r=0,
        player_hp=6,
        enemy_hp=6,
        difficulty="tactical_fair",
    )
    assert turn["status"] == "OK"
    assert turn["step_hexes"] <= 1
    assert turn["fairness_guard_applied"] is True
    assert turn["counter_damage"] <= 2

    presets_data = json.loads(
        (REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/configs/universal_hardware_presets.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(presets_data["visual_render_styles"]) == 5
    assert "THERMAL_IR_PULSE" in presets_data["visual_render_styles"]
    assert len(presets_data["material_node_presets"]) == 6
    assert "cryo_obsidian" in presets_data["material_node_presets"]


def test_derived_game_pattern_io_and_alternative_systems() -> None:
    from projects.last_tribe_vulkan_hybrid_showcase.derived_game_pattern_io_modules import (
        ALTERNATIVE_GAMEPLAY_SYSTEMS,
        evaluate_all_derived_pattern_io,
    )

    mod_path = REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/derived_game_pattern_io_modules.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    assert len(ALTERNATIVE_GAMEPLAY_SYSTEMS) == 4
    res = evaluate_all_derived_pattern_io(
        system_id="SEISMIC_SHIFTING_PLATES", q=0, r=0, reaction_ms=150.0, incoming_dmg=2, combo_chain=3
    )
    assert res["status"] == "OK"
    assert res["reactive_interrupt_io"]["interrupt_grade"] == "PERFECT_PARRY"
    assert res["reactive_interrupt_io"]["net_damage"] == 0
    assert res["spatial_surface_io"]["portal_socket"] == "m5_s0"
    assert res["momentum_surge_io"]["surge_multiplier"] == 1.75
    assert res["hsl_chroma_io"]["srgb_hex"].startswith("#")

    with pytest.raises(ContractViolation):
        evaluate_all_derived_pattern_io(uma_utilization=0.81)


def test_sovereign_webgl_shader_presets_and_rules_catalog() -> None:
    presets_data = json.loads(
        (REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/configs/universal_hardware_presets.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(presets_data["webgl_vulkan_shader_presets"]) == 5
    assert presets_data["webgl_vulkan_shader_presets"]["KRYSTAL_SOVEREIGN_BASALT"]["style_index"] == 0

    catalog = (REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/KRYSTAL_PATH_GAME_CATALOG_AND_RULES.md").read_text(
        encoding="utf-8"
    )
    assert "VITAL_MAX_HP == 6" in catalog
    assert "UMA < 0.78" in catalog
    assert SovereignScenarioAndDlcHorizonEngine.verify_trademark_sovereignty(catalog)["sovereign_ip_clean"] is True


def test_three_project_diff_and_xerj_synthesis_model_features() -> None:
    from projects.last_tribe_vulkan_hybrid_showcase.xerj_dusan_krystal_synthesis import (
        run_unified_synthesis_probe,
    )

    syn_path = REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/xerj_dusan_krystal_synthesis.py"
    tree = ast.parse(syn_path.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    res = run_unified_synthesis_probe(
        tribe="crystal", tile_id="m5_s0", biome="TOXIC_SWAMP", voltage_v=3.4, resistance_ohms=1.0
    )
    assert res["status"] == "OK"
    assert res["vital_max_hp"] == 6
    assert set(res["three_project_diff"]["projects"].keys()) == {
        "krystal_stack_core",
        "last_tribe_showcase",
        "dusan_game_bridge",
    }
    mf1 = res["model_features"]["mf1_xerj_ast_compiler"]
    mf2 = res["model_features"]["mf2_ohm_hypertransport_192b"]
    mf3 = res["model_features"]["mf3_vblank_shadow_scheduler"]
    assert mf1["epistemic_status"] == "PATTERN_CANDIDATE"
    assert mf2["frame_bytes_total"] == 192
    assert mf3["presentation_mode"] == "DRI3_VBLANK_SYNCHRONIZED"

    # Negative Ohm surge (> 8.0 A) & UMA saturation (>= 0.78) checks
    with pytest.raises(ContractViolation):
        run_unified_synthesis_probe(voltage_v=9.5, resistance_ohms=1.0)
    with pytest.raises(ContractViolation):
        run_unified_synthesis_probe(uma_utilization=0.82)


def test_procedural_scene_compositor_and_frontier_hazards() -> None:
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        MARKET_RENDER_PRESETS,
        ProceduralSceneCompositor,
    )

    assert len(MARKET_RENDER_PRESETS) == 5
    comp = ProceduralSceneCompositor.compose_cached_scene_protocol(
        market_preset_id="MARKET_COMPETITIVE_ESPORTS_120HZ", uma_utilization=0.35, turn_index=2
    )
    assert comp["status"] == "OK"
    assert len(comp["protocol_cache_hash"]) == 16
    assert comp["preset"]["target_fps"] == 120

    frontier = ProceduralSceneCompositor.generate_procedural_frontier_ring(
        existing_coords=[(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)],
        batch_count=7,
        seed=99,
        market_preset_id="MARKET_AAA_CINEMATIC_PAINTERLY",
    )
    assert frontier["new_tiles_count"] == 7
    assert any(t["hazard_id"] is not None for t in frontier["generated_tiles"])
    assert any(t["polygon_archetype"] != "BEVELED_HEX" for t in frontier["generated_tiles"])

    with pytest.raises(ContractViolation):
        ProceduralSceneCompositor.compose_cached_scene_protocol(uma_utilization=0.82)


def test_dota_character_categories_builds_and_advanced_geometry() -> None:
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        DOTA_BUILD_LOADOUTS,
        DOTA_HERO_CATEGORIES,
        IMPORTED_3D_CHARACTER_CATALOG,
        ProceduralSceneCompositor,
    )
    from scripts.generate_advanced_dota_geometry import generate_all

    assert {"STR", "AGI", "INT", "UNIVERSAL"} <= set(DOTA_HERO_CATEGORIES.keys())
    assert len(DOTA_BUILD_LOADOUTS) == 4
    manifest = generate_all()
    assert "geo_ancient_obelisk_core.obj" in manifest
    assert "build_vanguard_greatsword.obj" in manifest
    assert all(v["triangles"] >= 100 for v in manifest.values())

    for cat_id, spec in DOTA_HERO_CATEGORIES.items():
        char_id = spec["default_character"]
        assert (REPO_ROOT / "krystal_web_hub" / "godot_assets" / IMPORTED_3D_CHARACTER_CATALOG[char_id]["obj_file"]).is_file()

    resolved = ProceduralSceneCompositor.resolve_hero_build_spec(
        category_id="INT", build_id="AGHANIM_GYRO"
    )
    assert resolved["status"] == "OK"
    assert resolved["vital_max_hp"] == 6
    assert resolved["character_asset"]["obj_file"] == "cc0_kaykit_mage.obj"

    with pytest.raises(ContractViolation):
        ProceduralSceneCompositor.resolve_hero_build_spec(category_id="UNKNOWN_ATTR")
    with pytest.raises(ContractViolation):
        ProceduralSceneCompositor.resolve_hero_build_spec(uma_utilization=0.81)


def test_minecraft_biome_growth_and_three_npc_hex_scale() -> None:
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        HEX_GRID_NEIGHBOR_CAPACITY,
        RECOMMENDED_COMBAT_SCALE,
        ProceduralSceneCompositor,
    )

    assert HEX_GRID_NEIGHBOR_CAPACITY == 6
    assert RECOMMENDED_COMBAT_SCALE == 1.85

    seed_coords = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
    low_turn = ProceduralSceneCompositor.expand_minecraft_biome_chunks(
        existing_coords=seed_coords, sophistication_score=1, incoming_players_count=0, map_elements_count=7
    )
    high_turn = ProceduralSceneCompositor.expand_minecraft_biome_chunks(
        existing_coords=seed_coords, sophistication_score=12, incoming_players_count=3, map_elements_count=90
    )
    assert high_turn["growth_points_added"] > low_turn["growth_points_added"]
    assert high_turn["npc_per_polygon_capacity"] == 3
    assert all(h["transition_vfx"]["mode"] == "MINECRAFT_MATTER_ACCRETION" for h in high_turn["spawned_hexes"])

    with pytest.raises(ContractViolation):
        ProceduralSceneCompositor.expand_minecraft_biome_chunks(
            existing_coords=seed_coords, uma_utilization=0.79
        )


def test_aaa_weighted_pipeline_combinatorics_calibration_and_linux_build() -> None:
    from projects.last_tribe_vulkan_hybrid_showcase.aaa_knowledge_pipeline import (
        AAAKnowledgePipeline,
        COMMERCIAL_MOTIF_PRESETS,
        MultiStageDesignManualGate,
    )
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        ART_DIRECTOR_MODE_DIRECTIVES,
        BastionCitadelSurface,
        LeyManaConduitSurface,
        ModularDisplaySystem,
        PredictiveEventChannel,
        SelfImprovingCalibrationModule,
        Sims3SocialMatrixAndLLMSubsystem,
        TransitionCombinatoricsEngine,
    )

    pipe = AAAKnowledgePipeline.evaluate_cycle(cycle_index=2, observed_fps=60.0)
    assert pipe["status"] == "OK"
    assert abs(pipe["weight_sum"] - 1.0) < 1e-4
    assert pipe["module_consistency"]["total_bare_asserts"] == 0
    assert pipe["design_manual_approval_gate"]["all_lines_passed"] is True
    assert len(COMMERCIAL_MOTIF_PRESETS) == 4
    assert len(pipe["rpg_modding_databank"]) == 5
    assert all(e["evidence_status"] == "COMMUNITY_PATTERN_HYPOTHESIS" for e in pipe["rpg_modding_databank"])
    assert len(ART_DIRECTOR_MODE_DIRECTIVES) >= 5

    # Calibration & Modular Display System
    cal = SelfImprovingCalibrationModule.step_calibration(observed_frame_ms=16.2, active_entities_per_hex=3)
    assert cal["status"] == "OK" and cal["vital_max_hp"] == 6
    layout = ModularDisplaySystem.compute_dynamic_grid_layout(
        existing_coords=[(0, 0), (1, 0), (-1, 0), (0, 1)],
        extra_modules=[{"id": "PASS_CUSTOM_PLUGIN", "priority": 80}],
    )
    assert layout["dynamic_grid_scale"] > 1.5
    assert any(m["id"] == "PASS_CUSTOM_PLUGIN" for m in layout["modular_display_pipeline"])

    # Combinatorics + RPG Inheritance + Symmetric Player/NPC Predictive Trails + Sims3 Matrix
    comb = TransitionCombinatoricsEngine.evaluate_transition(src_biome="GLACIER", dst_biome="LUSH_FOREST")
    assert comb["transition_space_cardinality"] == 14400
    assert "OP_CRYO_SLIDE_CHAIN" in comb["active_operations"]
    assert BastionCitadelSurface.on_enter_surface()["interaction_pattern"] == "GUARD_COUNTER_STANCE"
    assert LeyManaConduitSurface.on_enter_surface()["interaction_pattern"] == "CHAIN_SPELL_RESONANCE"

    npc_pred = PredictiveEventChannel.emit_event_prediction(
        actor_role="NPC_TRIAD_WARRIOR", event_type="NPC_FLANK", origin_q=2, origin_r=0, target_q=-1, target_r=0
    )
    assert npc_pred["is_npc_analog"] is True and len(npc_pred["trail_nodes"]) == 3

    sims = Sims3SocialMatrixAndLLMSubsystem.interact_and_generate_dialogue(
        speaker_id="AGI_ROGUE", interaction="SHARE_CRYSTAL_MANA", allow_live_llm=False
    )
    assert sims["dialogue_source"] == "DETERMINISTIC_TRAIT_TEMPLATE" and sims["affinity_score"] > 10

    # Packaging & Custom Hero OBJ assets present
    assert (REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/Dockerfile").is_file()
    assert (REPO_ROOT / "projects/last_tribe_vulkan_hybrid_showcase/docker-compose.yml").is_file()
    assert (REPO_ROOT / "scripts/build_pure_linux_release.sh").is_file()
    assert (REPO_ROOT / "krystal_web_hub/godot_assets/hero_crystal_valkyrie.obj").is_file()

    # Prompt Composition Solver & Grounded AAA Mesh Templates
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import PromptCompositionSolver

    compiled = PromptCompositionSolver.compile_from_prompt(
        prompt_text="AAA Dota birds-eye forest sanctuary with 3 NPCs"
    )
    assert compiled["status"] == "OK" and compiled["vital_max_hp"] == 6
    assert compiled["guarantee_grounded_non_overlapping"] is True
    assert compiled["spec"]["biome"] == "LUSH_FOREST"
    assert compiled["spec"]["fov_rad"] == 0.56
    assert len(compiled["stitched_segments"]) >= 3
    assert len(compiled["heuristic_combinations"]["top_combinations"]) == 4
    assert compiled["heuristic_combinations"]["mean_heuristic_score"] > 0.5
    assert all(t["ground_anchor_y"] == 0.0 for t in compiled["mesh_templates_bound"])

    with pytest.raises(ContractViolation):
        MultiStageDesignManualGate.audit_approvals(
            uma_utilization=0.35, vital_hp=6, bare_asserts=0, proposer_id="SAME", evaluator_id="SAME"
        )

    # Spatial movement bounds, 6-vector adventure traversal & parallel AI story microservice
    from projects.last_tribe_vulkan_hybrid_showcase.spatial_movement_bounds_and_adventure_ms import (
        AdventureParallelAIMicroservice,
        SpatialMovementBoundsSolver,
    )

    solver = SpatialMovementBoundsSolver(max_axial_radius=8)
    spec = solver.compute_movement_spectrum(origin_q=0, origin_r=0)
    assert spec["movement_modes_count"] == 6 and spec["total_vector_candidates"] > 30
    adv = AdventureParallelAIMicroservice.dispatch_parallel_story_query(q=1, r=-1, biome="GLACIER")
    assert adv["status"] == "OK" and adv["project_genie_export"]["project_genie_ready"] is True
    with pytest.raises(ContractViolation):
        solver.compute_movement_spectrum(origin_q=15, origin_r=0)

    # Hardware semaphore dual-scene prefetch & independent UMA adaptive scaler
    from projects.last_tribe_vulkan_hybrid_showcase.spatial_movement_bounds_and_adventure_ms import (
        HardwareSemaphoreScenePipeline,
        UMABandwidthAdaptiveScaler,
    )

    uma_budget = UMABandwidthAdaptiveScaler.allocate_budget(
        uma_utilization=0.35, historical_runs_mb=[410.0, 460.0, 520.0], scene_1_duty_pct=0.20
    )
    assert uma_budget["scaling_tier"] == "SHADOW_PREFETCH_ENABLED"
    dual = HardwareSemaphoreScenePipeline.orchestrate_dual_scene(
        scene_1_phase="LIGHT_DISPLAY_ONLY", scene_1_duty_pct=0.22
    )
    assert dual["semaphore_state"] == "SCENE_2_PREFETCHING_PARALLEL"
    assert dual["scene_2_prefetched"] is True and dual["scene_2_bundle_receipt"]
    with pytest.raises(ContractViolation):
        UMABandwidthAdaptiveScaler.allocate_budget(uma_utilization=0.80)

    # Preset #2: Extensible Action & Future Mechanics Visual Signifier Registry
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        ActionMechanicsVisualRegistry,
        VITAL_MAX_HP as COMP_VITAL_HP,
    )

    assert COMP_VITAL_HP == 6
    mech_reg = ActionMechanicsVisualRegistry()
    baseline_payload = mech_reg.export_render_payload(
        preset_id="PRESET_CRPG_SURFACE_COMBOS", include_future=True, uma_utilization=0.36
    )
    assert baseline_payload["status"] == "OK"
    assert baseline_payload["vital_max_hp"] == 6
    assert baseline_payload["future_mechanics_count"] >= 4
    assert baseline_payload["extensible_registry_ready"] is True

    reg_res = mech_reg.register_mechanic_visual(
        mechanic_id="TEMPORAL_RIFT_REWIND",
        primitive="RING_BEACON",
        rgb=[0.25, 0.90, 0.98],
        compatible_surfaces=["LeyManaConduitSurface", "BastionCitadelSurface"],
        hud_tag="Budúca: Časový Návrat",
    )
    assert reg_res["status"] == "REGISTERED"
    updated_payload = mech_reg.export_render_payload(include_future=True, uma_utilization=0.36)
    assert updated_payload["future_mechanics_count"] == baseline_payload["future_mechanics_count"] + 1
    with pytest.raises(ContractViolation):
        mech_reg.export_render_payload(uma_utilization=0.82)
    with pytest.raises(ContractViolation):
        mech_reg.register_mechanic_visual(
            mechanic_id="BAD_PRIM",
            primitive="INVALID_MESH",
            rgb=[0.5, 0.5, 0.5],
            compatible_surfaces=["BastionCitadelSurface"],
            hud_tag="Invalid",
        )

    router_text = Path("projects/last_tribe_vulkan_hybrid_showcase/hub_router.py").read_text(encoding="utf-8")
    assert "/api/showcase/action_signifiers" in router_text
    assert "/api/showcase/card_action_chain" in router_text
    assert "/api/showcase/protagonist_anim_presets" in router_text

    # Unified Protagonist / NPC / Allied Companion animation presets
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        PROTAGONIST_ANIMATION_PRESETS,
        ProtagonistAnimationPresetRegistry,
    )

    defaults = ProtagonistAnimationPresetRegistry.export_all_role_defaults(uma_utilization=0.36)
    assert defaults["status"] == "OK" and len(defaults["presets"]) == len(PROTAGONIST_ANIMATION_PRESETS)
    for role_name, preset_key in (
        ("PLAYER", "ARCANE_HOVER_ORBIT"),
        ("NPC", "COLOSSUS_SIEGE_ANCHOR"),
        ("ALLY", "ALLIED_SYNAPSE_PULSE"),
    ):
        resolved = ProtagonistAnimationPresetRegistry.resolve_role_preset(role_name, preset_key, 0.36)
        assert resolved["status"] == "OK" and resolved["role"] == role_name and resolved["vital_max_hp"] == 6
        assert "curve_params" in resolved["preset"] and "state_weights" in resolved["preset"]
        assert resolved["preset"]["range_indicator_style"] in (
            "GLYPH_RUNE_RING", "BEZIER_SILHOUETTE_CONDUIT", "PLASMA_LANCE_ARC"
        )

    with pytest.raises(ContractViolation):
        ProtagonistAnimationPresetRegistry.resolve_role_preset("SPECTATOR", "ARCANE_HOVER_ORBIT")
    with pytest.raises(ContractViolation):
        ProtagonistAnimationPresetRegistry.resolve_role_preset("PLAYER", "ARCANE_HOVER_ORBIT", uma_utilization=0.81)

    # Semantic 3-stage animation chains & transitions across all 15 cards
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        CARD_ACTION_SEQUENCES,
        CardActionSequenceCompiler,
    )

    assert len(CARD_ACTION_SEQUENCES) == 15
    for cid in CARD_ACTION_SEQUENCES:
        compiled = CardActionSequenceCompiler.compile_sequence(card_id=cid, uma_utilization=0.36)
        assert compiled["semantic_continuity_verified"] is True
        assert compiled["steps_count"] == 3
        assert compiled["vital_max_hp"] == 6

    with pytest.raises(ContractViolation):
        CardActionSequenceCompiler.compile_sequence(card_id="cryoLance", uma_utilization=0.81)
    with pytest.raises(ContractViolation):
        CardActionSequenceCompiler.compile_sequence(card_id="nonexistentCard")

    # 12 base tactical formulas -> 32 deterministic I/O & turn combinations (PLAYER + ALLY_FIELD vs ENEMY_NPC_AI)
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        TACTICAL_12_FORMULAS,
        Combinatorial32PatternSynthesizer,
    )

    assert len(TACTICAL_12_FORMULAS) == 12
    syn_res = Combinatorial32PatternSynthesizer.synthesize_32_combinations(player_hp=6, enemy_hp=6, uma_utilization=0.36)
    assert syn_res["status"] == "OK"
    assert syn_res["base_formulas_count"] == 12
    assert syn_res["synthesized_combinations_count"] == 32
    assert len({c["synthesis_id"] for c in syn_res["combinations"]}) == 32
    for combo in syn_res["combinations"]:
        assert 0 <= combo["output_state"]["next_player_hp"] <= 6
        assert 0 <= combo["output_state"]["next_enemy_hp"] <= 6
    with pytest.raises(ContractViolation):
        Combinatorial32PatternSynthesizer.synthesize_32_combinations(player_hp=7, enemy_hp=6)
    with pytest.raises(ContractViolation):
        Combinatorial32PatternSynthesizer.synthesize_32_combinations(uma_utilization=0.81)
    assert "/api/showcase/tactical_32_synthesis" in router_text
    assert "/api/showcase/expansion_regulator" in router_text
    assert resolved["manual_compliance_gate"] == "AAA_DESIGN_MANUAL_V1_PASS"

    # Expansion pacing regulator (prevents travel bloat & encounter overload)
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        ExpansionTravelEncounterRegulator,
    )

    reg_ok = ExpansionTravelEncounterRegulator.evaluate_expansion_request(
        current_tiles_count=63, travel_hops_to_nearest_encounter=3, active_encounters_count=1
    )
    assert reg_ok["decision"] == "ALLOW_BALANCED_GROWTH" and reg_ok["approved_growth_hexes"] == 7

    reg_warp = ExpansionTravelEncounterRegulator.evaluate_expansion_request(
        current_tiles_count=77, travel_hops_to_nearest_encounter=7, active_encounters_count=2
    )
    assert reg_warp["decision"] == "REGULATED_WITH_WARP_SHORTCUT"
    assert reg_warp["warp_shortcut_enabled"] is True and reg_warp["approved_growth_hexes"] <= 4

    reg_cap = ExpansionTravelEncounterRegulator.evaluate_expansion_request(
        current_tiles_count=98, travel_hops_to_nearest_encounter=3, active_encounters_count=2
    )
    assert reg_cap["decision"] == "THROTTLED_AT_STAGE_CAP" and reg_cap["approved_growth_hexes"] == 0
    with pytest.raises(ContractViolation):
        ExpansionTravelEncounterRegulator.evaluate_expansion_request(
            current_tiles_count=63, travel_hops_to_nearest_encounter=2, active_encounters_count=1, uma_utilization=0.81
        )
    html_text = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_stack_webgl2_arena.html").read_text(encoding="utf-8")
    assert "body.state-b" in html_text and "hoverCard(" in html_text and "btn-state-ab" in html_text
    assert Path("docs/architecture/krystal_hover_rollover_state_ab_schematic.svg").exists()

    # Matrix State Multiplier deriving new gameplay modes & functions from 32 base combinations
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        MatrixStateMultiplier,
    )

    mult = MatrixStateMultiplier.derive_mode_functions(kernel_id="SYNERGY_CHAIN_AMPLIFIER", player_hp=6, enemy_hp=6)
    assert mult["status"] == "OK" and mult["base_combinations_count"] == 32
    assert mult["multiplier_factor"] == 4 and mult["derived_functions_count"] == 128
    assert all(0 <= f["state_after"]["enemy_hp"] <= 6 and 0 <= f["state_after"]["player_hp"] <= 6 for f in mult["derived_functions"])
    assert "/api/showcase/state_multiplier" in router_text
    with pytest.raises(ContractViolation):
        MatrixStateMultiplier.derive_mode_functions(kernel_id="BAD_KERNEL")
    with pytest.raises(ContractViolation):
        MatrixStateMultiplier.derive_mode_functions(kernel_id="THERMAL_OVERDRIVE_MODE", uma_utilization=0.81)

    # Autonomous seeded MatrixGenerator
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        MatrixGenerator,
    )

    gen1 = MatrixGenerator.generate_ruleset_batch(seed=2026, multiplier_kernel="CRYO_STASIS_SPLIT_MODE", count=8)
    gen2 = MatrixGenerator.generate_ruleset_batch(seed=2026, multiplier_kernel="CRYO_STASIS_SPLIT_MODE", count=8)
    assert gen1["status"] == "OK" and gen1["generated_count"] == 8 and gen1["vital_max_hp"] == 6
    assert gen1["matrix_digest_sha256"] == gen2["matrix_digest_sha256"]
    assert "/api/showcase/matrix_generator" in router_text
    with pytest.raises(ContractViolation):
        MatrixGenerator.generate_ruleset_batch(seed=1, uma_utilization=0.81)

    # Hex-bounded World Architecture (City Road, Mountains, Forests, Shops, Castles, Array Staircases, Hex Labyrinth & Mixamo Clips)
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
        HexWorldArchitectureGenerator,
    )

    world = HexWorldArchitectureGenerator.build_world_blueprint(seed=2026, uma_utilization=0.36)
    assert world["status"] == "OK" and world["vital_max_hp"] == 6
    s_ids = {s["structure_id"]: s for s in world["structures"]}
    for req_id in ("CITY_ROAD", "MOUNTAIN_RANGE", "FOREST_GROVE", "SHOP_APOTHECARY", "SHOP_SMITHY", "BASTION_CASTLE", "ROYAL_CITADEL"):
        assert req_id in s_ids
        assert s_ids[req_id]["footprint_hex_count"] == len(s_ids[req_id]["footprint_tile_ids"])
        assert len(s_ids[req_id]["boundary_segments"]) >= 6
    assert len(world["array_staircases"]) == 5
    assert all(st["step_count"] == 6 and st["steps"][-1]["array_modifier_scale_factor"] < st["steps"][0]["array_modifier_scale_factor"] for st in world["array_staircases"])
    assert world["labyrinth"]["footprint_hex_count"] == 7 and len(world["labyrinth"]["carved_corridors"]) == 6
    assert world["labyrinth"]["wall_height"] == 1.25
    assert len(world["expressive_mixamo_clips"]) == 6
    assert len(world["map_presets"]) == 4 and "MOBILE_ECO" in world["hw_render_profiles"]
    assert world["hw_render_profiles"]["MOBILE_ECO"]["max_dpr"] <= 1.0
    assert len(world["biome_skins"]) == 4 and world["biome_skins"]["AOKIGAHARA_DENSE_WOODS"]["dense_forest_hex_count"] >= 15
    low_fly = HexWorldArchitectureGenerator.evaluate_eagle_flight_mana([0.12], path_length_hops=2, available_mana=5)
    high_fly = HexWorldArchitectureGenerator.evaluate_eagle_flight_mana([1.85, 2.35], path_length_hops=4, available_mana=10)
    assert high_fly["mana_cost"] > low_fly["mana_cost"]
    with pytest.raises(ContractViolation):
        HexWorldArchitectureGenerator.evaluate_eagle_flight_mana([2.35, 2.85], path_length_hops=4, available_mana=1)
    assert "/api/showcase/world_architecture" in router_text
    assert "/api/showcase/krystal_engine_v2" in router_text
    assert "/api/showcase/glb_asset" in router_text
    v2_path = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html")
    assert v2_path.is_file() and "InstancedMesh" in v2_path.read_text(encoding="utf-8")
    for glb_name in (
        "krystal_bastion_castle.glb",
        "krystal_shop_apothecary.glb",
        "krystal_shop_smithy.glb",
        "krystal_array_staircase.glb",
        "krystal_alpine_mountain.glb",
        "krystal_pine_forest.glb",
        "krystal_spectral_eagle.glb",
        "krystal_hex_column.glb",
    ):
        assert (Path("krystal_web_hub/godot_assets/generated_glb") / glb_name).is_file()
    with pytest.raises(ContractViolation):
        HexWorldArchitectureGenerator.build_world_blueprint(seed=2026, uma_utilization=0.81)


def test_zero_gc_uma_connector_alliance_and_slovakia_map() -> None:
    from krystal_kernel.constants import ContractViolation
    from projects.last_tribe_vulkan_hybrid_showcase.uma_zero_gc_connector import (
        SLOVAKIA_CITIES,
        evaluate_uma_connector_request,
    )

    res = evaluate_uma_connector_request(
        {
            "uma_utilization": 0.36,
            "action": "SIGN_TRUCE",
            "city_id": "banovce",
            "map_scale": 2.0,
            "alliance": {"trust": 50, "morale": 55, "trade_pact": 45, "truce_level": 48},
        }
    )
    assert res["status"] == "OK"
    assert res["zero_gc"] is True and res["frame_bytes"] == 128 and res["heap_allocs_in_pack"] == 0
    assert res["vital_max_hp"] == 6
    assert res["alliance"]["truce_level"] == 70
    assert res["alliance"]["unity"] >= 60
    assert len(res["patterns"]) == 8
    city_names = {c["name"] for c in SLOVAKIA_CITIES}
    for req_city in ("Bratislava", "Košice", "Ilava", "Leopoldov", "Dubnica nad Váhom", "Bánovce nad Bebravou"):
        assert req_city in city_names
    router_text = Path("projects/last_tribe_vulkan_hybrid_showcase/hub_router.py").read_text(encoding="utf-8")
    assert "/api/showcase/uma_connector" in router_text
    v2_text = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html").read_text(encoding="utf-8")
    for req_token in ("Bratislava", "Košice", "Ilava", "Leopoldov", "Dubnica", "Bánovce", "uma_connector"):
        assert req_token in v2_text
    with pytest.raises(ContractViolation):
        evaluate_uma_connector_request({"uma_utilization": 0.82, "action": "GREET_ENVOY"})
    with pytest.raises(ContractViolation):
        evaluate_uma_connector_request({"uma_utilization": 0.34, "action": "BAD_ACTION"})
    with pytest.raises(ContractViolation):
        evaluate_uma_connector_request({"uma_utilization": 0.34, "action": "GREET_ENVOY", "map_scale": 9.0})


def test_d6_algebraic_formation_and_guardian_tactics() -> None:
    from krystal_kernel.constants import ContractViolation
    from projects.last_tribe_vulkan_hybrid_showcase.algebraic_formation_tactics import (
        CLASS_IDS,
        DOCTRINE_IDS,
        RACE_IDS,
        evaluate_guardian_formation,
        reflect_d6,
        rotate_d6,
    )
    from projects.last_tribe_vulkan_hybrid_showcase.tactical_enemy_director import hex_distance
    from projects.last_tribe_vulkan_hybrid_showcase.uma_zero_gc_connector import evaluate_uma_connector_request

    # 1. Dihedral D6 algebraic invariants: R_6 = identity, M^2 = identity, distance preservation
    for u in ((1, 0), (2, -1), (-1, 2), (1, -2)):
        d0 = hex_distance(0, 0, u[0], u[1])
        assert rotate_d6(u[0], u[1], 6) == u
        assert reflect_d6(*reflect_d6(u[0], u[1])) == u
        for step in range(6):
            ru = rotate_d6(u[0], u[1], step)
            assert hex_distance(0, 0, ru[0], ru[1]) == d0
        mu = reflect_d6(u[0], u[1])
        assert hex_distance(0, 0, mu[0], mu[1]) == d0

    # 2. All 4 x 4 Class x Race combinations + Doctrines satisfy VITAL_MAX_HP==6 and UMA < 0.78
    for cid in CLASS_IDS:
        for rid in RACE_IDS:
            out = evaluate_guardian_formation(
                class_id=cid,
                race_id=rid,
                doctrine_id="INTERPOSE",
                vip_q=0,
                vip_r=0,
                threat_q=2,
                threat_r=-1,
                turn_index=1,
                uma_utilization=0.34,
            )
            assert out["status"] == "OK" and out["vital_max_hp"] == 6
            if rid == "PODOLANCI":
                assert all(s["ring_radius"] <= 1 for s in out["slots"])
            if cid == "GUARD":
                assert out["modifiers"]["guardian_cover"] >= 1

    # 3. Phase shift parity for VILI_MAGOVIA across even vs odd turns
    t_even = evaluate_guardian_formation(class_id="ARCHON", race_id="VILI_MAGOVIA", turn_index=2)
    t_odd = evaluate_guardian_formation(class_id="ARCHON", race_id="VILI_MAGOVIA", turn_index=3)
    assert t_even["heading_d6"] != t_odd["heading_d6"]

    # 4. Obstacle fallback & Delta S = 0 when all ring-1 neighbors are blocked
    all_nbs = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
    blocked_res = evaluate_guardian_formation(
        class_id="GUARD",
        race_id="BRALNI",
        doctrine_id="PHALANX_LOCK",
        vip_q=0,
        vip_r=0,
        threat_q=1,
        threat_r=0,
        blocked_hexes=all_nbs,
    )
    assert blocked_res["fallbacks_applied"] >= 1
    assert any(s["resolution"] == "HOLD_DELTA_S_ZERO" for s in blocked_res["slots"])

    # 5. Zero-GC 128B UMA packing preserves formation_codes with 0 heap allocs
    uma_res = evaluate_uma_connector_request(
        {
            "uma_utilization": 0.34,
            "action": "GREET_ENVOY",
            "city_id": "ilava",
            "map_scale": 1.5,
            "formation_codes": blocked_res["codes"] | {"heading_d6": blocked_res["heading_d6"]},
        }
    )
    assert uma_res["zero_gc"] is True and uma_res["frame_bytes"] == 128 and uma_res["heap_allocs_in_pack"] == 0
    assert uma_res["formation_codes"]["race_idx"] == RACE_IDS.index("BRALNI")

    # 6. Constitutional ContractViolation checks + Router & V2 HTML wiring
    with pytest.raises(ContractViolation):
        evaluate_guardian_formation(uma_utilization=0.80)
    with pytest.raises(ContractViolation):
        evaluate_guardian_formation(class_id="UNKNOWN_CLASS")
    with pytest.raises(ContractViolation):
        evaluate_guardian_formation(race_id="UNKNOWN_RACE")
    with pytest.raises(ContractViolation):
        evaluate_guardian_formation(doctrine_id="UNKNOWN_DOC")
    with pytest.raises(ContractViolation):
        evaluate_guardian_formation(hero_hp=7)
    assert len(DOCTRINE_IDS) == 3
    router_text = Path("projects/last_tribe_vulkan_hybrid_showcase/hub_router.py").read_text(encoding="utf-8")
    assert "/api/showcase/formations" in router_text
    v2_text = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html").read_text(encoding="utf-8")
    for tok in ("GUARDIAN_DOCTRINES", "updateAlgebraicFormation", "btn-race", "btn-doctrine", "RANGER"):
        assert tok in v2_text


def test_experimental_theory_aggregator_and_hearthstone_ui():
    """Verify multi-cycle/method/purpose Experimental Theory Aggregator & Hearthstone UI wiring."""
    from projects.last_tribe_vulkan_hybrid_showcase.experimental_theory_aggregator import (
        EXPERIMENTAL_EXTENSION_TEMPLATES,
        TEST_CYCLES,
        TEST_METHODOLOGIES,
        TEST_PURPOSES,
        aggregate_experimental_theories,
        evaluate_template_cycle,
    )

    assert len(EXPERIMENTAL_EXTENSION_TEMPLATES) == 5
    assert len(TEST_CYCLES) == 4 and len(TEST_METHODOLOGIES) == 4 and len(TEST_PURPOSES) == 4

    # 1. Single trial contract + separation of proposer vs evaluator
    trial = evaluate_template_cycle(
        template_id="EXT_T1_MANIFOLD_AEGIS",
        cycle="CYCLE_THERMAL_HYSTERESIS_12F",
        methodology="CDT_ABLATION",
        purpose="SURVIVAL_SHIELDING",
        uma_utilization=0.34,
    )
    assert trial["vital_max_hp"] == 6
    assert trial["proposer_role"] != trial["evaluator_role"]
    assert 0.0 <= trial["brier_score"] <= 1.0

    # 2. Multi-cycle aggregation across cycles/methodologies/purposes
    agg = aggregate_experimental_theories(
        uma_utilization=0.34,
        custom_trials=[
            {
                "template_id": "EXT_T3_UMA_SWARM_ARC",
                "cycle": "CYCLE_CHRONO_SHADOW_PHASE",
                "methodology": "ADVERSARIAL_STRESS",
                "purpose": "DE_ESCALATION_ECONOMY",
            }
        ],
    )
    assert agg["status"] == "OK"
    assert agg["vital_max_hp"] == 6
    assert agg["total_templates"] == 5
    assert agg["total_trials"] == 16
    verdicts = {t["template_id"]: t["verdict"] for t in agg["theories"]}
    assert "CONFLICT" in verdicts.values() or "HYPOTHESIS_CANDIDATE" in verdicts.values()
    assert len(agg["conflicts"]) >= 1
    assert any(p["epistemic_status"] == "CONFLICT_PRESERVED" for p in agg["emergent_patterns"])

    # 3. Constitutional ContractViolation guards (UMA >= 0.78 & unknown enums)
    with pytest.raises(ContractViolation):
        aggregate_experimental_theories(uma_utilization=0.80)
    with pytest.raises(ContractViolation):
        evaluate_template_cycle(
            template_id="UNKNOWN_TPL",
            cycle=TEST_CYCLES[0],
            methodology=TEST_METHODOLOGIES[0],
            purpose=TEST_PURPOSES[0],
        )
    with pytest.raises(ContractViolation):
        evaluate_template_cycle(
            template_id="EXT_T1_MANIFOLD_AEGIS",
            cycle="BAD_CYCLE",
            methodology=TEST_METHODOLOGIES[0],
            purpose=TEST_PURPOSES[0],
        )
    with pytest.raises(ContractViolation):
        evaluate_template_cycle(
            template_id="EXT_T1_MANIFOLD_AEGIS",
            cycle=TEST_CYCLES[0],
            methodology="BAD_METHOD",
            purpose=TEST_PURPOSES[0],
        )
    with pytest.raises(ContractViolation):
        evaluate_template_cycle(
            template_id="EXT_T1_MANIFOLD_AEGIS",
            cycle=TEST_CYCLES[0],
            methodology=TEST_METHODOLOGIES[0],
            purpose="BAD_PURPOSE",
        )

    # 4. Hub router + Hearthstone collectible card UX & modal tokens
    router_text = Path("projects/last_tribe_vulkan_hybrid_showcase/hub_router.py").read_text(encoding="utf-8")
    assert "/api/showcase/theory_aggregator" in router_text
    v2_text = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html").read_text(encoding="utf-8")
    for tok in (
        "hs-mana",
        "hs-art",
        "hs-rarity",
        "hs-ribbon",
        "hs-atk",
        "hs-def",
        "theory-aggregator-modal",
        "runTheoryAggregator",
        "btn-theory-deck",
        "ext_theory",
    ):
        assert tok in v2_text


def test_best_practices_sovereign_game(tmp_path):
    """Verify full Best-Practices Game loop: hand cycling, boss intents, CDT conflict duels, directory loaders, Undo & persistence."""
    from projects.last_tribe_vulkan_hybrid_showcase.best_practices_game_engine import (
        ANTI_PATTERN_TRAPS,
        BEST_PRACTICE_CARDS,
        TRAJECTORY_MODES,
        create_initial_game_state,
        list_recorded_runs,
        step_best_practices_game,
    )

    runs_log = tmp_path / "best_practices_runs.jsonl"
    init = create_initial_game_state(trajectory_id="SAFE_AUDIT_PATH", uma_utilization=0.28, runs_file=runs_log)
    assert init["status"] == "OK"
    assert len(BEST_PRACTICE_CARDS) == 6
    assert len(ANTI_PATTERN_TRAPS) == 3
    assert len(TRAJECTORY_MODES) == 3
    rel_paths = [d["relative_path"] for d in init["directory_catalog"]]
    assert any(p.startswith("configs/") for p in rel_paths)
    assert any(p.startswith("storage/") for p in rel_paths)

    s = init["state"]
    assert s["hero_hp"] == 6 and s["vital_max_hp"] == 6
    assert s["uma_utilization"] < 0.78
    assert len(s["hand_card_ids"]) == 4
    assert "intent_id" in s["boss_intent"]

    # 1. Cannot skip unresolved planned area
    with pytest.raises(ContractViolation):
        step_best_practices_game(s, action="move_area", payload={"area_idx": 1}, runs_file=runs_log)

    # 2. Interactive read-only directory modifiers + path traversal guard
    with pytest.raises(ContractViolation):
        step_best_practices_game(
            s, action="apply_directory_template", payload={"relative_path": "../hub_router.py"}, runs_file=runs_log
        )
    s = step_best_practices_game(
        s,
        action="apply_directory_template",
        payload={"relative_path": "storage/acceleration_calibration_trace.jsonl"},
        runs_file=runs_log,
    )["state"]
    assert s["brier_score"] <= 0.17

    # 3. Hand cycling & boss clear in Area 1 -> move to Area 2
    s = step_best_practices_game(s, action="play_card", payload={"card_id": "CDT_MINIMAL_PROBE"}, runs_file=runs_log)["state"]
    assert s["areas"][0]["boss_hp"] == 3  # 2 base + 1 resonance = 3 dmg
    assert "CDT_MINIMAL_PROBE" not in s["hand_card_ids"]
    s = step_best_practices_game(
        s, action="play_card", payload={"card_id": "CONFLICT_FORK_PRESERVE"}, runs_file=runs_log
    )["state"]
    assert s["areas"][0]["boss_hp"] == 0
    assert s["areas"][0]["verdict"] == "VERIFIED_WITH_SCOPE"
    s = step_best_practices_game(s, action="move_area", payload={"area_idx": 1}, runs_file=runs_log)["state"]
    assert s["active_area_idx"] == 1

    # 4. CDT conflict resolution + Undo reversibility
    first_cid = s["conflicts"][0]["conflict_id"]
    turn_before_cdt = s["turn"]
    s_cdt = step_best_practices_game(
        s, action="resolve_conflict_cdt", payload={"conflict_id": first_cid}, runs_file=runs_log
    )["state"]
    assert s_cdt["conflicts"][0]["resolved"] is True
    assert s_cdt["turn"] == turn_before_cdt + 1
    s_undone = step_best_practices_game(s_cdt, action="undo", runs_file=runs_log)["state"]
    assert s_undone["turn"] == turn_before_cdt
    assert s_undone["conflicts"][0]["resolved"] is False

    # 5. Triggering an anti-pattern returns FALSIFIED receipt and degrades Brier
    brier_before = s["brier_score"]
    s_trap = step_best_practices_game(
        s, action="trigger_antipattern", payload={"trap_id": "HACK_BLIND_AVERAGE"}, runs_file=runs_log
    )["state"]
    assert s_trap["last_receipt"]["verdict"] == "FALSIFIED"
    assert s_trap["brier_score"] > brier_before
    assert s_trap["anti_pattern_penalties"] == 1

    # 6. Persistence via ActionKnowledgeBase + JSONL
    saved = step_best_practices_game(s_cdt, action="save_run", runs_file=runs_log)
    assert saved["state"]["run_saved"] is True
    loaded_runs = list_recorded_runs(runs_file=runs_log)
    assert len(loaded_runs) == 1 and loaded_runs[0]["best_practice_score"] == s_cdt["best_practice_score"]

    # 7. Constitutional boundary checks
    with pytest.raises(ContractViolation):
        create_initial_game_state(uma_utilization=0.80)
    with pytest.raises(ContractViolation):
        create_initial_game_state(trajectory_id="UNKNOWN_TRAJ")
    with pytest.raises(ContractViolation):
        step_best_practices_game(s, action="play_card", payload={"card_id": "NON_EXISTENT"})

    # 8. Router + HTML integration tokens (Best Practices + V2 cross-link)
    router_text = Path("projects/last_tribe_vulkan_hybrid_showcase/hub_router.py").read_text(encoding="utf-8")
    for ep in ("/api/showcase/best_practices_game", "/api/showcase/best_practices_api", "/api/showcase/best_practices_runs"):
        assert ep in router_text
    bp_html = Path("projects/last_tribe_vulkan_hybrid_showcase/web/best_practices_game.html").read_text(encoding="utf-8")
    for tok in ("hs-mana", "hs-ribbon", "btn-undo", "conflicts-cdt-list", "directory-list", "trajectory-svg"):
        assert tok in bp_html
    v2_text = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html").read_text(encoding="utf-8")
    assert "syncBestPracticesCodexBonus" in v2_text


def test_3d_render_pipeline_algorithms_and_glsl_v2():
    """Verify 3D render pipeline algorithms: KSPP P8 12F hysteresis, frustum culling, GLSL hooks & budgets."""
    from projects.last_tribe_vulkan_hybrid_showcase.render_pipeline_algorithms import (
        HYSTERETIC_DWELL_FRAMES,
        RENDER_PROFILES,
        compute_frustum_cull_savings,
        compute_hysteretic_lod_step,
        verify_render_pipeline_state,
    )

    assert len(RENDER_PROFILES) == 3 and HYSTERETIC_DWELL_FRAMES == 12

    # 1. Fast downscale when FPS drops below 28
    down = compute_hysteretic_lod_step(
        current_profile_id="RENDER_ULTRA_GLSL", measured_fps=22.0, dwell_frames=0, uma_utilization=0.34
    )
    assert down["transition"] == "FAST_DOWNSCALE"
    assert down["active_profile_id"] == "RENDER_BALANCED_UMA"

    # 2. Anti-oscillation: hold before 12 frames, upscale at 12th frame >= 46 FPS
    hold = compute_hysteretic_lod_step(
        current_profile_id="RENDER_BALANCED_UMA", measured_fps=52.0, dwell_frames=10, uma_utilization=0.34
    )
    assert hold["transition"] == "HOLD" and hold["dwell_frames"] == 11
    up = compute_hysteretic_lod_step(
        current_profile_id="RENDER_BALANCED_UMA", measured_fps=52.0, dwell_frames=11, uma_utilization=0.34
    )
    assert up["transition"] == "HYSTERETIC_UPSCALE" and up["active_profile_id"] == "RENDER_ULTRA_GLSL"

    # 3. Frustum + distance cull savings + pipeline budget audit
    cull = compute_frustum_cull_savings(total_instances=100, culled_instances=40, triangles_per_instance=200)
    assert cull["visible_instances"] == 60 and cull["triangles_saved"] == 8000
    ver = verify_render_pipeline_state(
        profile_id="RENDER_ULTRA_GLSL", draw_calls=125, draw_budget=160, uma_utilization=0.34
    )
    assert ver["status"] == "OK" and "WATER_DUAL_GERSTNER_FRESNEL_FOAM_GLSL" in ver["algorithms"]

    # 4. ContractViolation vetoes
    with pytest.raises(ContractViolation):
        verify_render_pipeline_state(draw_calls=180, draw_budget=160)
    with pytest.raises(ContractViolation):
        verify_render_pipeline_state(uma_utilization=0.82)
    with pytest.raises(ContractViolation):
        compute_hysteretic_lod_step(current_profile_id="BAD_PROFILE", measured_fps=60.0, dwell_frames=0)

    # 5. Router + Krystal Engine V2 GLSL shader & Zero-GC culling hooks
    router_text = Path("projects/last_tribe_vulkan_hybrid_showcase/hub_router.py").read_text(encoding="utf-8")
    assert "/api/showcase/render_pipeline" in router_text
    v2_text = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html").read_text(encoding="utf-8")
    for tok in (
        "waterShaderUniforms",
        "onBeforeCompile",
        "vKrystalWorldPos",
        "vWaterWorldPos",
        "runSpatialLodAndCulling",
        "RENDER_ALGO_MODES",
        "btn-render-algo",
    ):
        assert tok in v2_text


def test_purposeful_artifact_forge_and_cross_game_artifacts(tmp_path):
    """Verify Purposeful Artifact Forge synthesis, independent verification, vault persistence & cross-game UI."""
    from projects.last_tribe_vulkan_hybrid_showcase.best_practices_game_engine import (
        create_initial_game_state,
        step_best_practices_game,
    )
    from projects.last_tribe_vulkan_hybrid_showcase.purposeful_artifact_forge import (
        CANONICAL_GAME_ARTIFACTS,
        GEOMETRY_BLUEPRINTS,
        PURPOSE_DEFINITIONS,
        list_forged_artifacts,
        synthesize_and_audit_artifact,
    )

    assert len(CANONICAL_GAME_ARTIFACTS) == 5
    assert len(PURPOSE_DEFINITIONS) == 5 and len(GEOMETRY_BLUEPRINTS) == 5

    vault = tmp_path / "forged_vault.jsonl"
    forged_res = synthesize_and_audit_artifact(
        name="Tatranský Hranol D6",
        purpose_id="TACTICAL_ENCIRCLEMENT",
        geometry_id="HEX_STAR_RING",
        tribe_affinity="HORALI",
        cycle="CYCLE_DIHEDRAL_TURN_PARITY",
        methodology="COUNTERFACTUAL_PARITY",
        uma_utilization=0.30,
        vital_hp=6,
        persist=True,
        vault_file=vault,
    )
    assert forged_res["status"] == "OK"
    assert forged_res["separation_of_concerns"] is True
    art = forged_res["artifact"]
    assert art["epistemic_status"] == "FORGED_WITH_SCOPE"
    assert len(list_forged_artifacts(vault_file=vault)) == 6

    # Equipping a canonical purposeful artifact in Best-Practices Game adds codex bonus
    init = create_initial_game_state(runs_file=tmp_path / "runs.jsonl")
    assert len(init["artifacts"]) >= 5
    s = step_best_practices_game(
        init["state"], action="equip_artifact", payload={"artifact_id": "ART_DIHEDRAL_FLANK_COMPASS"}
    )["state"]
    assert s["active_artifact"]["artifact_id"] == "ART_DIHEDRAL_FLANK_COMPASS"
    s2 = step_best_practices_game(s, action="play_card", payload={"card_id": "CDT_MINIMAL_PROBE"})["state"]
    assert s2["areas"][0]["boss_hp"] == 2  # 6 - (2 base + 1 resonance + 1 artifact) = 2

    # Constitutional boundaries
    with pytest.raises(ContractViolation):
        synthesize_and_audit_artifact(name="Bad", purpose_id="UNKNOWN_PURPOSE", geometry_id="HEX_STAR_RING")
    with pytest.raises(ContractViolation):
        synthesize_and_audit_artifact(name="Bad", purpose_id="SURVIVAL_SHIELDING", geometry_id="BAD_GEOM")
    with pytest.raises(ContractViolation):
        synthesize_and_audit_artifact(name="Bad", purpose_id="SURVIVAL_SHIELDING", geometry_id="HEX_STAR_RING", uma_utilization=0.80)
    with pytest.raises(ContractViolation):
        synthesize_and_audit_artifact(name="Bad", purpose_id="SURVIVAL_SHIELDING", geometry_id="HEX_STAR_RING", vital_hp=7)

    router_text = Path("projects/last_tribe_vulkan_hybrid_showcase/hub_router.py").read_text(encoding="utf-8")
    assert "/api/showcase/artifact_forge" in router_text
    v2_text = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html").read_text(encoding="utf-8")
    for tok in ("artifact-forge-panel", "spawnOrbitalArtifactMesh", "heroOrbitalArtifact", "btn-forge-artifact"):
        assert tok in v2_text
    bp_html = Path("projects/last_tribe_vulkan_hybrid_showcase/web/best_practices_game.html").read_text(encoding="utf-8")
    assert "artifacts-list" in bp_html and "equip_artifact" in bp_html


def test_purposeful_scenario_synthesizer_and_synergies(tmp_path):
    """Verify Purposeful Scenario & Synergy Synthesizer, encounter choices, and UI/router wiring."""
    from projects.last_tribe_vulkan_hybrid_showcase.best_practices_game_engine import (
        create_initial_game_state,
        step_best_practices_game,
    )
    from projects.last_tribe_vulkan_hybrid_showcase.purposeful_scenario_synthesizer import (
        evaluate_artifact_synergy,
        resolve_tactical_encounter_choice,
        synthesize_tactical_encounter,
    )

    # 1. Artifact x Planned Area synergy verification
    syn = evaluate_artifact_synergy(
        purpose_id="SURVIVAL_SHIELDING", area_id="REGION_TATRY_DUNAJ", tribe_affinity="BRALNI", uma_utilization=0.30
    )
    assert syn["synergy_id"] == "SYN_TATRY_NOETHER_BASTION"
    assert syn["epistemic_status"] == "VERIFIED_SYNERGY"

    # 2. Synthesize & independently resolve tactical encounter
    enc_pkg = synthesize_tactical_encounter(area_id="REGION_TATRY_DUNAJ", turn=1, uma_utilization=0.28)
    enc = enc_pkg["encounter"]
    assert enc_pkg["status"] == "OK" and enc_pkg["vital_max_hp"] == 6
    res_ok = resolve_tactical_encounter_choice(
        encounter_id=enc["encounter_id"],
        choice_id="QUARANTINE_AND_CDT",
        hero_hp=6,
        uma_utilization=0.28,
        purpose_id="SURVIVAL_SHIELDING",
        area_id="REGION_TATRY_DUNAJ",
    )
    assert res_ok["verdict"] == "VERIFIED_WITH_SCOPE" and res_ok["new_hero_hp"] <= 6
    res_bad = resolve_tactical_encounter_choice(
        encounter_id=enc["encounter_id"], choice_id="BLIND_ACCEPT_95", hero_hp=6, uma_utilization=0.28
    )
    assert res_bad["verdict"] == "FALSIFIED"

    # 3. In-game encounter + synergy integration in Best-Practices Game
    init = create_initial_game_state(runs_file=tmp_path / "runs.jsonl")
    s = init["state"]
    assert s["active_encounter"]["resolved"] is False
    s_eq = step_best_practices_game(
        s, action="equip_artifact", payload={"artifact_id": "ART_NOETHER_SHIELD_SIGIL"}
    )["state"]
    assert s_eq["active_synergy"]["synergy_id"] == "SYN_TATRY_NOETHER_BASTION"
    s_res = step_best_practices_game(
        s_eq, action="resolve_encounter", payload={"choice_id": "QUARANTINE_AND_CDT"}
    )["state"]
    assert s_res["active_encounter"]["resolved"] is True
    assert s_res["best_practice_score"] > s_eq["best_practice_score"]

    # 4. ContractViolation vetoes
    with pytest.raises(ContractViolation):
        resolve_tactical_encounter_choice(encounter_id=enc["encounter_id"], choice_id="QUARANTINE_AND_CDT", uma_utilization=0.80)
    with pytest.raises(ContractViolation):
        resolve_tactical_encounter_choice(encounter_id="UNKNOWN_ENC", choice_id="QUARANTINE_AND_CDT", uma_utilization=0.30)

    # 5. Router + HTML integration tokens
    router_text = Path("projects/last_tribe_vulkan_hybrid_showcase/hub_router.py").read_text(encoding="utf-8")
    assert "/api/showcase/scenario_synthesizer" in router_text
    assert "synergy-encounter-box" in Path("projects/last_tribe_vulkan_hybrid_showcase/web/best_practices_game.html").read_text(encoding="utf-8")
    v2_text = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html").read_text(encoding="utf-8")
    assert "btn-synth-encounter" in v2_text and "v2-encounter-box" in v2_text


def test_lost_heaven_krystal_hybrid_routes_and_invariants() -> None:
    """Verify Lost Heaven x Krystal Hybrid Three-Space transitions, invariants, and web/router wiring."""
    import http.server
    import threading
    import urllib.error
    import urllib.request

    from projects.last_tribe_vulkan_hybrid_showcase import hub_router
    from projects.last_tribe_vulkan_hybrid_showcase.lost_heaven_hybrid import (
        create_initial_lost_heaven_state,
        evaluate_lost_heaven_hybrid_step,
    )

    init = create_initial_lost_heaven_state(profile_id="RENDER_BALANCED_UMA", uma_utilization=0.36)
    assert init["status"] == "OK"
    assert init["vital_max_hp"] == 6
    assert len(init["districts"]) == 5
    s0 = init["state"]
    assert s0["batch_id"] == 104 and s0["active_delta_q"] == 0

    # T5 causal topology switch + T12 commit
    s1_res = evaluate_lost_heaven_hybrid_step(
        s0, district_id="little_italy", mcp_cause="ROW_MISS", t7_phase="SHADOW_COMPUTE", action="step"
    )
    assert s1_res["state"]["t5_topology"] == "TOPOLOGY_G1_COALESCED_SOA"
    assert s1_res["state"]["authority_disposition"] == "COMMIT_AUTHORITATIVE"
    assert s1_res["state"]["batch_id"] == 105

    # SCANOUT phase holds speculative branch in READY_HOLD without incrementing batch
    s_scan = evaluate_lost_heaven_hybrid_step(
        s1_res["state"], mcp_cause="ROW_MISS", t7_phase="SCANOUT", action="step"
    )
    assert s_scan["state"]["feasibility_status"] == "SCANOUT_HOLD"
    assert s_scan["state"]["authority_disposition"] == "READY_HOLD"
    assert s_scan["state"]["batch_id"] == 105

    # Constitutional vetoes: UMA >= 0.78, VITAL_MAX_HP > 6, NaN residual -> ContractViolation
    with pytest.raises(ContractViolation):
        evaluate_lost_heaven_hybrid_step(s0, uma_utilization=0.82)
    with pytest.raises(ContractViolation):
        evaluate_lost_heaven_hybrid_step(s0, vital_hp=7)
    with pytest.raises(ContractViolation):
        evaluate_lost_heaven_hybrid_step(s0, residual_temp_c=float("nan"))

    # Live HTTP router verification
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def send_json(self, data: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def send_text(self, text: str, content_type: str = "text/html; charset=utf-8", status: int = 200) -> None:
            raw = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            hub_router.handle_showcase_request(self, "GET")

        def do_POST(self) -> None:
            hub_router.handle_showcase_request(self, "POST")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/api/showcase/lost_heaven_hybrid", timeout=5.0) as resp:
            html_body = resp.read().decode("utf-8")
        assert "Lost Heaven" in html_body and "/api/showcase/lost_heaven_api" in html_body

        with urllib.request.urlopen(f"{base}/api/showcase/lost_heaven_api", timeout=5.0) as resp:
            api_init = json.loads(resp.read().decode("utf-8"))
        assert api_init["status"] == "OK" and api_init["vital_max_hp"] == 6

        req = urllib.request.Request(
            f"{base}/api/showcase/lost_heaven_api",
            data=json.dumps({"action": "step", "state": api_init["state"], "uma_utilization": 0.82}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5.0)
        try:
            assert exc_info.value.code == 400
            veto_body = json.loads(exc_info.value.read().decode("utf-8"))
            assert veto_body["status"] == "VETO" and veto_body["delta_s"] == 0
        finally:
            exc_info.value.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    v2_text = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html").read_text(encoding="utf-8")
    assert "btn-lost-heaven-hybrid" in v2_text and "/api/showcase/lost_heaven_hybrid" in v2_text
