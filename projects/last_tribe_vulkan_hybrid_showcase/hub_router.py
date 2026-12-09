#!/usr/bin/env python3
"""
LAST TRIBE × KRYSTAL STACK // ISOLATED MISSION CONTROL SHOWCASE HTTP ROUTER
===========================================================================
Cleanly bridges `krystal_web_hub/server.py` (`/api/showcase/*`) to the isolated
`projects/last_tribe_vulkan_hybrid_showcase/` engine without coupling game logic
into core `krystal_kernel` or `krystal_web_hub` internals.

Constitutional Invariants:
  - VITAL_MAX_HP == 6 (ContractViolation -> HTTP 400, Delta S == 0)
  - Capped POST body (max 65,536 bytes)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.action_knowledge_model import ActionKnowledgeBase
from projects.last_tribe_vulkan_hybrid_showcase.derived_game_pattern_io_modules import (
    evaluate_all_derived_pattern_io,
)
from projects.last_tribe_vulkan_hybrid_showcase.godot_mortar_benchmark_template import (
    HexStepwiseMortarBenchmarkTemplate,
)
from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
    ART_DIRECTOR_MODE_DIRECTIVES,
    ModularDisplaySystem,
    PredictiveEventChannel,
    ProceduralSceneCompositor,
    PromptCompositionSolver,
    SelfImprovingCalibrationModule,
    Sims3SocialMatrixAndLLMSubsystem,
    TransitionCombinatoricsEngine,
)
from projects.last_tribe_vulkan_hybrid_showcase.aaa_knowledge_pipeline import AAAKnowledgePipeline
from projects.last_tribe_vulkan_hybrid_showcase.spatial_movement_bounds_and_adventure_ms import (
    AdventureParallelAIMicroservice,
    HardwareSemaphoreScenePipeline,
    SpatialMovementBoundsSolver,
)
from projects.last_tribe_vulkan_hybrid_showcase.algebraic_formation_tactics import evaluate_guardian_formation
from projects.last_tribe_vulkan_hybrid_showcase.best_practices_game_engine import (
    create_initial_game_state,
    list_recorded_runs,
    step_best_practices_game,
)
from projects.last_tribe_vulkan_hybrid_showcase.experimental_theory_aggregator import (
    aggregate_experimental_theories,
)
from projects.last_tribe_vulkan_hybrid_showcase.lost_heaven_hybrid import (
    create_initial_lost_heaven_state,
    evaluate_lost_heaven_hybrid_step,
)
from projects.last_tribe_vulkan_hybrid_showcase.lost_heaven_scenarios import (
    LostHeavenConvoySession,
)
from projects.last_tribe_vulkan_hybrid_showcase.logistics_os_language_pack import (
    discover_os_features_as_language_pack,
)
from projects.last_tribe_vulkan_hybrid_showcase.cross_module_integration_structures import (
    audit_legacy_code_traces,
    reinterpret_legacy_sdk_state,
)
from projects.last_tribe_vulkan_hybrid_showcase.adaptive_threshold_sweep import (
    run_two_stage_threshold_calibration,
    simulate_positive_threshold_sweep,
)
from projects.last_tribe_vulkan_hybrid_showcase.biome_environment_interpreter import (
    interpret_all_biome_environments,
    interpret_biome_environment,
)
from projects.last_tribe_vulkan_hybrid_showcase.pattern_algorithm_abstractions import (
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
    GLOBAL_SKILL_LEARNING_ENGINE,
    adapt_display_capabilities,
    inspect_display_layers_repository,
)
from projects.last_tribe_vulkan_hybrid_showcase.asset_timeline_composer import (
    compose_asset_timeline,
    list_shortcut_macros,
)
from projects.last_tribe_vulkan_hybrid_showcase.linux_runtime_tuner import (
    run_pure_linux_app_finetune,
)
from projects.last_tribe_vulkan_hybrid_showcase.qualified_extension_sorter import (
    discover_available_extensions,
    qualify_and_sort_extensions,
)
from projects.last_tribe_vulkan_hybrid_showcase.rubiks_cube_pattern_ruleset import (
    analyze_rubik_procedural_variations,
    list_rubik_pattern_templates,
)
from projects.last_tribe_vulkan_hybrid_showcase.main_perception_synthesizer import (
    synthesize_main_perception_display,
)
from projects.last_tribe_vulkan_hybrid_showcase.user_interaction_dialog_system import (
    synthesize_user_interaction_dialog,
)
from projects.last_tribe_vulkan_hybrid_showcase.mortar_timeline_bridge import (
    synchronize_mortar_range_with_timeline,
)
from projects.last_tribe_vulkan_hybrid_showcase.shuffle_mod_ruleset_engine import (
    list_shuffle_rulesets,
    run_ruleset_shuffle_mod,
)
from projects.last_tribe_vulkan_hybrid_showcase.skills_library import (
    list_skills_library,
)
from projects.last_tribe_vulkan_hybrid_showcase.terminal_script_llm_assistant import (
    configure_terminal_script,
)
from projects.last_tribe_vulkan_hybrid_showcase.timeline_possibility_autoconfigurator import (
    autoconfigure_possibilities_from_timeline,
)
from projects.last_tribe_vulkan_hybrid_showcase.purpose_root_synthesizer import (
    compose_feature_from_purpose_roots,
    synthesize_purpose_roots_overview,
)
from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine import (
    autocomplete_ui_stream,
    list_layout_loop_library,
)
from src.python.krystal_sdk import Phase as LegacySdkPhase, State as LegacySdkState
from projects.last_tribe_vulkan_hybrid_showcase.dual_game_modes import (
    DUAL_GAME_MODES_SPEC,
    resolve_demo_teaser_action,
    validate_dual_modes_schema,
)
from projects.last_tribe_vulkan_hybrid_showcase.future_scene_sensor_bridge import (
    FutureSceneSensorBridge,
    UnknownFrameSlot,
)
from projects.last_tribe_vulkan_hybrid_showcase.procedural_sector_generator import (
    craft_combat_item,
    gather_materials_along_travel,
    generate_geodetic_adventure_biome,
    generate_procedural_sector,
)

_LOST_HEAVEN_SESSION = LostHeavenConvoySession()
_TEASER_DEMAND_COUNTER: Dict[str, int] = {}
_FUTURE_SENSOR_BRIDGE = FutureSceneSensorBridge()
from projects.last_tribe_vulkan_hybrid_showcase.purposeful_artifact_forge import (
    GEOMETRY_BLUEPRINTS,
    PURPOSE_DEFINITIONS,
    list_forged_artifacts,
    synthesize_and_audit_artifact,
)
from projects.last_tribe_vulkan_hybrid_showcase.purposeful_scenario_synthesizer import (
    evaluate_artifact_synergy,
    resolve_tactical_encounter_choice,
    synthesize_tactical_encounter,
)
from projects.last_tribe_vulkan_hybrid_showcase.render_pipeline_algorithms import (
    compute_hysteretic_lod_step,
    verify_render_pipeline_state,
)
from projects.last_tribe_vulkan_hybrid_showcase.tactical_enemy_director import TacticalEnemyDirector
from projects.last_tribe_vulkan_hybrid_showcase.uma_zero_gc_connector import evaluate_uma_connector_request
from projects.last_tribe_vulkan_hybrid_showcase.xerj_dusan_krystal_synthesis import run_unified_synthesis_probe
from projects.last_tribe_vulkan_hybrid_showcase.platform_peak_assets import run_all_platform_peak_assets
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    GRAPHQL_SCHEMA_SDL,
    STRUCTURAL_PRESETS,
    emit_purposeful_taxonomy_log,
    evaluate_distribution_sheaf_theory,
    execute_graphql_preset_operation,
    fetch_purposeful_taxonomy_logs,
    get_windows_cooperation_resource_matrix,
    list_scene_preset_bindings,
    run_openvino_governed_control_step,
    validate_and_export_tuner_config,
)
from projects.last_tribe_vulkan_hybrid_showcase.showcase_engine import (
    AccelerationCalibrationLoop,
    BackOfficeManagerAndLoreAuditScaler,
    BranchAlignmentDebugger,
    FrameRateSynchronizedScenarioGenerator,
    GoogleMapsArLocationGenerator,
    KrystalMultiTensorTacticalModel,
    LocalComputeUtilizationPredictor,
    PersistentSceneMemoryGenerator,
    SovereignScenarioAndDlcHorizonEngine,
    SpatialDirectiveSpec,
    UnthrottledGoCoreObserverAndArCorpusBridge,
    WslGnomeMultimodalPodBackend,
)
from projects.last_tribe_vulkan_hybrid_showcase.wsl_gnome_pod_daemon import WslGnomePodDaemonBridge

MAX_SHOWCASE_BODY_BYTES: int = 65_536


def is_showcase_path(raw_path: str) -> bool:
    route = raw_path.split("?", 1)[0].rstrip("/")
    return route == "/api/showcase" or route.startswith("/api/showcase/")


def _read_capped_json_body(handler: Any) -> Dict[str, Any]:
    raw_len = handler.headers.get("Content-Length", "0")
    try:
        length = int(raw_len)
    except ValueError as exc:
        raise ContractViolation("Invalid Content-Length header", violation_code="ERR_HTTP_LEN") from exc
    if length < 0 or length > MAX_SHOWCASE_BODY_BYTES:
        raise ContractViolation(
            f"Payload size {length} exceeds cap {MAX_SHOWCASE_BODY_BYTES}",
            violation_code="ERR_HTTP_BODY_CAP",
        )
    if length == 0:
        return {}
    raw = handler.rfile.read(length).decode("utf-8", errors="replace")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ContractViolation("Malformed JSON payload", violation_code="ERR_HTTP_JSON") from exc
    if not isinstance(parsed, dict):
        raise ContractViolation("JSON payload must be an object", violation_code="ERR_HTTP_JSON_OBJ")
    return parsed


_UI_TELEMETRY_EVENTS: List[Dict[str, Any]] = []
_UI_TELEMETRY_TOTAL: int = 0
_UI_TELEMETRY_SURFACES: Dict[str, int] = {}


def record_ui_telemetry_event(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Records bounded cross-UI telemetry while enforcing VITAL_MAX_HP and UMA < 0.78."""
    global _UI_TELEMETRY_TOTAL
    uma = float(payload.get("uma_utilization", 0.34))
    fps = float(payload.get("fps", 60.0))
    vital_hp = int(payload.get("vital_hp", VITAL_MAX_HP))
    if not math.isfinite(uma) or uma < 0.0 or uma >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"Telemetry UMA {uma} violates < {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
            violation_code="ERR_TELEMETRY_UMA",
        )
    if not math.isfinite(fps) or fps < 0.0:
        raise ContractViolation("Telemetry FPS must be finite and >= 0", violation_code="ERR_TELEMETRY_FPS")
    if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
        raise ContractViolation(
            f"Telemetry vital_hp {vital_hp} violates VITAL_MAX_HP == {VITAL_MAX_HP}",
            violation_code="ERR_TELEMETRY_HP",
        )

    surface = str(payload.get("surface", "unknown_surface"))[:48]
    event_type = str(payload.get("event_type", "ui_action"))[:48]
    entry = {
        "surface": surface,
        "event_type": event_type,
        "fps": round(fps, 1),
        "uma_utilization": round(uma, 4),
        "vital_hp": vital_hp,
        "detail": payload.get("detail") if isinstance(payload.get("detail"), dict) else {},
        "ts_iso": str(payload.get("ts_iso", ""))[:32],
    }
    _UI_TELEMETRY_EVENTS.insert(0, entry)
    if len(_UI_TELEMETRY_EVENTS) > 120:
        del _UI_TELEMETRY_EVENTS[120:]
    _UI_TELEMETRY_TOTAL += 1
    _UI_TELEMETRY_SURFACES[surface] = _UI_TELEMETRY_SURFACES.get(surface, 0) + 1
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "total_tracked": _UI_TELEMETRY_TOTAL,
        "surfaces": dict(_UI_TELEMETRY_SURFACES),
        "recent_events": _UI_TELEMETRY_EVENTS[:20],
    }


def handle_showcase_request(handler: Any, method: str) -> None:
    parsed = urlparse(handler.path)
    route = parsed.path.rstrip("/")
    qs = parse_qs(parsed.query)

    try:
        if route == "/api/showcase/telemetry_track":
            if method == "POST":
                body = _read_capped_json_body(handler)
                handler.send_json(record_ui_telemetry_event(body))
                return
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "total_tracked": _UI_TELEMETRY_TOTAL,
                    "surfaces": dict(_UI_TELEMETRY_SURFACES),
                    "recent_events": _UI_TELEMETRY_EVENTS[:25],
                }
            )
            return

        if method == "GET" and route == "/api/showcase/status":
            audit = BranchAlignmentDebugger.audit_workspace_and_branches()
            go_obs = UnthrottledGoCoreObserverAndArCorpusBridge.scrape_isolated_telemetry_snapshot()
            local_pred = LocalComputeUtilizationPredictor.predict_local_requirements(target_fps=120, active_pvp_arenas=1)
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "branch_audit": audit,
                    "go_core_observer": go_obs,
                    "local_compute_prediction": local_pred,
                }
            )
            return

        if method == "GET" and route == "/api/showcase/pvp_step":
            tribe = str(qs.get("tribe", ["crystal"])[0])
            bonus_tier = int(qs.get("bonus_tier", ["3"])[0])
            uma = float(qs.get("uma", ["0.34"])[0])
            directive = SpatialDirectiveSpec(
                directive_id="HUB_PVP_STEP",
                scene_id="DEMO_01_TABLETOP_6ZONE_SYNC",
                tribe=tribe,
                terrain_function="border",
                seed=101,
                hex_radius=3,
                base_radius_px=140.0,
                harmonic_lobes=6,
                payload_bytes=16384,
                uma_utilization=uma,
                voltage_v=11.4,
                resistance_ohms=1.8,
            )
            kmttm = KrystalMultiTensorTacticalModel.evaluate_and_calibrate(directive, bonus_tier=bonus_tier)
            pod = WslGnomeMultimodalPodBackend().orchestrate_pod_session({"webgpu": True, "webgl2": True}, uma_utilization=uma)
            gen = PersistentSceneMemoryGenerator()
            gen.generate_and_memorize_scene(directive)
            paced = FrameRateSynchronizedScenarioGenerator(gen).synthesize_into_engine_refresh_rate(refresh_hz=120)
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "kmttm_16d": kmttm,
                    "wsl_gnome_pod": pod,
                    "frame_paced_scenario": paced,
                }
            )
            return

        if route == "/api/showcase/gmaps_ar":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            city = str(body.get("city", qs.get("city", ["bratislava_castle_danube"])[0]))
            folds = int(body.get("dihedral_folds_n", qs.get("folds", ["6"])[0]))
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.38"])[0]))
            ar_res = GoogleMapsArLocationGenerator.transform_city_to_ar_location(
                city_key=city,
                dihedral_folds_n=folds,
                uma_utilization=uma,
                memory_gen=PersistentSceneMemoryGenerator(),
            )
            handler.send_json({"status": "OK", **ar_res})
            return

        if method == "POST" and route == "/api/showcase/calibration_loop":
            body = _read_capped_json_body(handler)
            steps = int(body.get("steps", 4))
            vital_hp = int(body.get("vital_max_hp", VITAL_MAX_HP))
            res = AccelerationCalibrationLoop.run_stepwise_loop(steps=steps, vital_hp=vital_hp)
            handler.send_json({"status": "OK", **res})
            return

        if method == "POST" and route == "/api/showcase/backoffice":
            body = _read_capped_json_body(handler)
            events = body.get("events", [])
            vital_hp = int(body.get("vital_max_hp", VITAL_MAX_HP))
            res = BackOfficeManagerAndLoreAuditScaler.scale_user_inputs_for_backoffice(events, vital_hp=vital_hp)
            handler.send_json({"status": "OK", **res})
            return

        if method == "POST" and route == "/api/showcase/scenario_horizon":
            body = _read_capped_json_body(handler)
            psi = float(body.get("wave_disturbance_delta_psi", 0.15))
            dlc = str(body.get("owned_dlc_id", "DLC_01_HORIZON_CROSSING_PACK"))
            vital_hp = int(body.get("vital_max_hp", VITAL_MAX_HP))
            res = SovereignScenarioAndDlcHorizonEngine.evaluate_player_choice_and_horizon(
                wave_disturbance_delta_psi=psi,
                owned_dlc_id=dlc,
                vital_hp=vital_hp,
            )
            handler.send_json({"status": "OK", **res})
            return

        if route == "/api/showcase/pod_daemon":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.34"])[0]))
            gear = int(body.get("gear", qs.get("gear", ["3"])[0]))
            vital_hp = int(body.get("vital_max_hp", VITAL_MAX_HP))
            res = WslGnomePodDaemonBridge().run_pod_daemon_tick(
                client_capabilities=body.get("client_capabilities"),
                uma_utilization=uma,
                gear=gear,
                vital_hp=vital_hp,
            )
            handler.send_json({"status": "OK", **res})
            return

        if route == "/api/showcase/mortar_hex_benchmark":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            oq = int(body.get("origin_q", qs.get("oq", ["-2"])[0]))
            or_ = int(body.get("origin_r", qs.get("or", ["1"])[0]))
            tq = int(body.get("target_q", qs.get("tq", ["2"])[0]))
            tr = int(body.get("target_r", qs.get("tr", ["-1"])[0]))
            biome = str(body.get("biome", qs.get("biome", ["GLACIER"])[0]))
            tribe = str(body.get("tribe", qs.get("tribe", ["crystal"])[0]))
            preset_id = str(body.get("preset_id", qs.get("preset", ["PRESET_INTEL_UMA_24GB_120HZ"])[0]))
            vel = float(body.get("muzzle_velocity_mps", qs.get("v", ["36.0"])[0]))
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.34"])[0]))
            vital_hp = int(body.get("vital_max_hp", VITAL_MAX_HP))
            res = HexStepwiseMortarBenchmarkTemplate.evaluate_benchmark_turn(
                origin_q=oq,
                origin_r=or_,
                target_q=tq,
                target_r=tr,
                biome=biome,
                tribe=tribe,
                preset_id=preset_id,
                muzzle_velocity_mps=vel,
                uma_utilization=uma,
                vital_hp=vital_hp,
                run_live_llm_probe=bool(body.get("run_live_llm_probe", True)),
            )
            handler.send_json({"status": "OK", **res})
            return

        if route == "/api/showcase/chatbot":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            query = str(body.get("query", qs.get("q", ["Vysvetli mortar a Krystal vykon"])[0]))
            biome = str(body.get("biome", qs.get("biome", ["GLACIER"])[0]))
            tribe = str(body.get("tribe", qs.get("tribe", ["crystal"])[0]))
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.34"])[0]))
            vital_hp = int(body.get("vital_max_hp", VITAL_MAX_HP))
            res = HexStepwiseMortarBenchmarkTemplate.answer_showcase_chatbot(
                query=query,
                biome=biome,
                tribe=tribe,
                uma_utilization=uma,
                vital_hp=vital_hp,
            )
            handler.send_json({"status": "OK", **res})
            return

        if route == "/api/showcase/knowledge_segments":
            kb = ActionKnowledgeBase()
            if method == "POST":
                body = _read_capped_json_body(handler)
                act_res = kb.record_action(
                    action_type=str(body.get("action_type", "BENCHMARK_INTERACTION")),
                    segment_target=str(body.get("segment_target", "SEG_1_FROST_BASTION")),
                    uma_utilization=float(body.get("uma_utilization", 0.34)),
                    vital_hp=int(body.get("vital_max_hp", VITAL_MAX_HP)),
                    mission_completed=body.get("mission_completed"),
                    state_delta=body.get("state_delta"),
                )
                handler.send_json({"status": "OK", "action_receipt": act_res, "summary": kb.export_summary()})
                return
            handler.send_json({"status": "OK", **kb.export_summary()})
            return

        if route == "/api/showcase/enemy_strategy":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = TacticalEnemyDirector.evaluate_synchronized_turn(
                player_q=int(body.get("player_q", qs.get("pq", ["-3"])[0])),
                player_r=int(body.get("player_r", qs.get("pr", ["0"])[0])),
                enemy_q=int(body.get("enemy_q", qs.get("eq", ["3"])[0])),
                enemy_r=int(body.get("enemy_r", qs.get("er", ["0"])[0])),
                player_hp=int(body.get("player_hp", VITAL_MAX_HP)),
                enemy_hp=int(body.get("enemy_hp", VITAL_MAX_HP)),
                difficulty=str(body.get("difficulty", qs.get("difficulty", ["tactical_fair"])[0])),
                movement_archetype=str(body.get("movement_archetype", qs.get("archetype", ["FLANK_SKIRMISHER"])[0])),
                wave_disturbance_delta_psi=float(body.get("wave_disturbance_delta_psi", 0.12)),
                uma_utilization=float(body.get("uma_utilization", 0.34)),
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/witcher_contract":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = TacticalEnemyDirector.synthesize_witcher_contract_encounter(
                sector_id=str(body.get("sector_id", qs.get("sector_id", ["SEC_TATRY_DUNAJ_01"])[0])),
                city_key=str(body.get("city_key", qs.get("city", ["bratislava_castle_danube"])[0])),
                player_q=int(body.get("player_q", qs.get("pq", ["0"])[0])),
                player_r=int(body.get("player_r", qs.get("pr", ["0"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.34"])[0])),
                chosen_branch=body.get("branch", qs.get("branch", [None])[0]),
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/mode_showcase":
            city_key = str(qs.get("city", ["bratislava_castle_danube"])[0])
            uma = float(qs.get("uma", ["0.34"])[0])
            if not math.isfinite(uma) or uma < 0.0 or uma >= UMA_SATURATION_THRESHOLD:
                raise ContractViolation(f"UMA {uma} violates < {UMA_SATURATION_THRESHOLD} (Delta S = 0)", violation_code="ERR_MODE_UMA")
            sector = generate_geodetic_adventure_biome(city_key=city_key, traversal_index=0, uma_utilization=uma)
            witcher = TacticalEnemyDirector.synthesize_witcher_contract_encounter(
                sector_id=sector["sector_id"], city_key=city_key, uma_utilization=uma
            )
            handler.send_json(
                {
                    "status": "OK",
                    "authoritative_state": {
                        "vital_max_hp": VITAL_MAX_HP,
                        "uma_utilization": uma,
                        "sector_id": sector["sector_id"],
                        "city_key": city_key,
                        "render_ne_state": True,
                    },
                    "projections": [
                        {
                            "mode_id": "WITCHER_3D_CONTRACT",
                            "title": "3D Tatry & Dunaj · Zaklínačský Súboj",
                            "url": "/api/showcase/krystal_engine_v2",
                            "visual_spec": "Three.js PBR + Blender GLB + Symplectic Dual Lunge",
                            "summary": witcher["witcher_contract"]["title"],
                        },
                        {
                            "mode_id": "LOST_HEAVEN_NOIR_CONVOY",
                            "title": "Lost Heaven Noir · Mestský Konvoj",
                            "url": "/api/showcase/lost_heaven_hybrid",
                            "visual_spec": "Canvas 2D Noir-Gold + Three-Space T7 Sync",
                            "summary": sector["geodetic_biome_anchor"]["biome_archetype"],
                        },
                        {
                            "mode_id": "TABLETOP_CODEX_VATS",
                            "title": "Kódex & WebGL2 Taktická Aréna",
                            "url": "/api/showcase/best_practices_game",
                            "visual_spec": "6-Zone VATS + KMB1 Bitboard + Hex Strategy",
                            "summary": f"{len(sector['hex_plates'])} hex plates / {len(sector['travel_roads'])} roads",
                        },
                        {
                            "mode_id": "MISSION_CONTROL_STATE_B",
                            "title": "Design System v2.0 & Live Telemetria",
                            "url": "/ui-kit",
                            "visual_spec": "Obsidian Flat Bento + Cross-UI Telemetry Ring",
                            "summary": f"Aesthetic score {sector['aesthetic_synthesis']['overall_aesthetic_score']}",
                        },
                    ],
                }
            )
            return
        if route == "/api/showcase/pattern_io":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = evaluate_all_derived_pattern_io(
                system_id=str(body.get("system_id", qs.get("system", ["ARENA_REACTIVE_SKIRMISH"])[0])),
                q=int(body.get("q", qs.get("q", ["0"])[0])),
                r=int(body.get("r", qs.get("r", ["0"])[0])),
                biome=str(body.get("biome", qs.get("biome", ["TOXIC_SWAMP"])[0])),
                reaction_ms=float(body.get("reaction_ms", qs.get("reaction_ms", ["190"])[0])),
                incoming_dmg=int(body.get("incoming_dmg", 2)),
                combo_chain=int(body.get("combo_chain", 2)),
                player_hp=int(body.get("player_hp", VITAL_MAX_HP)),
                wave_psi=float(body.get("wave_psi", 0.14)),
                uma_utilization=float(body.get("uma_utilization", 0.34)),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/synthesis_diff":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = run_unified_synthesis_probe(
                tribe=str(body.get("tribe", qs.get("tribe", ["crystal"])[0])),
                tile_id=str(body.get("tile_id", qs.get("tile", ["m5_s0"])[0])),
                biome=str(body.get("biome", qs.get("biome", ["TOXIC_SWAMP"])[0])),
                voltage_v=float(body.get("voltage_v", 3.4)),
                resistance_ohms=float(body.get("resistance_ohms", 1.0)),
                uma_utilization=float(body.get("uma_utilization", 0.36)),
                vital_hp=int(body.get("vital_max_hp", VITAL_MAX_HP)),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/webgl2_arena":
            arena_path = Path(__file__).resolve().parent / "web" / "krystal_stack_webgl2_arena.html"
            if not arena_path.is_file():
                handler.send_json({"status": "NOT_FOUND", "error": f"Missing {arena_path.name}"}, status=404)
                return
            handler.send_text(arena_path.read_text(encoding="utf-8"), content_type="text/html; charset=utf-8", status=200)
            return

        if route == "/api/showcase/krystal_engine_v2":
            v2_path = Path(__file__).resolve().parent / "web" / "krystal_engine_v2.html"
            if not v2_path.is_file():
                handler.send_json({"status": "NOT_FOUND", "error": f"Missing {v2_path.name}"}, status=404)
                return
            handler.send_text(v2_path.read_text(encoding="utf-8"), content_type="text/html; charset=utf-8", status=200)
            return

        if route == "/api/showcase/chunks_and_characters":
            tile_count = int(qs.get("tiles", ["63"])[0])
            scale = float(qs.get("scale", ["1.58"])[0])
            uma = float(qs.get("uma", ["0.36"])[0])
            res = ProceduralSceneCompositor.build_chunked_arena_spec(
                tile_count=tile_count, combat_scale_multiplier=scale, uma_utilization=uma
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/hero_builds":
            cat = str(qs.get("category", ["STR"])[0])
            bld = str(qs.get("build", ["VANGUARD_AEGIS"])[0])
            char_id = qs.get("character", [None])[0]
            uma = float(qs.get("uma", ["0.36"])[0])
            res = ProceduralSceneCompositor.resolve_hero_build_spec(
                category_id=cat, build_id=bld, character_id=char_id, uma_utilization=uma
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/minecraft_biome_growth":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            coords = [tuple(c) for c in body.get("existing_coords", [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)])]
            res = ProceduralSceneCompositor.expand_minecraft_biome_chunks(
                existing_coords=coords,
                sophistication_score=int(body.get("sophistication_score", qs.get("sophistication", ["4"])[0])),
                incoming_players_count=int(body.get("incoming_players_count", qs.get("incoming", ["2"])[0])),
                map_elements_count=int(body.get("map_elements_count", len(coords))),
                seed=int(body.get("seed", qs.get("seed", ["42"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/display_layout":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            coords = [tuple(c) for c in body.get("existing_coords", [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)])]
            res = ModularDisplaySystem.compute_dynamic_grid_layout(
                existing_coords=coords,
                base_padding=float(body.get("padding", qs.get("padding", ["0.08"])[0])),
                base_margin=float(body.get("margin", qs.get("margin", ["0.14"])[0])),
                combat_scale=float(body.get("combat_scale", qs.get("scale", ["1.85"])[0])),
                extra_modules=body.get("extra_modules"),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/predictive_channel":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0]))
            cal = SelfImprovingCalibrationModule.step_calibration(
                observed_frame_ms=float(body.get("observed_frame_ms", qs.get("ft", ["16.6"])[0])),
                neighbor_density_avg=float(body.get("neighbor_density_avg", 3.6)),
                active_entities_per_hex=int(body.get("active_entities_per_hex", 3)),
                prev_ece=float(body.get("prev_ece", 0.18)),
                iteration=int(body.get("iteration", qs.get("iter", ["1"])[0])),
                uma_utilization=uma,
            )
            player_pred = PredictiveEventChannel.emit_event_prediction(
                actor_role="PLAYER_HERO",
                event_type=str(body.get("event_type", qs.get("event", ["MORTAR_VOLLEY"])[0])),
                origin_q=int(body.get("origin_q", qs.get("pq", ["-2"])[0])),
                origin_r=int(body.get("origin_r", qs.get("pr", ["0"])[0])),
                target_q=int(body.get("target_q", qs.get("eq", ["2"])[0])),
                target_r=int(body.get("target_r", qs.get("er", ["0"])[0])),
                turn_index=int(body.get("turn_index", 1)),
                horizon_hops=cal["calibrated_params"]["prediction_horizon_hops"],
                uma_utilization=uma,
            )
            npc_pred = PredictiveEventChannel.emit_event_prediction(
                actor_role="NPC_TRIAD_CHAMPION",
                event_type=str(body.get("npc_event", "NPC_FLANK")),
                origin_q=int(body.get("target_q", qs.get("eq", ["2"])[0])),
                origin_r=int(body.get("target_r", qs.get("er", ["0"])[0])),
                target_q=int(body.get("origin_q", qs.get("pq", ["-2"])[0])),
                target_r=int(body.get("origin_r", qs.get("pr", ["0"])[0])),
                turn_index=int(body.get("turn_index", 1)),
                horizon_hops=cal["calibrated_params"]["prediction_horizon_hops"],
                uma_utilization=uma,
            )
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "calibration": cal,
                    "player_prediction": player_pred,
                    "npc_prediction": npc_pred,
                }
            )
            return

        if route == "/api/showcase/art_director_modes":
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "modes": ART_DIRECTOR_MODE_DIRECTIVES,
                }
            )
            return

        if route == "/api/showcase/combinatorics_transition":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = TransitionCombinatoricsEngine.evaluate_transition(
                src_biome=str(body.get("src_biome", qs.get("sb", ["GLACIER"])[0])),
                src_arch=str(body.get("src_arch", qs.get("sa", ["BEVELED_HEX"])[0])),
                src_node=str(body.get("src_node", qs.get("sn", ["NONE"])[0])),
                src_elev=float(body.get("src_elev", qs.get("se", ["0.0"])[0])),
                dst_biome=str(body.get("dst_biome", qs.get("db", ["TOXIC_SWAMP"])[0])),
                dst_arch=str(body.get("dst_arch", qs.get("da", ["MONOLITH_PLINTH"])[0])),
                dst_node=str(body.get("dst_node", qs.get("dn", ["NONE"])[0])),
                dst_elev=float(body.get("dst_elev", qs.get("de", ["0.18"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/sims_llm_dialogue":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = Sims3SocialMatrixAndLLMSubsystem.interact_and_generate_dialogue(
                speaker_id=str(body.get("speaker_id", qs.get("speaker", ["STR_KNIGHT"])[0])),
                listener_id=str(body.get("listener_id", qs.get("listener", ["NPC_MAGE"])[0])),
                interaction=str(body.get("interaction", qs.get("interaction", ["BIOME_STORY_CHAT"])[0])),
                biome=str(body.get("biome", qs.get("biome", ["LUSH_FOREST"])[0])),
                active_operation=str(body.get("active_operation", "OP_GROVE_SYMBIOSIS_REGEN")),
                prev_affinity=int(body.get("prev_affinity", qs.get("affinity", ["10"])[0])),
                player_prompt=str(body.get("prompt", qs.get("prompt", [""])[0])),
                allow_live_llm=bool(body.get("allow_live_llm", False)),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/aaa_pipeline":
            res = AAAKnowledgePipeline.evaluate_cycle(
                cycle_index=int(qs.get("cycle", ["1"])[0]),
                observed_fps=float(qs.get("fps", ["60.0"])[0]),
                active_event=str(qs.get("event", ["MORTAR_VOLLEY"])[0]),
                active_op=str(qs.get("op", ["OP_OHM_SUPERCONDUCT_ARC"])[0]),
                biome=str(qs.get("biome", ["TOXIC_SWAMP"])[0]),
                uma_utilization=float(qs.get("uma", ["0.36"])[0]),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/compile_prompt_scene":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = PromptCompositionSolver.compile_from_prompt(
                prompt_text=str(body.get("prompt", qs.get("prompt", ["AAA Dota birds-eye lush forest stitched arena"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
                vital_hp=int(body.get("vital_max_hp", VITAL_MAX_HP)),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/adventure_movement_micro":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            q = int(body.get("q", qs.get("q", ["0"])[0]))
            r = int(body.get("r", qs.get("r", ["0"])[0]))
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0]))
            bounds = SpatialMovementBoundsSolver().compute_movement_spectrum(
                origin_q=q, origin_r=r, uma_utilization=uma
            )
            story = AdventureParallelAIMicroservice.dispatch_parallel_story_query(
                q=q,
                r=r,
                biome=str(body.get("biome", qs.get("biome", ["LUSH_FOREST"])[0])),
                movement_mode=str(body.get("movement_mode", qs.get("mode", ["BLINK_LEAP"])[0])),
                allow_live_llm=bool(body.get("allow_live_llm", False)),
                uma_utilization=uma,
            )
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "movement_bounds": bounds,
                    "parallel_adventure_story": story,
                }
            )
            return

        if route == "/api/showcase/semaphore_and_uma_scaler":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = HardwareSemaphoreScenePipeline.orchestrate_dual_scene(
                scene_1_phase=str(body.get("scene_1_phase", qs.get("phase", ["LIGHT_DISPLAY_ONLY"])[0])),
                scene_1_duty_pct=float(body.get("scene_1_duty_pct", qs.get("duty", ["0.22"])[0])),
                historical_runs_mb=body.get("historical_runs_mb"),
                scene_2_prompt=str(body.get("scene_2_prompt", qs.get("prompt", ["AAA Dota birds-eye glacier nexus 3 NPCs"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/action_signifiers":
            from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
                ActionMechanicsVisualRegistry,
            )

            body = _read_capped_json_body(handler) if method == "POST" else {}
            registry = ActionMechanicsVisualRegistry()
            custom_id = body.get("register_id")
            if custom_id:
                registry.register_mechanic_visual(
                    mechanic_id=str(custom_id),
                    primitive=str(body.get("primitive", "PRISM_HOLO")),
                    rgb=list(body.get("rgb", [0.40, 0.95, 0.85])),
                    compatible_surfaces=list(body.get("compatible_surfaces", ["LeyManaConduitSurface"])),
                    hud_tag=str(body.get("hud_tag", "Custom Mechanic")),
                    is_future_extensible=bool(body.get("is_future_extensible", True)),
                )
            include_future = str(body.get("include_future", qs.get("future", ["true"])[0])).lower() != "false"
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0]))
            preset_id = str(body.get("preset_id", qs.get("preset", ["PRESET_CRPG_SURFACE_COMBOS"])[0]))
            handler.send_json(
                registry.export_render_payload(
                    preset_id=preset_id,
                    include_future=include_future,
                    uma_utilization=uma,
                )
            )
            return

        if route == "/api/showcase/card_action_chain":
            from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
                CARD_ACTION_SEQUENCES,
                CardActionSequenceCompiler,
            )

            body = _read_capped_json_body(handler) if method == "POST" else {}
            card_id = str(body.get("card_id", qs.get("card_id", ["cryoLance"])[0]))
            origin = str(body.get("origin_tile", qs.get("origin", ["m0_s0"])[0]))
            target = str(body.get("target_tile", qs.get("target", ["m5_s0"])[0]))
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0]))
            res = CardActionSequenceCompiler.compile_sequence(
                card_id=card_id,
                origin_tile=origin,
                target_tile=target,
                uma_utilization=uma,
            )
            res["all_cards_supported"] = len(CARD_ACTION_SEQUENCES)
            handler.send_json(res)
            return
        if route == "/api/showcase/protagonist_anim_presets":
            from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
                ProtagonistAnimationPresetRegistry,
            )

            body = _read_capped_json_body(handler) if method == "POST" else {}
            role = body.get("role", qs.get("role", [None])[0])
            preset_id = body.get("preset_id", qs.get("preset_id", [None])[0])
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0]))
            if role and preset_id:
                handler.send_json(
                    ProtagonistAnimationPresetRegistry.resolve_role_preset(
                        role=str(role), preset_id=str(preset_id), uma_utilization=uma
                    )
                )
            else:
                handler.send_json(
                    ProtagonistAnimationPresetRegistry.export_all_role_defaults(uma_utilization=uma)
                )
            return

        if route == "/api/showcase/tactical_32_synthesis":
            from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
                Combinatorial32PatternSynthesizer,
            )

            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = Combinatorial32PatternSynthesizer.synthesize_32_combinations(
                player_hp=int(body.get("player_hp", qs.get("player_hp", ["6"])[0])),
                enemy_hp=int(body.get("enemy_hp", qs.get("enemy_hp", ["6"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
                player_tile=str(body.get("player_tile", qs.get("player_tile", ["m3_s0"])[0])),
                ally_tile=str(body.get("ally_tile", qs.get("ally_tile", ["m4_s0"])[0])),
                npc_tile=str(body.get("npc_tile", qs.get("npc_tile", ["m5_s0"])[0])),
            )
            handler.send_json(res)
            return


        if route == "/api/showcase/expansion_regulator":
            from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
                ExpansionTravelEncounterRegulator,
            )

            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = ExpansionTravelEncounterRegulator.evaluate_expansion_request(
                current_tiles_count=int(body.get("current_tiles_count", qs.get("tiles", ["63"])[0])),
                travel_hops_to_nearest_encounter=int(body.get("travel_hops_to_nearest_encounter", qs.get("hops", ["3"])[0])),
                active_encounters_count=int(body.get("active_encounters_count", qs.get("encounters", ["1"])[0])),
                requested_growth_hexes=int(body.get("requested_growth_hexes", qs.get("growth", ["7"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/state_multiplier":
            from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
                MatrixStateMultiplier,
            )

            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = MatrixStateMultiplier.derive_mode_functions(
                kernel_id=str(body.get("kernel_id", qs.get("kernel", ["THERMAL_OVERDRIVE_MODE"])[0])),
                player_hp=int(body.get("player_hp", qs.get("player_hp", ["6"])[0])),
                enemy_hp=int(body.get("enemy_hp", qs.get("enemy_hp", ["6"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/matrix_generator":
            from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
                MatrixGenerator,
            )

            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = MatrixGenerator.generate_ruleset_batch(
                seed=int(body.get("seed", qs.get("seed", ["1337"])[0])),
                multiplier_kernel=str(body.get("multiplier_kernel", qs.get("kernel", ["THERMAL_OVERDRIVE_MODE"])[0])),
                count=int(body.get("count", qs.get("count", ["8"])[0])),
                player_hp=int(body.get("player_hp", qs.get("player_hp", ["6"])[0])),
                enemy_hp=int(body.get("enemy_hp", qs.get("enemy_hp", ["6"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/world_architecture":
            from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
                HexWorldArchitectureGenerator,
            )

            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = HexWorldArchitectureGenerator.build_world_blueprint(
                seed=int(body.get("seed", qs.get("seed", ["2026"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0])),
            )
            handler.send_json(res)
            return
        if route == "/api/showcase/godot_asset":
            raw_name = str(qs.get("name", ["cybernetic_titan_mech.obj"])[0])
            safe_name = Path(raw_name).name
            if not safe_name.endswith(".obj") or safe_name != raw_name:
                handler.send_json({"status": "VETO", "error": "Invalid .obj asset name", "delta_s": 0}, status=400)
                return
            assets_dir = Path(__file__).resolve().parents[2] / "krystal_web_hub" / "godot_assets"
            asset_file = (assets_dir / safe_name).resolve()
            if assets_dir.resolve() not in asset_file.parents or not asset_file.is_file():
                handler.send_json({"status": "NOT_FOUND", "error": f"Asset missing: {safe_name}"}, status=404)
                return
            handler.send_text(asset_file.read_text(encoding="utf-8"), content_type="text/plain; charset=utf-8", status=200)
            return
        if route == "/api/showcase/glb_asset":
            raw_name = str(qs.get("name", ["generated_glb/krystal_bastion_castle.glb"])[0]).replace("\\", "/").lstrip("/")
            if not raw_name.endswith(".glb") or ".." in raw_name.split("/"):
                handler.send_json({"status": "VETO", "error": "Invalid .glb asset path", "delta_s": 0}, status=400)
                return
            assets_dir = Path(__file__).resolve().parents[2] / "krystal_web_hub" / "godot_assets"
            asset_file = (assets_dir / raw_name).resolve()
            if assets_dir.resolve() not in asset_file.parents or not asset_file.is_file():
                handler.send_json({"status": "NOT_FOUND", "error": f"GLB missing: {raw_name}"}, status=404)
                return
            payload = asset_file.read_bytes()
            handler.send_response(200)
            handler.send_header("Content-Type", "model/gltf-binary")
            handler.send_header("Content-Length", str(len(payload)))
            handler.send_header("Cache-Control", "public, max-age=3600")
            handler.end_headers()
            handler.wfile.write(payload)
            return

        if route == "/api/showcase/full_turn_pipeline":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            tribe = str(body.get("tribe", "crystal"))
            tile_id = str(body.get("tile_id", "m5_s0"))
            biome = str(body.get("biome", "TOXIC_SWAMP"))
            system_id = str(body.get("system_id", "ARENA_REACTIVE_SKIRMISH"))
            pq = int(body.get("player_q", -2))
            pr = int(body.get("player_r", 0))
            eq = int(body.get("enemy_q", 2))
            er = int(body.get("enemy_r", 0))
            p_hp = int(body.get("player_hp", VITAL_MAX_HP))
            e_hp = int(body.get("enemy_hp", VITAL_MAX_HP))
            uma = float(body.get("uma_utilization", 0.36))
            psi = float(body.get("wave_psi", 0.14))
            voltage_v = float(body.get("voltage_v", 3.4))
            resistance_ohms = float(body.get("resistance_ohms", 1.0))

            mortar = HexStepwiseMortarBenchmarkTemplate.evaluate_benchmark_turn(
                origin_q=pq,
                origin_r=pr,
                target_q=eq,
                target_r=er,
                biome=biome,
                tribe=tribe,
                uma_utilization=uma,
                vital_hp=p_hp if p_hp == VITAL_MAX_HP else VITAL_MAX_HP,
                run_live_llm_probe=False,
            )
            enemy_ai = TacticalEnemyDirector.evaluate_synchronized_turn(
                player_q=pq,
                player_r=pr,
                enemy_q=eq,
                enemy_r=er,
                player_hp=p_hp,
                enemy_hp=e_hp,
                wave_disturbance_delta_psi=psi,
                uma_utilization=uma,
            )
            pattern_io = evaluate_all_derived_pattern_io(
                system_id=system_id,
                q=pq,
                r=pr,
                biome=biome,
                reaction_ms=float(body.get("reaction_ms", 200.0)),
                incoming_dmg=enemy_ai.get("counter_damage", 1),
                combo_chain=int(body.get("combo_chain", 1)),
                player_hp=p_hp,
                wave_psi=psi,
                uma_utilization=uma,
            )
            synthesis = run_unified_synthesis_probe(
                tribe=tribe,
                tile_id=tile_id,
                biome=biome,
                voltage_v=voltage_v,
                resistance_ohms=resistance_ohms,
                uma_utilization=uma,
                vital_hp=p_hp,
            )
            kb_receipt = ActionKnowledgeBase().record_action(
                action_type=str(body.get("action_type", "FULL_TURN_SYNC")),
                segment_target=tile_id,
                uma_utilization=uma,
                vital_hp=p_hp,
                mission_completed=body.get("mission_completed"),
                state_delta={"enemy_next": [enemy_ai["next_q"], enemy_ai["next_r"]]},
            )
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "mortar": mortar["mortar_targeting_design"],
                    "enemy_ai": enemy_ai,
                    "pattern_io": pattern_io,
                    "synthesis": synthesis["model_features"],
                    "knowledge_receipt": kb_receipt,
                }
            )
            return

        if route == "/api/showcase/scene_compositor":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            market_id = str(body.get("market_preset_id", qs.get("market", ["MARKET_AAA_CINEMATIC_PAINTERLY"])[0]))
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0]))
            turn_idx = int(body.get("turn_index", qs.get("turn", ["1"])[0]))
            composed = ProceduralSceneCompositor.compose_cached_scene_protocol(
                market_preset_id=market_id, uma_utilization=uma, turn_index=turn_idx
            )
            coords = [tuple(c) for c in body.get("existing_coords", [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)])]
            frontier = ProceduralSceneCompositor.generate_procedural_frontier_ring(
                existing_coords=coords,
                batch_count=int(body.get("batch_count", 7)),
                seed=int(body.get("seed", turn_idx * 17 + 42)),
                market_preset_id=market_id,
                uma_utilization=uma,
            )
            handler.send_json({"status": "OK", "vital_max_hp": VITAL_MAX_HP, "compositor": composed, "frontier": frontier})
            return

        if route == "/api/showcase/uma_connector":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            if method != "POST":
                body = {
                    "uma_utilization": float(qs.get("uma", ["0.34"])[0]),
                    "action": str(qs.get("action", ["GREET_ENVOY"])[0]),
                    "city_id": str(qs.get("city", ["banovce"])[0]),
                    "map_scale": float(qs.get("scale", ["1.5"])[0]),
                }
            res = evaluate_uma_connector_request(body)
            handler.send_json(res)
            return

        if route == "/api/showcase/formations":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            raw_blocked = body.get("blocked_hexes") or []
            blocked = [(int(item[0]), int(item[1])) for item in raw_blocked if isinstance(item, (list, tuple)) and len(item) >= 2]
            res = evaluate_guardian_formation(
                class_id=str(body.get("class_id", qs.get("class", ["GUARD"])[0])),
                race_id=str(body.get("race_id", qs.get("race", ["HORALI"])[0])),
                doctrine_id=str(body.get("doctrine_id", qs.get("doctrine", ["INTERPOSE"])[0])),
                vip_q=int(body.get("vip_q", qs.get("vip_q", ["0"])[0])),
                vip_r=int(body.get("vip_r", qs.get("vip_r", ["0"])[0])),
                threat_q=int(body.get("threat_q", qs.get("threat_q", ["2"])[0])),
                threat_r=int(body.get("threat_r", qs.get("threat_r", ["-1"])[0])),
                turn_index=int(body.get("turn_index", qs.get("turn", ["1"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.34"])[0])),
                blocked_hexes=blocked,
                hero_hp=int(body.get("hero_hp", VITAL_MAX_HP)),
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/theory_aggregator":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = aggregate_experimental_theories(
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.34"])[0])),
                seed=int(body.get("seed", qs.get("seed", ["2026"])[0])),
                custom_trials=body.get("custom_trials") if isinstance(body.get("custom_trials"), list) else None,
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/best_practices_game":
            bp_path = Path(__file__).resolve().parent / "web" / "best_practices_game.html"
            if not bp_path.is_file():
                handler.send_json({"status": "NOT_FOUND", "error": f"Missing {bp_path.name}"}, status=404)
                return
            handler.send_text(bp_path.read_text(encoding="utf-8"), content_type="text/html; charset=utf-8", status=200)
            return

        if route == "/api/showcase/best_practices_api":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            if method != "POST" or str(body.get("action", "init")) == "init" or not isinstance(body.get("state"), dict):
                traj = str(body.get("trajectory_id", qs.get("trajectory", ["SAFE_AUDIT_PATH"])[0]))
                uma = float(body.get("uma_utilization", qs.get("uma", ["0.28"])[0]))
                res = create_initial_game_state(trajectory_id=traj, uma_utilization=uma)
            else:
                res = step_best_practices_game(
                    body["state"],
                    action=str(body.get("action", "")),
                    payload=body.get("payload") if isinstance(body.get("payload"), dict) else {},
                )
            handler.send_json(res)
            return

        if route == "/api/showcase/best_practices_runs":
            runs = list_recorded_runs(limit=10)
            victories = sum(1 for r in runs if r.get("victory"))
            best_score = max((int(r.get("best_practice_score", 0)) for r in runs), default=0)
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "runs": runs,
                    "victories": victories,
                    "best_score": best_score,
                }
            )
            return

        if route == "/api/showcase/render_pipeline":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            profile_id = str(body.get("profile_id", qs.get("profile", ["RENDER_ULTRA_GLSL"])[0]))
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.34"])[0]))
            if "measured_fps" in body:
                res = compute_hysteretic_lod_step(
                    current_profile_id=profile_id,
                    measured_fps=float(body["measured_fps"]),
                    dwell_frames=int(body.get("dwell_frames", 0)),
                    uma_utilization=uma,
                )
            else:
                res = verify_render_pipeline_state(
                    profile_id=profile_id,
                    draw_calls=int(body.get("draw_calls", qs.get("dc", ["120"])[0])),
                    draw_budget=int(body.get("draw_budget", 160)),
                    uma_utilization=uma,
                    total_instances=int(body.get("total_instances", 140)),
                    culled_instances=int(body.get("culled_instances", 48)),
                    vital_hp=int(body.get("vital_hp", VITAL_MAX_HP)),
                )
            handler.send_json(res)
            return

        if route == "/api/showcase/artifact_forge":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            if method == "POST" and (body.get("action") == "forge" or "name" in body or "purpose_id" in body):
                res = synthesize_and_audit_artifact(
                    name=str(body.get("name", "Krystal Sigil")),
                    purpose_id=str(body.get("purpose_id", "SURVIVAL_SHIELDING")),
                    geometry_id=str(body.get("geometry_id", "OCTAHEDRON_HALO")),
                    tribe_affinity=str(body.get("tribe_affinity", "HORALI")),
                    cycle=str(body.get("cycle", "CYCLE_THERMAL_HYSTERESIS_12F")),
                    methodology=str(body.get("methodology", "CDT_ABLATION")),
                    uma_utilization=float(body.get("uma_utilization", 0.32)),
                    vital_hp=int(body.get("vital_hp", VITAL_MAX_HP)),
                    persist=bool(body.get("persist", True)),
                )
                res["artifacts"] = list_forged_artifacts()
                handler.send_json(res)
                return
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "purposes": list(PURPOSE_DEFINITIONS.values()),
                    "geometries": GEOMETRY_BLUEPRINTS,
                    "artifacts": list_forged_artifacts(),
                }
            )
            return

        if route == "/api/showcase/scenario_synthesizer":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            area_id = str(body.get("area_id", qs.get("area", ["REGION_TATRY_DUNAJ"])[0]))
            uma = float(body.get("uma_utilization", qs.get("uma", ["0.30"])[0]))
            tribe = str(body.get("tribe_id", qs.get("tribe", ["HORALI"])[0]))
            art = body.get("artifact") if isinstance(body.get("artifact"), dict) else None
            pid = art.get("purpose_id") if art else body.get("purpose_id")
            if method == "POST" and ("choice_id" in body or body.get("action") == "resolve"):
                res = resolve_tactical_encounter_choice(
                    encounter_id=str(body.get("encounter_id", "")),
                    choice_id=str(body.get("choice_id", "")),
                    hero_hp=int(body.get("hero_hp", VITAL_MAX_HP)),
                    uma_utilization=uma,
                    brier_score=float(body.get("brier_score", 0.24)),
                    purpose_id=pid,
                    area_id=area_id,
                    tribe_affinity=tribe,
                )
                handler.send_json(res)
                return
            enc = synthesize_tactical_encounter(
                area_id=area_id,
                turn=int(body.get("turn", qs.get("turn", ["1"])[0])),
                uma_utilization=uma,
                purpose_id=pid,
                tribe_affinity=tribe,
                vital_hp=int(body.get("hero_hp", VITAL_MAX_HP)),
            )
            handler.send_json(enc)
            return

        if route == "/api/showcase/lost_heaven_hybrid":
            lh_path = Path(__file__).resolve().parent / "web" / "lost_heaven_hybrid.html"
            if not lh_path.is_file():
                handler.send_json({"status": "NOT_FOUND", "error": f"Missing {lh_path.name}"}, status=404)
                return
            handler.send_text(lh_path.read_text(encoding="utf-8"), content_type="text/html; charset=utf-8", status=200)
            return

        if route == "/api/showcase/lost_heaven_api":
            global _LOST_HEAVEN_SESSION
            body = _read_capped_json_body(handler) if method == "POST" else {}
            req_action = str(body.get("action", "init"))
            if req_action == "reset":
                _LOST_HEAVEN_SESSION = LostHeavenConvoySession()
                res = create_initial_lost_heaven_state(
                    profile_id=str(body.get("profile_id", "RENDER_BALANCED_UMA")),
                    uma_utilization=float(body.get("uma_utilization", 0.36)),
                )
                res["session_telemetry"] = _LOST_HEAVEN_SESSION.export_telemetry()
            elif req_action == "dispatch_convoy":
                res = _LOST_HEAVEN_SESSION.dispatch_convoy_horizon(
                    mcp_cause=str(body.get("mcp_cause", "BALANCED_NOMINAL")),
                    t7_phase=str(body.get("t7_phase", "SHADOW_COMPUTE")),
                    uma_utilization=float(body.get("uma_utilization", 0.34)),
                    residual_by_district=body.get("residual_by_district")
                    if isinstance(body.get("residual_by_district"), dict)
                    else None,
                    tolerance_c=float(body.get("tolerance_c", 2.0)),
                )
            elif method != "POST" or req_action == "init" or not isinstance(body.get("state"), dict):
                profile = str(body.get("profile_id", qs.get("profile", ["RENDER_BALANCED_UMA"])[0]))
                uma = float(body.get("uma_utilization", qs.get("uma", ["0.36"])[0]))
                res = create_initial_lost_heaven_state(profile_id=profile, uma_utilization=uma)
                res["session_telemetry"] = _LOST_HEAVEN_SESSION.export_telemetry()
            else:
                res = _LOST_HEAVEN_SESSION.step_district(
                    district_id=body.get("district_id"),
                    profile_id=body.get("profile_id"),
                    mcp_cause=body.get("mcp_cause"),
                    t7_phase=body.get("t7_phase"),
                    uma_utilization=body.get("uma_utilization"),
                    vital_hp=body.get("vital_hp"),
                    residual_temp_c=float(body.get("residual_temp_c", 0.12)),
                    tolerance_c=float(body.get("tolerance_c", 2.0)),
                    action=req_action,
                )
            handler.send_json(res)
            return

        if route == "/api/showcase/dual_game_modes":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            if method == "POST":
                res = resolve_demo_teaser_action(
                    teaser_item_id=str(body.get("teaser_item_id", "")),
                    action=str(body.get("action", "shadow_preview")),
                    owned_dlc_packs=body.get("owned_dlc_packs")
                    if isinstance(body.get("owned_dlc_packs"), list)
                    else None,
                    uma_utilization=float(body.get("uma_utilization", 0.34)),
                    interest_counter=_TEASER_DEMAND_COUNTER,
                )
                handler.send_json(res)
                return
            val = validate_dual_modes_schema()
            handler.send_json(
                {
                    "status": "OK",
                    "validation": val,
                    "spec": DUAL_GAME_MODES_SPEC,
                    "teaser_interest": dict(_TEASER_DEMAND_COUNTER),
                }
            )
            return

        if route == "/api/showcase/future_scene_sensor":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            act = str(body.get("action", "precache_and_sample"))
            slot_id = str(body.get("slot_id", qs.get("slot_id", ["E7_THERMAL_MOTION"])[0]))
            if method == "POST" and act == "materialize":
                res = _FUTURE_SENSOR_BRIDGE.materialize_sensor_output(
                    slot_id=slot_id,
                    measured_value=float(body.get("measured_value", 62.1)),
                    mcp_cause=str(body.get("mcp_cause", "ROW_MISS")),
                    tolerance_override=float(body["tolerance_override"]) if "tolerance_override" in body else None,
                )
                handler.send_json(res)
                return
            if method == "POST" and act == "register_dependency":
                deps = _FUTURE_SENSOR_BRIDGE.register_forward_dependency(
                    slot_id=slot_id,
                    consumer_id=str(body.get("consumer_id", "CentralIslandBridgeShader")),
                    stage=str(body.get("stage", "SCENE_PRECACHE")),
                    rollback_class=str(body.get("rollback_class", "SHADOW_PURE")),
                    max_tolerance=float(body.get("max_tolerance", 2.0)),
                )
                handler.send_json({"status": "OK", "slot_id": slot_id, "dependencies": deps})
                return
            slot = UnknownFrameSlot(
                slot_id=slot_id,
                dimension=str(body.get("dimension", "Celsius")),
                allowed_range=(
                    float(body.get("range_min", 58.0)),
                    float(body.get("range_max", 66.0)),
                ),
                current_measured_anchor=float(body.get("anchor", 60.0)),
                predicted_target=float(body.get("predicted_target", 62.0)),
                confidence=float(body.get("confidence", 0.85)),
            )
            res = _FUTURE_SENSOR_BRIDGE.precache_story_and_sample_sensor(
                story_id=str(body.get("story_id", "LOST_HEAVEN_BRIDGE_CROSSING")),
                slot=slot,
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.34"])[0])),
                t7_phase=str(body.get("t7_phase", qs.get("t7", ["SHADOW_COMPUTE"])[0])),
                mcp_cause=str(body.get("mcp_cause", "ROW_MISS")),
                supersample_factor=int(body.get("supersample_factor", 2)),
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/procedural_sector":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            act = str(body.get("action", qs.get("action", ["generate"])[0]))
            uma_val = float(body.get("base_uma_floor", qs.get("uma", ["0.14"])[0]))
            city_val = body.get("city") or qs.get("city", [None])[0]
            sector_id = str(body.get("sector_id", qs.get("sector_id", ["SEC_LOST_HEAVEN_01"])[0]))
            traversal_idx = int(body.get("traversal_index", qs.get("traversal_index", ["0"])[0]))

            if method == "POST" and act == "craft":
                res = craft_combat_item(
                    recipe_id=str(body.get("recipe_id", "TATRA_SWORD")),
                    inventory=dict(body.get("inventory", {"ore": 1, "herb": 0, "relic": 1})),
                    hero_hp=int(body.get("hero_hp", VITAL_MAX_HP)),
                    uma_utilization=float(body.get("uma_utilization", uma_val)),
                )
                handler.send_json(res)
                return

            if city_val:
                res = generate_geodetic_adventure_biome(
                    city_key=str(city_val),
                    traversal_index=traversal_idx,
                    uma_utilization=float(body.get("uma_utilization", max(0.20, uma_val))),
                )
            else:
                raw_ml = body.get("ml_pattern_coords")
                ml_coords = (
                    [(float(p[0]), float(p[1])) for p in raw_ml]
                    if isinstance(raw_ml, list)
                    else None
                )
                res = generate_procedural_sector(
                    sector_id=sector_id,
                    traversal_index=traversal_idx,
                    base_uma_floor=uma_val,
                    ml_pattern_coords=ml_coords,
                )

            if act == "gather":
                node_id = str(
                    body.get(
                        "node_id",
                        qs.get("node_id", [res["resource_nodes"][0]["node_id"]])[0],
                    )
                )
                gather_res = gather_materials_along_travel(
                    sector_manifest=res,
                    node_id=node_id,
                    travel_distance_hex=int(body.get("travel_distance_hex", qs.get("travel_distance_hex", ["4"])[0])),
                    inventory=dict(body.get("inventory", {})) if isinstance(body.get("inventory"), dict) else None,
                    uma_utilization=float(body.get("uma_utilization", 0.34)),
                    roll_seed=str(body.get("roll_seed", "travel_roll_0")),
                )
                handler.send_json({"status": "OK", "gather_result": gather_res, "sector": res})
                return

            handler.send_json({"status": "OK", **res})
            return

        if route == "/api/showcase/system_tuner":
            if method == "POST":
                body = _read_capped_json_body(handler)
                validated = validate_and_export_tuner_config(body)
                if body.get("run_openvino_control", False):
                    validated["control_step"] = run_openvino_governed_control_step(
                        config=validated["config"],
                        probe_wmi_thermal=bool(body.get("probe_wmi_thermal", False)),
                    )
                handler.send_json(validated)
                return
            tuner_path = Path(__file__).resolve().parent / "web" / "krystal_system_tuner_ui.html"
            if not tuner_path.is_file():
                handler.send_json({"status": "NOT_FOUND", "error": f"Missing {tuner_path.name}"}, status=404)
                return
            handler.send_text(tuner_path.read_text(encoding="utf-8"), content_type="text/html; charset=utf-8", status=200)
            return

        if route == "/api/showcase/peak_assets":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            probe_wmi = bool(body.get("probe_wmi_thermal", qs.get("probe_wmi", ["0"])[0] == "1"))
            res = run_all_platform_peak_assets()
            res["control_layer"] = run_openvino_governed_control_step(probe_wmi_thermal=probe_wmi)
            res["scene_bindings"] = list_scene_preset_bindings()
            res["vital_max_hp"] = VITAL_MAX_HP
            handler.send_json({"status": "OK", **res})
            return

        if route == "/api/showcase/graphql":
            if method == "POST":
                body = _read_capped_json_body(handler)
                gql_res = execute_graphql_preset_operation(
                    query=str(body.get("query", "")),
                    variables=body.get("variables") if isinstance(body.get("variables"), dict) else None,
                    probe_wmi_thermal=bool(body.get("probe_wmi_thermal", False)),
                )
                handler.send_json(gql_res)
                return
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "schema_sdl": GRAPHQL_SCHEMA_SDL,
                    "presets": list(STRUCTURAL_PRESETS.values()),
                    "scene_bindings": list_scene_preset_bindings(),
                }
            )
            return

        if route == "/api/showcase/windows_cooperation":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            worker_threads = int(body.get("worker_threads", qs.get("threads", ["4"])[0]))
            probe_wsl = bool(body.get("probe_wsl", qs.get("probe_wsl", ["0"])[0] == "1"))
            run_compile = bool(body.get("run_wsl_compile", False))
            probe_wmi = bool(body.get("probe_wmi_thermal", qs.get("probe_wmi", ["0"])[0] == "1"))
            coop = get_windows_cooperation_resource_matrix(
                worker_threads=worker_threads,
                probe_wsl=probe_wsl,
                run_wsl_compile=run_compile,
                probe_wmi_thermal=probe_wmi,
            )
            handler.send_json(coop)
            return

        if route == "/api/showcase/distribution_theory":
            handler.send_json(evaluate_distribution_sheaf_theory())
            return

        if route == "/api/showcase/logistics_language_pack":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            worker_threads = int(body.get("worker_threads", qs.get("threads", ["4"])[0]))
            probe_wsl = bool(body.get("probe_wsl", qs.get("probe_wsl", ["0"])[0] == "1"))
            probe_wmi = bool(body.get("probe_wmi_thermal", qs.get("probe_wmi", ["0"])[0] == "1"))
            pack = discover_os_features_as_language_pack(
                worker_threads=worker_threads,
                probe_wsl=probe_wsl,
                probe_wmi_thermal=probe_wmi,
            )
            handler.send_json(pack)
            return

        if route == "/api/showcase/taxonomy_logs":
            if method == "POST":
                body = _read_capped_json_body(handler)
                coord = body.get("grid_coord", [0, 0])
                created = emit_purposeful_taxonomy_log(
                    purpose_id=str(body.get("purpose_id", "PURPOSE_TRANSMUTE_IPC")),
                    taxonomy_kernel=str(body.get("taxonomy_kernel", "mem_stream")),
                    source_domain=str(body.get("source_domain", "Win32.IPC")),
                    target_domain=str(body.get("target_domain", "OpenVINO.USM")),
                    grid_coord=(int(coord[0]), int(coord[1])),
                    uma_utilization=float(body.get("uma_utilization", 0.34)),
                    temp_celsius=float(body["temp_celsius"]) if body.get("temp_celsius") is not None else None,
                    evidence_class=str(body.get("evidence_class", "LOCAL-MEASURED")),
                    payload_summary=body.get("payload_summary") if isinstance(body.get("payload_summary"), dict) else None,
                )
                handler.send_json({"status": "OK", "entry": created})
                return
            purpose_q = qs.get("purpose", [None])[0]
            tax_q = qs.get("taxonomy", [None])[0]
            handler.send_json(fetch_purposeful_taxonomy_logs(purpose_id=purpose_q, taxonomy_kernel=tax_q))
            return

        if route == "/api/showcase/cross_module_integrations":
            if method == "POST":
                body = _read_capped_json_body(handler)
                phase_name = str(body.get("legacy_phase", "LIQUID")).upper()
                if phase_name not in LegacySdkPhase.__members__:
                    raise ContractViolation(
                        f"Unknown legacy_phase={phase_name}",
                        violation_code="ERR_LEGACY_PHASE_UNKNOWN",
                    )
                raw_vals = body.get("values") if isinstance(body.get("values"), dict) else {"cpu": 0.4, "mem": 0.35}
                clean_vals = {str(k): float(v) for k, v in raw_vals.items()}
                res = reinterpret_legacy_sdk_state(
                    legacy_phase=LegacySdkPhase[phase_name],
                    legacy_state=LegacySdkState.from_dict(clean_vals),
                )
                handler.send_json(res)
                return
            handler.send_json(audit_legacy_code_traces())
            return

        if route == "/api/showcase/threshold_sweep":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            run_hw = bool(body.get("run_hardware_verification", qs.get("hardware", ["0"])[0] == "1"))
            if run_hw:
                iters = int(body.get("iterations", 15))
                handler.send_json(run_two_stage_threshold_calibration(iterations=iters, probe_wmi_thermal=False))
            else:
                handler.send_json(simulate_positive_threshold_sweep())
            return

        if route == "/api/showcase/biome_environments":
            if method == "POST":
                body = _read_capped_json_body(handler)
                biome_id = str(body.get("biome_id", "TECHNO_MYTHIC_CITADEL"))
                handler.send_json(
                    interpret_biome_environment(
                        biome_id=biome_id,
                        q=int(body.get("q", 0)),
                        r=int(body.get("r", 0)),
                        elevation=float(body.get("elevation", 0.25)),
                        uma_utilization=float(body.get("uma_utilization", 0.42)),
                        ambient_temp_c=float(body.get("ambient_temp_c", 64.0)),
                        vital_hp=int(body.get("vital_hp", VITAL_MAX_HP)),
                        wave_psi=float(body.get("wave_psi", 0.18)),
                    )
                )
                return
            uma_q = float(qs.get("uma", ["0.42"])[0])
            temp_q = float(qs.get("temp_c", ["64.0"])[0])
            handler.send_json(interpret_all_biome_environments(uma_utilization=uma_q, ambient_temp_c=temp_q))
            return

        if route == "/api/showcase/pattern_abstractions":
            handler.send_json(extract_patterns_and_verify_abstractions())
            return

        if route == "/api/showcase/unified_game_poc":
            if method == "POST":
                body = _read_capped_json_body(handler)
                step_res = run_unified_game_mechanics_poc_step(
                    biome_id=str(body.get("biome_id", "TATRA_BASALT_RIFT")),
                    system_id=str(body.get("system_id", "OHM_CONDUIT_SURGE")),
                    vital_hp=int(body.get("vital_hp", VITAL_MAX_HP)),
                    uma_utilization=float(body.get("uma_utilization", 0.45)),
                    ambient_temp_c=float(body.get("ambient_temp_c", 65.0)),
                    delta_q=int(body.get("delta_q", 1)),
                    delta_r=int(body.get("delta_r", 0)),
                    incoming_dmg=int(body.get("incoming_dmg", 1)),
                )
                handler.send_json(step_res)
                return
            handler.send_json(
                {
                    "status": "OK",
                    "vital_max_hp": VITAL_MAX_HP,
                    "poc_step": run_unified_game_mechanics_poc_step(),
                    "oss_and_community_plan": calculate_oss_and_community_integration_plan(),
                }
            )
            return

        if route == "/api/showcase/content_libs":
            handler.send_json(list_content_libraries())
            return

        if route == "/api/showcase/display_layers_repository":
            handler.send_json(inspect_display_layers_repository())
            return

        if route == "/api/showcase/skill_learning":
            handler.send_json(GLOBAL_SKILL_LEARNING_ENGINE.get_state())
            return

        if route == "/api/showcase/display_adaptation":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            if method == "POST" and body.get("record_skill_episode", True):
                res = GLOBAL_SKILL_LEARNING_ENGINE.record_episode(
                    skill_id=str(body.get("skill_id", "krystal-display-adaptation-and-skill-learning")),
                    predicted_fps=float(body.get("predicted_fps", 60.0)),
                    observed_fps=float(body.get("measured_fps", body.get("observed_fps", 58.0))),
                    uma_utilization=float(body.get("uma_utilization", 0.42)),
                    ambient_temp_c=float(body.get("ambient_temp_c", 64.0)),
                    dwell_frames=int(body.get("dwell_frames", 12)),
                    preferred_modality=str(body.get("preferred_modality", "INFINITE_GEOMETRY_DOM")),
                    emit_log=bool(body.get("emit_log", False)),
                )
            else:
                res = adapt_display_capabilities(
                    workload_intensity=float(body.get("workload_intensity", qs.get("workload", ["0.45"])[0])),
                    measured_fps=float(body.get("measured_fps", qs.get("fps", ["58.0"])[0])),
                    uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.42"])[0])),
                    ambient_temp_c=float(body.get("ambient_temp_c", qs.get("temp_c", ["64.0"])[0])),
                    dwell_frames=int(body.get("dwell_frames", 12)),
                    viewport_width_px=int(body.get("viewport_width_px", 1280)),
                    preferred_modality=str(body.get("preferred_modality", "INFINITE_GEOMETRY_DOM")),
                )
            handler.send_json(res)
            return

        if route == "/api/showcase/interaction_dialog":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            raw_sel = body.get("selected_variation_indices")
            selected_indices = [int(x) for x in raw_sel] if isinstance(raw_sel, list) else None
            res = synthesize_user_interaction_dialog(
                adoption_policy=str(body.get("adoption_policy", qs.get("policy", ["balanced_all_layers"])[0])),
                rubik_template_id=str(body.get("rubik_template_id", qs.get("template", ["RUBIK_SUPERFLIP"])[0])),
                rubik_orientation_index=int(body.get("rubik_orientation_index", qs.get("ori", ["0"])[0])),
                selected_variation_indices=selected_indices,
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.44"])[0])),
                ambient_temp_c=float(body.get("ambient_temp_c", qs.get("temp_c", ["64.0"])[0])),
                measured_fps=float(body.get("measured_fps", qs.get("fps", ["58.0"])[0])),
                vital_hp=int(body.get("vital_hp", qs.get("vital_hp", ["6"])[0])),
                commit_adoption=bool(body.get("commit_adoption", False)),
                emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/main_perception":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            zero_bloat_qs = qs.get("zero_bloat", ["0"])[0] in ("1", "true", "True")
            res = synthesize_main_perception_display(
                world_name=str(body.get("world_name", qs.get("world", ["LOST_HEAVEN_TATRY"])[0])),
                faction_name=str(body.get("faction_name", qs.get("faction", ["KRYSTAL_VANGUARD"])[0])),
                system_id=str(body.get("system_id", qs.get("system", ["TATRA_BASALT_RIFT"])[0])),
                mortar_origin_q=int(body.get("mortar_origin_q", qs.get("origin_q", ["-2"])[0])),
                mortar_origin_r=int(body.get("mortar_origin_r", qs.get("origin_r", ["1"])[0])),
                mortar_target_q=int(body.get("mortar_target_q", qs.get("target_q", ["2"])[0])),
                mortar_target_r=int(body.get("mortar_target_r", qs.get("target_r", ["-1"])[0])),
                muzzle_velocity_mps=float(body.get("muzzle_velocity_mps", qs.get("vel", ["36.0"])[0])),
                rubik_template_id=str(body.get("rubik_template_id", qs.get("template", ["RUBIK_SUPERFLIP"])[0])),
                rubik_orientation_index=int(body.get("rubik_orientation_index", qs.get("ori", ["0"])[0])),
                shuffle_ruleset_id=str(body.get("shuffle_ruleset_id", qs.get("ruleset", ["RULESET_PARITY_ALTERNATE"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.44"])[0])),
                ambient_temp_c=float(body.get("ambient_temp_c", qs.get("temp_c", ["64.0"])[0])),
                measured_fps=float(body.get("measured_fps", qs.get("fps", ["58.0"])[0])),
                vital_hp=int(body.get("vital_hp", qs.get("vital_hp", ["6"])[0])),
                zero_bloat_mode=bool(body.get("zero_bloat_mode", zero_bloat_qs)),
                emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/rubik_patterns":
            if method == "POST":
                body = _read_capped_json_body(handler)
                res = analyze_rubik_procedural_variations(
                    template_id=str(body.get("template_id", "RUBIK_SUPERFLIP")),
                    orientation_index=int(body.get("orientation_index", 0)),
                    custom_moves=str(body.get("custom_moves", "")),
                    variation_count=int(body.get("variation_count", 4)),
                    uma_utilization=float(body.get("uma_utilization", 0.44)),
                    ambient_temp_c=float(body.get("ambient_temp_c", 64.0)),
                    emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
                )
                handler.send_json(res)
                return
            handler.send_json(list_rubik_pattern_templates())
            return

        if route == "/api/showcase/qualified_extensions":
            if method == "GET" and qs.get("discover", ["0"])[0] == "1":
                handler.send_json(discover_available_extensions())
                return
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = qualify_and_sort_extensions(
                sort_policy=str(body.get("sort_policy", qs.get("policy", ["balanced_readiness"])[0])),
                target_platform=str(body.get("target_platform", qs.get("platform", ["auto"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.44"])[0])),
                ambient_temp_c=float(body.get("ambient_temp_c", qs.get("temp_c", ["64.0"])[0])),
                allow_audit_required=bool(body.get("allow_audit_required", qs.get("audit", ["1"])[0] != "0")),
                include_wsl_linux=bool(body.get("include_wsl_linux", qs.get("wsl", ["1"])[0] != "0")),
                emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/linux_runtime_tune":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = run_pure_linux_app_finetune(
                profile_id=str(body.get("profile_id", qs.get("profile", ["LINUX_LOW_LATENCY_60HZ"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.44"])[0])),
                ambient_temp_c=float(body.get("ambient_temp_c", qs.get("temp_c", ["64.0"])[0])),
                benchmark_iterations=int(body.get("benchmark_iterations", 4)),
                apply_runtime_gc=bool(body.get("apply_runtime_gc", method == "POST")),
                run_live_wsl_probe=bool(body.get("run_live_wsl_probe", qs.get("wsl", ["0"])[0] == "1")),
                emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/shuffle_mod":
            if method == "POST":
                body = _read_capped_json_body(handler)
                shuf = run_ruleset_shuffle_mod(
                    ruleset_id=str(body.get("ruleset_id", "RULESET_PARITY_ALTERNATE")),
                    seed=str(body.get("seed", "krystal-seed-42")),
                    draw_count=int(body.get("draw_count", 6)),
                    loop_id=str(body.get("loop_id", "LOOP_GOLDEN_BENTO_GRID")),
                    canvas_width=float(body.get("canvas_width", 960.0)),
                    uma_utilization=float(body.get("uma_utilization", 0.44)),
                    ambient_temp_c=float(body.get("ambient_temp_c", 64.0)),
                    emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
                )
                handler.send_json(shuf)
                return
            handler.send_json(list_shuffle_rulesets())
            return

        if route == "/api/showcase/mortar_timeline_sync":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            sync_res = synchronize_mortar_range_with_timeline(
                origin_q=int(body.get("origin_q", qs.get("oq", ["-2"])[0])),
                origin_r=int(body.get("origin_r", qs.get("or", ["1"])[0])),
                target_q=int(body.get("target_q", qs.get("tq", ["2"])[0])),
                target_r=int(body.get("target_r", qs.get("tr", ["-1"])[0])),
                muzzle_velocity_mps=float(body.get("muzzle_velocity_mps", qs.get("vel", ["36.0"])[0])),
                shortcut_sequence=body.get("shortcut_sequence", qs.get("seq", ["1 -> 2 -> 3 -> 5"])[0]),
                loop_id=str(body.get("loop_id", qs.get("loop_id", ["LOOP_HEX_RADIAL_DOCK"])[0])),
                context_topic=str(body.get("context_topic", "Mortar Ballistic & Asset Timeline Sync")),
                sync_duration_to_flight=bool(body.get("sync_duration_to_flight", True)),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.44"])[0])),
                ambient_temp_c=float(body.get("ambient_temp_c", qs.get("temp_c", ["64.0"])[0])),
                measured_fps=float(body.get("measured_fps", qs.get("fps", ["58.0"])[0])),
                reject_out_of_range=bool(body.get("reject_out_of_range", True)),
                emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
            )
            handler.send_json(sync_res)
            return

        if route == "/api/showcase/skills_library":
            handler.send_json(list_skills_library())
            return

        if route == "/api/showcase/terminal_llm_assistant":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            prompt_val = str(
                body.get(
                    "prompt_or_command",
                    qs.get("prompt", ["Nakonfiguruj UI loop a kniznicu pre UMA 0.44"])[0],
                )
            )
            res = configure_terminal_script(
                prompt_or_command=prompt_val,
                skill_id=str(body["skill_id"]) if body.get("skill_id") else None,
                override_params=body.get("override_params") if isinstance(body.get("override_params"), dict) else None,
                execute_safe=bool(body.get("execute_safe", False)),
                emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/timeline_possibilities":
            body = _read_capped_json_body(handler) if method == "POST" else {}
            res = autoconfigure_possibilities_from_timeline(
                shortcut_sequence=body.get("shortcut_sequence", qs.get("seq", ["1 -> 2 -> 3 -> 5"])[0]),
                target_goal=str(body.get("target_goal", qs.get("goal", ["balanced_auto"])[0])),
                uma_utilization=float(body.get("uma_utilization", qs.get("uma", ["0.44"])[0])),
                ambient_temp_c=float(body.get("ambient_temp_c", qs.get("temp_c", ["64.0"])[0])),
                measured_fps=float(body.get("measured_fps", qs.get("fps", ["58.0"])[0])),
                viewport_width_px=int(body.get("viewport_width_px", 1280)),
                context_topic=str(body.get("context_topic", "Krystal Stack Timeline Possibility Matrix")),
                emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
            )
            handler.send_json(res)
            return

        if route == "/api/showcase/asset_timeline":
            if method == "POST":
                body = _read_capped_json_body(handler)
                tl = compose_asset_timeline(
                    shortcut_sequence=body.get("shortcut_sequence", "1 -> 2 -> 3 -> 5"),
                    loop_id=str(body.get("loop_id", "LOOP_GOLDEN_BENTO_GRID")),
                    context_topic=str(body.get("context_topic", "Krystal Stack Shortcut Timeline Mix")),
                    speed_scale=float(body.get("speed_scale", 1.0)),
                    canvas_width=float(body.get("canvas_width", 960.0)),
                    uma_utilization=float(body.get("uma_utilization", 0.44)),
                    ambient_temp_c=float(body.get("ambient_temp_c", 64.0)),
                    measured_fps=float(body.get("measured_fps", 58.0)),
                    emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
                )
                handler.send_json(tl)
                return
            handler.send_json(list_shortcut_macros())
            return

        if route == "/api/showcase/purpose_roots":
            if method == "POST":
                body = _read_capped_json_body(handler)
                composed = compose_feature_from_purpose_roots(
                    purpose_root_id=str(body.get("purpose_root_id", "AUTO_FROM_INTENT")),
                    intent_prompt=str(
                        body.get(
                            "intent_prompt",
                            "Hybrid autonomous showcase pairing affiliate conversion funnels with biome telemetry",
                        )
                    ),
                    uma_utilization=float(body.get("uma_utilization", 0.44)),
                    ambient_temp_c=float(body.get("ambient_temp_c", 64.0)),
                    measured_fps=float(body.get("measured_fps", 58.0)),
                    viewport_width_px=int(body.get("viewport_width_px", 1280)),
                    batch_size=int(body.get("batch_size", 4)),
                    emit_telemetry_log=bool(body.get("emit_telemetry_log", True)),
                )
                handler.send_json(composed)
                return
            handler.send_json(synthesize_purpose_roots_overview())
            return

        if route == "/api/showcase/infinite_ui_loops":
            handler.send_json(list_layout_loop_library())
            return

        if route == "/api/showcase/infinite_ui_architect":
            if method == "POST":
                body = _read_capped_json_body(handler)
                stream = autocomplete_ui_stream(
                    loop_id=str(body.get("loop_id", "LOOP_GOLDEN_BENTO_GRID")),
                    content_mode=str(body.get("content_mode", "hybrid")),
                    cursor_index=int(body.get("cursor_index", 0)),
                    batch_size=int(body.get("batch_size", 6)),
                    context_topic=str(body.get("context_topic", "Krystal Stack Vulkan + Affiliate Ecosystem")),
                    canvas_width=float(body.get("canvas_width", 960.0)),
                    min_gap_px=float(body["min_gap_px"]) if body.get("min_gap_px") is not None else None,
                    uma_utilization=float(body.get("uma_utilization", 0.44)),
                    ambient_temp_c=float(body.get("ambient_temp_c", 64.0)),
                    vital_hp=int(body.get("vital_hp", VITAL_MAX_HP)),
                    emit_telemetry_log=bool(body.get("emit_telemetry_log", False)),
                    content_library_id=str(body.get("content_library_id", "auto")),
                )
                handler.send_json(stream)
                return
            studio_path = Path(__file__).resolve().parent / "web" / "infinite_layout_autocomplete_studio.html"
            if not studio_path.is_file():
                handler.send_json({"status": "NOT_FOUND", "error": f"Missing {studio_path.name}"}, status=404)
                return
            handler.send_text(studio_path.read_text(encoding="utf-8"), content_type="text/html; charset=utf-8", status=200)
            return

        handler.send_json({"status": "NOT_FOUND", "error": f"Unknown showcase route: {route}"}, status=404)
    except ContractViolation as cv:
        handler.send_json(
            {
                "status": "VETO",
                "error": str(cv),
                "violation_code": cv.violation_code,
                "delta_s": 0,
                "vital_max_hp": VITAL_MAX_HP,
            },
            status=400,
        )
    except Exception as exc:
        handler.send_json({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}, status=500)
