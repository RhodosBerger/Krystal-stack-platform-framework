#!/usr/bin/env python3
"""Tests for ML Decision Tensor Director, Synergy Controller, and Sacred Biome Zones."""

from __future__ import annotations

import ast
from itertools import islice
from pathlib import Path

import pytest

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.ml_decision_tensor_director import (
    ALLOWED_HEURISTIC_NUMERICS,
    BIOME_CATALOG,
    DESIGN_MANUAL_SIMULATION_PROPERTIES,
    PROCEDURAL_LOW_MEMORY_RENDER_PRESETS,
    PSYCHOLOGICAL_PROFILES,
    WORLD_ASPECT_TARGETS,
    BiomeSacredZoneEngine,
    BiweeklyTwelveStepHarvestScheduler,
    HeuristicDecisionTensorModel,
    HeuristicSynergyGovernor,
    InfiniteStoryHologramGenerator,
    LowMemMLTensorSimulationEngine,
    StrategicFieldsAndTroopPredictionEngine,
    WeaponCraftStatisticalEngine,
    WorldAspectMLInferenceEngine,
    WorldSimulationParameters,
    compute_account_experience_normalization,
    create_new_game_character_profile,
    resolve_cascade_multiplayer_session,
    validate_heuristic_combination,
)


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "projects"
    / "last_tribe_vulkan_hybrid_showcase"
    / "ml_decision_tensor_director.py"
)


def test_zero_bare_asserts_in_ml_decision_tensor_director() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0


def test_numeric_allowlist_blocks_ungrounded_and_contradictory_heuristics() -> None:
    assert validate_heuristic_combination([105, 101, 108]) == (101, 105, 108)

    with pytest.raises(ContractViolation):
        validate_heuristic_combination([])

    with pytest.raises(ContractViolation):
        validate_heuristic_combination([999])

    with pytest.raises(ContractViolation):
        validate_heuristic_combination(["101"])  # type: ignore[list-item]

    with pytest.raises(ContractViolation):
        validate_heuristic_combination([101, 106])  # Forbidden contradictory pair


def test_ml_decision_tensor_generalization_and_cooperation_divergence() -> None:
    model = HeuristicDecisionTensorModel(seed=2026)
    assert model.metrics.train_samples > 0
    assert model.metrics.val_samples > 0
    assert model.metrics.linear_val_mse < 0.05
    assert model.metrics.quadratic_val_mse < 0.05

    high_coop_map = model.stitch_unified_world_map(
        heuristic_codes=[101, 105, 108],
        cooperation_index=0.92,
        player_decision_bias=0.75,
    )
    low_coop_map = model.stitch_unified_world_map(
        heuristic_codes=[103, 104, 108],
        cooperation_index=0.15,
        player_decision_bias=-0.65,
    )

    assert high_coop_map["world_outcome_regime"] == "COOPERATIVE_LUMEN_CONVERGENCE"
    assert low_coop_map["world_outcome_regime"] == "FRAGMENTED_SANCTUARY_FRICTION"
    assert high_coop_map["authority_invariant"]["VITAL_MAX_HP"] == VITAL_MAX_HP == 6
    assert high_coop_map["authority_invariant"]["UMA_LIMIT"] == UMA_SATURATION_THRESHOLD
    assert (
        high_coop_map["tensor_prediction"]["bridge_connectivity"]
        > low_coop_map["tensor_prediction"]["bridge_connectivity"]
    )
    assert len(high_coop_map["unified_map_bridges"]) >= len(low_coop_map["unified_map_bridges"])


def test_synergy_governor_ranks_compatible_pairs_and_fun_drivers() -> None:
    model = HeuristicDecisionTensorModel(seed=2026)
    governor = HeuristicSynergyGovernor(model)
    report = governor.inspect_system_fun_drivers([101, 102, 105, 108], cooperation_index=0.80, player_decision_bias=0.50)

    assert report["observer_only"] is True
    assert 0.0 <= report["baseline_fun_score"] <= 1.0
    assert len(report["ranked_fun_drivers"]) == 4
    assert len(report["ranked_compatible_pairs"]) == 6
    # Scores are sorted descending
    fun_vals = [d["marginal_fun_impact"] for d in report["ranked_fun_drivers"]]
    assert fun_vals == sorted(fun_vals, reverse=True)


def test_sacred_biome_zones_extreme_combat_escalation_and_peaceful_yields() -> None:
    peaceful_zones = BiomeSacredZoneEngine.generate_all_biomes([101, 105, 107, 108])
    assert len(peaceful_zones) == len(BIOME_CATALOG)
    for zone in peaceful_zones:
        assert zone["totem"]["sacred_zone"] is True
        assert zone["combat_protocol"]["state"] == "SANCTUARY_PEACEFUL_HARVEST"
        assert zone["combat_protocol"]["difficulty_multiplier"] == 1.0
        assert zone["combat_protocol"]["vital_max_hp_invariant"] == 6
        assert all(node["yield_per_cycle"] > 0.0 for node in zone["gathering_sites"])

    combat_zones = BiomeSacredZoneEngine.generate_all_biomes(
        [101, 105, 107, 108],
        combat_biomes={"TECHNO_MYTHIC_CITADEL", "SOLAR_SHARD_DUNE"},
    )
    citadel = next(z for z in combat_zones if z["biome_id"] == "TECHNO_MYTHIC_CITADEL")
    assert citadel["combat_protocol"]["state"] == "SACRED_COMBAT_EXTREME"
    assert citadel["combat_protocol"]["difficulty_multiplier"] >= 8.0
    assert all(node["yield_per_cycle"] == 0.0 for node in citadel["gathering_sites"])


def test_sacred_zone_nine_round_conquest_and_character_checkbox_profiles() -> None:
    partial = BiomeSacredZoneEngine.resolve_sacred_zone_nine_round_conquest(
        BIOME_CATALOG[0], [101, 105, 107], rounds_survived=5, base_xp=300
    )
    assert partial["conquered"] is False
    assert partial["awarded_experience"] == 0

    full = BiomeSacredZoneEngine.resolve_sacred_zone_nine_round_conquest(
        BIOME_CATALOG[0], [101, 105, 107], rounds_survived=9, base_xp=300
    )
    assert full["conquered"] is True
    assert full["required_rounds"] == 9
    assert full["awarded_experience"] > 3000
    assert full["vital_max_hp_invariant"] == 6

    with pytest.raises(ContractViolation):
        BiomeSacredZoneEngine.resolve_sacred_zone_nine_round_conquest(
            BIOME_CATALOG[0], [101], rounds_survived=10
        )

    hero_lv42 = create_new_game_character_profile(
        character_name="Vesper Krystal",
        starting_level=42,
        selected_profile_checkboxes=["STOIC_MEDIATOR", "ANALYTICAL_CRYPTOGRAPHER"],
    )
    assert hero_lv42["starting_level"] == 42
    assert hero_lv42["vital_max_hp"] == 6
    assert len(hero_lv42["checkbox_options"]) == len(PSYCHOLOGICAL_PROFILES)
    assert hero_lv42["active_psychological_profiles"] == ["STOIC_MEDIATOR", "ANALYTICAL_CRYPTOGRAPHER"]

    with pytest.raises(ContractViolation):
        create_new_game_character_profile("Zero", starting_level=0)


def test_account_experience_normalization_telemetry() -> None:
    single_active = compute_account_experience_normalization(
        created_accounts_count=1,
        account_levels=[10],
        total_experience=5000.0,
        is_active_player=True,
    )
    multi_smurf = compute_account_experience_normalization(
        created_accounts_count=4,
        account_levels=[10, 40, 50, 60],
        total_experience=5000.0,
        is_active_player=True,
    )
    inactive_same = compute_account_experience_normalization(
        created_accounts_count=1,
        account_levels=[10],
        total_experience=5000.0,
        is_active_player=False,
    )

    assert single_active["mean_advantage_level"] == 10.0
    assert multi_smurf["mean_advantage_level"] == 40.0
    assert single_active["penalty_applied"] is False
    assert multi_smurf["penalty_applied"] is False
    assert inactive_same["penalty_applied"] is False
    assert single_active["net_beneficial_outcome"] is True
    assert multi_smurf["net_beneficial_outcome"] is True
    assert multi_smurf["selected_fate_thread"] == "FATE_CHRONICLER_PARALLEL_WORLDS"
    assert single_active["selected_fate_thread"] == "FATE_VETERAN_ASCENSION_TAPESTRY"
    assert inactive_same["active_exploration_multiplier"] == 1.00
    assert single_active["active_exploration_multiplier"] == 1.25

    with pytest.raises(ContractViolation):
        compute_account_experience_normalization(0, [], 100.0, True)

    with pytest.raises(ContractViolation):
        compute_account_experience_normalization(2, [10], 100.0, True)


def test_full_parameter_world_aspect_ml_inference_and_render() -> None:
    engine = WorldAspectMLInferenceEngine(seed=2029)
    assert engine.val_mse < 0.02

    params = WorldSimulationParameters(
        heuristic_codes=[101, 103, 105, 108],
        cooperation_index=0.88,
        player_decision_bias=0.60,
        uma_budget_ratio=0.44,
        map_exploration_ratio=0.72,
        completed_main_quests=9,
        lumen8_cycle_step=6,
        synthetic_research_score=4200.0,
        fate_ratio_signal=550.0,
        active_psychological_profiles=["STOIC_MEDIATOR", "ANALYTICAL_CRYPTOGRAPHER"],
    )

    econ_render = engine.infer_and_render_scenario(params, focus_aspect="economy_scarcity")
    explore_render = engine.infer_and_render_scenario(params, focus_aspect="frontier_exploration")

    assert econ_render["render_projection_only"] is True
    assert econ_render["parameter_dim"] == 22
    assert econ_render["authority_preserved"]["VITAL_MAX_HP"] == 6
    assert set(econ_render["inferred_aspect_vector"].keys()) == set(WORLD_ASPECT_TARGETS)
    assert econ_render["rendered_scenario"]["scenario_code"] != explore_render["rendered_scenario"]["scenario_code"]

    with pytest.raises(ContractViolation):
        engine.infer_and_render_scenario(params, focus_aspect="invalid_aspect")


def test_infinite_story_hologram_generator_matches_design_manual_contracts() -> None:
    engine = WorldAspectMLInferenceEngine(seed=2029)
    gen_driver = InfiniteStoryHologramGenerator(engine)
    params = WorldSimulationParameters(
        heuristic_codes=[101, 105, 107],
        cooperation_index=0.85,
        player_decision_bias=0.70,
        uma_budget_ratio=0.45,
        map_exploration_ratio=0.60,
        completed_main_quests=6,
        lumen8_cycle_step=4,
        synthetic_research_score=1800.0,
        fate_ratio_signal=320.0,
        active_psychological_profiles=["EMPATHIC_STEWARD"],
    )

    stream = gen_driver.iter_infinite_story_holograms(
        params,
        story_branch="BRANCH_PEACEFUL_RESTORATION",
        focus_aspect="sacred_zone_sanctuary",
    )
    events = list(islice(stream, 10))
    assert len(events) == 10
    assert events[0]["systematic_pattern"] == "RELAY_HARMONIZATION"
    assert events[4]["systematic_pattern"] == "RELAY_HARMONIZATION"  # Periodic systematic cycle of 4
    assert events[4]["epoch"] == 2
    assert len({e["event_id"] for e in events}) == 10

    for ev in events:
        holo = ev["hologram_projection"]
        assert holo["simulation_projection_only"] is True
        sim = holo["simulated_properties"]
        assert sim["vital_max_hp"] == 6
        assert sim["projected_uma_utilization"] < UMA_SATURATION_THRESHOLD
        assert holo["design_manual_ref"] == DESIGN_MANUAL_SIMULATION_PROPERTIES["source_manual"]

    with pytest.raises(ContractViolation):
        next(gen_driver.iter_infinite_story_holograms(params, story_branch="NONEXISTENT_BRANCH"))


def test_weapon_crafting_ml_enemy_ai_and_cascade_multiplayer() -> None:
    tensor_model = HeuristicDecisionTensorModel(seed=2026)
    crafter = WeaponCraftStatisticalEngine(tensor_model)

    with pytest.raises(ContractViolation):
        crafter.craft_weapon_and_balance_enemy_ai(
            quest_id="Q_01",
            quest_completed=False,
            seed=10,
            cycle_step=1,
            heuristic_codes=[101, 105],
            cooperation_index=0.8,
        )

    w1 = crafter.craft_weapon_and_balance_enemy_ai(
        quest_id="Q_01",
        quest_completed=True,
        seed=10,
        cycle_step=1,
        heuristic_codes=[101, 103, 105],
        cooperation_index=0.85,
    )
    w2 = crafter.craft_weapon_and_balance_enemy_ai(
        quest_id="Q_01",
        quest_completed=True,
        seed=10,
        cycle_step=4,
        heuristic_codes=[101, 103, 105],
        cooperation_index=0.85,
    )
    assert w1["material_pair"] != w2["material_pair"] or w1["weapon_signature"] != w2["weapon_signature"]
    assert w1["ml_enemy_ai_simulation"]["adaptive_counter_strength"] > 1.0
    assert w1["ml_enemy_ai_simulation"]["vital_max_hp_invariant"] == 6

    squad = resolve_cascade_multiplayer_session(player_count=4, cooperation_index=0.90)
    assert squad["cascade_tier"] == 2
    assert squad["active_regime"] == "SQUAD_EXPEDITION_4X"
    assert squad["uma_budget_share"] < UMA_SATURATION_THRESHOLD
    assert len(squad["unlocked_cascade_regimes"]) == 3

    with pytest.raises(ContractViolation):
        resolve_cascade_multiplayer_session(player_count=99, cooperation_index=0.5)


def test_biweekly_14_day_twelve_step_program_and_harvest_period() -> None:
    schedule = BiweeklyTwelveStepHarvestScheduler.build_biweekly_schedule(seed=42)
    assert len(schedule) == 14

    opportunity_days = [d for d in schedule if d["phase"] == "OPPORTUNITY_PROGRAM"]
    harvest_days = [d for d in schedule if d["phase"] == "HARVEST_PERIOD"]
    assert [d["day_of_cycle"] for d in opportunity_days] == list(range(1, 13))
    assert [d["day_of_cycle"] for d in harvest_days] == [13, 14]

    # Verify each of the 12 opportunity days has 12 distinct steps and unique daily ordering
    signatures = set()
    for day in opportunity_days:
        codes = [s["opportunity_code"] for s in day["twelve_step_program"]]
        assert len(codes) == 12
        assert len(set(codes)) == 12
        assert day["harvest_unlocked"] is False
        signatures.add(tuple(codes))
    assert len(signatures) == 12

    for hday in harvest_days:
        assert hday["harvest_unlocked"] is True
        assert len(hday["twelve_step_program"]) == 12
        assert hday["vital_max_hp_invariant"] == 6


def test_guarded_crop_fields_strategic_relays_and_troop_path_prediction() -> None:
    field_day3 = StrategicFieldsAndTroopPredictionEngine.cultivate_and_guard_field(
        field_id="FLD_TATRA_01",
        crop_type="TATRA_GRAIN",
        guard_level=3,
        notify_on_intrusion=True,
        cycle_day=3,
    )
    assert field_day3["harvest_ready"] is False
    assert field_day3["perimeter_notifications_enabled"] is True

    field_harvest = StrategicFieldsAndTroopPredictionEngine.cultivate_and_guard_field(
        field_id="FLD_TATRA_01",
        crop_type="TATRA_GRAIN",
        guard_level=4,
        notify_on_intrusion=True,
        cycle_day=13,
    )
    assert field_harvest["harvest_ready"] is True
    assert field_harvest["expected_harvest_yield"] == 18

    relay_pred = StrategicFieldsAndTroopPredictionEngine.build_strategic_relay_and_predict_troop_path(
        relay_id="RELAY_BORDER_NORTH",
        connected_branches=["TATRA_BASALT_RIFT", "TECHNO_MYTHIC_CITADEL", "DANUBE_AMBER_MARSH"],
        troop_origin_sector=2,
        troop_velocity_sectors_per_turn=2,
        target_sector=7,
        sensor_level=3,
    )
    assert relay_pred["sensor_structure_active"] is True
    assert relay_pred["advance_planning_enabled"] is True
    assert relay_pred["predicted_corridor_sectors"] == [2, 3, 4, 5, 6, 7]
    assert relay_pred["estimated_arrival_turns"] == 3
    assert len(relay_pred["branch_notifications"]) == 3
    assert relay_pred["branch_notifications"][0]["severity"] == "HIGH_EARLY_WARNING"

    with pytest.raises(ContractViolation):
        StrategicFieldsAndTroopPredictionEngine.build_strategic_relay_and_predict_troop_path(
            relay_id="BAD",
            connected_branches=["ONLY_ONE"],
            troop_origin_sector=1,
            troop_velocity_sectors_per_turn=1,
            target_sector=4,
            sensor_level=1,
        )


def test_ml_tensor_simulation_and_low_memory_procedural_render_presets() -> None:
    model = HeuristicDecisionTensorModel(seed=2026)
    sim = LowMemMLTensorSimulationEngine.simulate_tensor_and_render_preset(
        preset_id="LOW_MEM_NPU_QUANT_INT8",
        tensor_model=model,
        measured_fps=52.0,
        dwell_frames=12,
        ram_cap_mb=80.0,
    )
    assert sim["total_memory_footprint_mb"] <= 80.0
    assert sim["uma_budget"] < UMA_SATURATION_THRESHOLD
    assert sim["vital_max_hp_invariant"] == 6
    assert sim["simulated_tensor_weight_bytes"] > 0
    assert abs(sum(sim["compute_lane_allocation"].values()) - 1.0) < 1e-6
    assert len(PROCEDURAL_LOW_MEMORY_RENDER_PRESETS) == 3

    with pytest.raises(ContractViolation):
        LowMemMLTensorSimulationEngine.simulate_tensor_and_render_preset(
            preset_id="LOW_MEM_STREAMING_CONSERVE",
            tensor_model=model,
            ram_cap_mb=10.0,  # Below footprint -> blocked with Delta S = 0
        )

    with pytest.raises(ContractViolation):
        LowMemMLTensorSimulationEngine.simulate_tensor_and_render_preset(
            preset_id="UNKNOWN_PRESET",
            tensor_model=model,
        )
