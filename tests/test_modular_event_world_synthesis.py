#!/usr/bin/env python3
"""Tests for standalone EventActionComposer, FourBranchHeterogeneousExecutor, and ProceduralWorldContentGenerator."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.combinatorial_matrix_content_forge import (
    GLOBAL_RUNTIME_VARS,
    SUPERGLOBAL_SYSTEM_COORDS,
    generate_purposeful_content_corpus,
    partition_system_coordinates,
    render_paired_synthesis_matrix_layer,
)
from projects.last_tribe_vulkan_hybrid_showcase.event_action_composer import (
    ActionSpec,
    EventActionComposer,
    FourBranchHeterogeneousExecutor,
)
from projects.last_tribe_vulkan_hybrid_showcase.ml_decision_tensor_director import (
    WorldSimulationParameters,
)
from projects.last_tribe_vulkan_hybrid_showcase.procedural_world_content_generator import (
    ProceduralWorldContentGenerator,
    PurposefulWorldPremodelEngine,
)


ROOT = Path(__file__).resolve().parents[1] / "projects" / "last_tribe_vulkan_hybrid_showcase"


def test_zero_bare_asserts_in_standalone_modules() -> None:
    for mod_name in (
        "event_action_composer.py",
        "procedural_world_content_generator.py",
        "combinatorial_matrix_content_forge.py",
    ):
        tree = ast.parse((ROOT / mod_name).read_text(encoding="utf-8"))
        bare_asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert len(bare_asserts) == 0


def test_event_action_composer_enforces_peaceful_first_and_uma() -> None:
    act1 = ActionSpec(
        action_id="A1",
        verb="INSPECT_CIPHER",
        ethical_frame="TRUTH_PROVENANCE",
        uma_cost=0.15,
        is_violent=False,
        score_delta=30,
    )
    act2 = ActionSpec(
        action_id="A2",
        verb="RESTORE_RELAY",
        ethical_frame="COMMONS_RESTORATION",
        uma_cost=0.18,
        is_violent=False,
        score_delta=40,
    )
    ev = EventActionComposer.compose_meaningful_event(
        event_title="Harmonic Bridge Calibration",
        biome_id="TECHNO_MYTHIC_CITADEL",
        actions=[act1, act2],
        unique_ethical_contribution="Re-synchronized public beacon without conflict",
        heuristic_codes=[101, 102, 105],
    )
    assert ev["total_score_delta"] == 70
    assert ev["total_action_uma"] < UMA_SATURATION_THRESHOLD
    assert ev["vital_max_hp_invariant"] == 6

    unprovoked_attack = ActionSpec(
        action_id="BAD_ATK",
        verb="STRIKE",
        ethical_frame="SANCTUARY_DEFENSE",
        uma_cost=0.12,
        is_violent=True,
        provoked=False,
    )
    with pytest.raises(ContractViolation):
        EventActionComposer.compose_meaningful_event(
            event_title="Unprovoked",
            biome_id="TECHNO_MYTHIC_CITADEL",
            actions=[unprovoked_attack],
            unique_ethical_contribution="None",
            heuristic_codes=[101],
        )


def test_four_parallel_heterogeneous_branches_and_world_content_generator() -> None:
    params = WorldSimulationParameters(
        heuristic_codes=[101, 103, 105, 108],
        cooperation_index=0.86,
        player_decision_bias=0.62,
        uma_budget_ratio=0.41,
        map_exploration_ratio=0.68,
        completed_main_quests=7,
        lumen8_cycle_step=5,
        synthetic_research_score=3100.0,
        fate_ratio_signal=420.0,
        active_psychological_profiles=["STOIC_MEDIATOR", "EMPATHIC_STEWARD"],
    )

    executor = FourBranchHeterogeneousExecutor()
    par = executor.execute_four_parallel_branches(params, focus_aspect="frontier_exploration")
    assert par["parallel_branches_executed"] == 4
    assert par["combined_uma_safe"] is True
    assert par["vital_max_hp_invariant"] == 6
    assert par["branch_3_world_fields_and_schedule"]["biweekly_days"] == 14

    world_gen = ProceduralWorldContentGenerator()
    world = world_gen.generate_meaningful_world(world_seed=777, params=params, event_horizon=4)
    assert world["parallel_execution_summary"]["branches"] == 4
    assert len(world["sacred_biome_zones"]) == 6
    assert len(world["meaningful_composed_events"]) == 4
    assert world["render_projection_only"] is True

    with pytest.raises(ContractViolation):
        world_gen.generate_meaningful_world(world_seed=-1, params=params)


def test_purposeful_world_premodel_sequences_and_interaction_inpainting() -> None:
    pre = PurposefulWorldPremodelEngine.build_purposeful_premodel_sequences(
        world_seed=108,
        biome_id="TECHNO_MYTHIC_CITADEL",
    )
    assert pre["completion_ratio"] == 0.0
    assert len(pre["sequences"]) == 4
    assert all(n["state"] == "PREMODEL_SCAFFOLD" for n in pre["sequences"])

    step1 = PurposefulWorldPremodelEngine.refine_world_via_interaction(
        pre,
        interaction_type="ATTUNE_TOTEM",
        player_note="Fázový pylón zosúladený s osadou",
    )
    assert step1["completion_ratio"] == 0.25
    assert step1["sequences"][0]["state"] == "INTERACTION_COMPLETED"
    assert "Fázový pylón" in step1["sequences"][0]["inpainted_detail"]

    step2 = PurposefulWorldPremodelEngine.refine_world_via_interaction(
        step1,
        interaction_type="SOLVE_CIPHER_LOCK",
    )
    assert step2["completion_ratio"] == 0.50

    with pytest.raises(ContractViolation):
        PurposefulWorldPremodelEngine.refine_world_via_interaction(step2, "INVALID_TRIGGER")

    with pytest.raises(ContractViolation):
        PurposefulWorldPremodelEngine.refine_world_via_interaction(step2, "ATTUNE_TOTEM")  # Already resolved


def test_combinatorial_corpus_superglobals_and_paired_matrix_layer_render() -> None:
    corpus = generate_purposeful_content_corpus()
    assert len(corpus) == 1200
    assert len({entry["content_id"] for entry in corpus}) == 1200
    assert all(entry["purpose_statement"] and entry["ethical_frame"] for entry in corpus[:50])

    assert SUPERGLOBAL_SYSTEM_COORDS["VITAL_MAX_HP"] == 6
    assert SUPERGLOBAL_SYSTEM_COORDS["UMA_CEILING"] == UMA_SATURATION_THRESHOLD
    with pytest.raises(TypeError):
        SUPERGLOBAL_SYSTEM_COORDS["VITAL_MAX_HP"] = 99  # type: ignore[index]

    coords = [(1, 2, 0), (2, -1, 1), (-3, -2, 2), (-1, 4, 3)]
    parts = partition_system_coordinates(coords)
    assert sum(len(v) for v in parts.values()) == 4
    assert all(len(parts[lbl]) == 1 for lbl in GLOBAL_RUNTIME_VARS["coord_quadrant_labels"])

    mat_a = [[1.0, 0.5], [0.25, 2.0]]
    mat_b = [[2.0, 1.0], [0.0, 3.0]]
    render = render_paired_synthesis_matrix_layer(mat_a, mat_b, coords=coords, layer_count=3)
    assert render["render_projection_only"] is True
    assert len(render["rendered_layers"]) == 3
    assert render["rendered_layers"][0]["synthesized_matrix"] == [[2.0, 2.5], [0.5, 6.25]]

    with pytest.raises(ContractViolation):
        render_paired_synthesis_matrix_layer([[1.0, 2.0, 3.0]], mat_b, coords=coords)
