#!/usr/bin/env python3
"""Tests for Algebraic Card Action Planner, Mouse/Card Control Separation, Mortar/AoE, and Element Selectors."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from krystal_kernel.constants import ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.card_action_planner import (
    CARD_ARSENAL,
    ELEMENTAL_SELECTORS,
    StatisticalVisualActionPlanner,
    compute_algebraic_element_multiplier,
    validate_control_authority,
)


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "projects"
    / "last_tribe_vulkan_hybrid_showcase"
    / "card_action_planner.py"
)


def test_zero_bare_asserts_in_card_action_planner() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0


def test_every_card_variation_has_unique_animation_and_blocks_raw_mouse_attacks() -> None:
    animations = [c.animation_id for c in CARD_ARSENAL.values()]
    choreographies = [c.contact_choreography for c in CARD_ARSENAL.values()]
    assert len(CARD_ARSENAL) == 8
    assert len(set(animations)) == len(CARD_ARSENAL)
    assert len(set(choreographies)) == len(CARD_ARSENAL)

    validate_control_authority("ATTACK", "CARD", "cryo_spear")

    with pytest.raises(ContractViolation):
        validate_control_authority("ATTACK", "MOUSE", "cryo_spear")


def test_algebraic_element_selectors_and_multi_round_mortar_aoe_planner() -> None:
    assert set(ELEMENTAL_SELECTORS.keys()) == {"CRYO", "PHASE_LIGHTNING", "MORTAR_FIRE", "KRYSTAL_RUNE"}
    assert compute_algebraic_element_multiplier("MORTAR_FIRE", "KRYSTAL_RUNE") == 1.5

    enemies = [
        {"id": "E1", "q": 2, "r": 0, "hp": 4, "element": "KRYSTAL_RUNE"},
        {"id": "E2", "q": 2, "r": 1, "hp": 3, "element": "KRYSTAL_RUNE"},
        {"id": "E3", "q": 8, "r": 0, "hp": 5, "element": "CRYO"},
    ]

    plan = StatisticalVisualActionPlanner.plan_multi_round_sequence(
        hero_pos=(0, 0),
        enemies=enemies,
        queued_steps=[
            {"card_id": "mortar_salvo", "input_source": "CARD", "element_selector": "MORTAR_FIRE", "target_q": 2, "target_r": 0},
            {"card_id": "ice_meteor", "input_source": "CARD", "element_selector": "CRYO", "target_q": 2, "target_r": 0},
            {"card_id": "prism_guard", "input_source": "CARD", "element_selector": "KRYSTAL_RUNE", "target_q": 0, "target_r": 0},
        ],
    )

    assert plan["render_projection_only"] is True
    assert plan["total_rounds"] == 3
    assert plan["vital_max_hp_invariant"] == 6

    r1 = plan["projection_timeline"][0]
    assert r1["is_mortar"] is True
    assert r1["aoe_radius"] == 1
    assert len(r1["affected_enemies"]) == 2  # E1 and E2 hit in AoE blast, E3 untouched at distance 6 from center

    r3 = plan["projection_timeline"][2]
    assert r3["projected_hero_hp"] == 6  # Capped cleanly at VITAL_MAX_HP == 6

    ai_view = StatisticalVisualActionPlanner.get_ai_observable_card_moves(
        cooldowns={"ice_meteor": 1.5}, available_mana=3
    )
    assert ai_view["ai_card_awareness_active"] is True
    assert ai_view["total_card_count"] == 8
    assert "ice_meteor" not in ai_view["ready_card_ids"]
    assert "mortar_salvo" in ai_view["ready_card_ids"]

    npc_card = StatisticalVisualActionPlanner.interact_with_npc_via_card_or_dialogue(
        npc_id="BANOVCE_ELDER", interaction_mode="CARD", card_id="prism_guard"
    )
    assert npc_card["peaceful_influence_delta"] == 1

    npc_dlg = StatisticalVisualActionPlanner.interact_with_npc_via_card_or_dialogue(
        npc_id="BANOVCE_ELDER", interaction_mode="DIALOGUE", dialogue_intent="SIGN_TRUCE"
    )
    assert npc_dlg["peaceful_influence_delta"] == 2

    with pytest.raises(ContractViolation):
        StatisticalVisualActionPlanner.interact_with_npc_via_card_or_dialogue(
            npc_id="BANOVCE_ELDER", interaction_mode="DIALOGUE", dialogue_intent="BAD_INTENT"
        )

    # Auto-acquire nearest victim when no target coordinate or ID is pinned + mid-game introspection
    auto_plan = StatisticalVisualActionPlanner.plan_multi_round_sequence(
        hero_pos=(0, 0),
        enemies=[
            {"id": "FAR", "q": 4, "r": 0, "hp": 3, "element": "CRYO"},
            {"id": "NEAR", "q": 1, "r": 0, "hp": 2, "element": "CRYO"},
        ],
        queued_steps=[{"card_id": "cryo_spear", "input_source": "CARD"}],
    )
    assert auto_plan["projection_timeline"][0]["target_hex"] == [1, 0]

    intro = StatisticalVisualActionPlanner.run_midgame_introspection(
        hero_pos=(0, 0),
        hero_hp=6,
        enemies=[
            {"id": "FAR", "q": 4, "r": 0, "hp": 3},
            {"id": "NEAR", "q": 1, "r": 0, "hp": 2},
        ],
        selected_enemy_id=None,
        active_card_id="cryo_spear",
        uma_utilization=0.34,
        recent_step_trace=["MOVE_TO_HEX", "AUTO_MARK_NEAREST", "CARD_STRIKE"],
    )
    assert intro["observer_only"] is True
    assert intro["state_delta"] == 0
    assert intro["effective_target_id"] == "NEAR"
    assert intro["auto_acquired_nearest_victim"] is True
    assert intro["uma_margin_remaining"] > 0.40
