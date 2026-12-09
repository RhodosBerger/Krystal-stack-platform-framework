#!/usr/bin/env python3
"""
KRYSTAL STACK // ALGEBRAIC CARD ACTION PLANNER, MORTAR/AOE & ELEMENT SELECTORS
==============================================================================
Couples the statistical combat/synergy model with the visual card projection model:
  1. Control Mode Contract (`Mouse = Hero Access/Movement/Mark ONLY`, `Cards = Attack Execution ONLY`):
     Attempting to dispatch an attack with `input_source="MOUSE"` fails with `ContractViolation` (Delta S = 0).
  2. Full Card Arsenal Covering All Tactical Move Variations & Unique Per-Card Animations:
     Single-target spear, AoE ice meteor, ballistic mortar barrage, AoE whirlwind, sanctuary prism
     shield (clamped to VITAL_MAX_HP == 6), algebraic chain selector, beacon trap, and combo relic.
  3. Algebraic Elemental Matrix Model (`CRYO`, `PHASE_LIGHTNING`, `MORTAR_FIRE`, `KRYSTAL_RUNE`)
     with element selectors driving synergy multipliers across enemies in AoE radius.
  4. Multi-Round Sequence Planner: Queue N turns of card actions upfront (`plan_multi_round_sequence`),
     adaptively mark enemies by statistical lethality & reach, then play pure visual projection (`Render(S) != S`).

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (ContractViolation -> Delta S == 0)
  - Render(S) != S
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation


ELEMENTAL_SELECTORS: Dict[str, Dict[str, Any]] = {
    "CRYO": {"index": 0, "color_hex": "#38bdf8", "status_effect": "SLOWED", "strong_vs": "MORTAR_FIRE"},
    "PHASE_LIGHTNING": {"index": 1, "color_hex": "#2dd4bf", "status_effect": "STAGGERED", "strong_vs": "CRYO"},
    "MORTAR_FIRE": {"index": 2, "color_hex": "#fb7185", "status_effect": "SHATTERED_ARMOR", "strong_vs": "KRYSTAL_RUNE"},
    "KRYSTAL_RUNE": {"index": 3, "color_hex": "#fbbf24", "status_effect": "MARKED_RESONANT", "strong_vs": "PHASE_LIGHTNING"},
}

# 4x4 algebraic affinity operator A_{i,j} between attacker element i and enemy armor element j
ALGEBRAIC_AFFINITY_MATRIX: Tuple[Tuple[float, ...], ...] = (
    (1.00, 0.90, 1.45, 1.15),  # CRYO vs [CRYO, PHASE, FIRE, KRYSTAL]
    (1.45, 1.00, 1.05, 0.90),  # PHASE_LIGHTNING
    (0.85, 1.10, 1.00, 1.50),  # MORTAR_FIRE
    (1.15, 1.45, 0.95, 1.00),  # KRYSTAL_RUNE
)


@dataclass(frozen=True)
class AttackCardSpec:
    card_id: str
    key: str
    name: str
    move_variation: str
    element: str
    base_dmg: int
    heal: int
    range_hex: int
    aoe_radius: int
    is_mortar: bool
    mana_cost: int
    animation_id: str
    contact_choreography: str


CARD_ARSENAL: Dict[str, AttackCardSpec] = {
    "cryo_spear": AttackCardSpec("cryo_spear", "1", "Mrázový Oštep", "RANGED_PRECISION", "CRYO", 2, 0, 4, 0, False, 1, "anim_cryo_lance_thrust", "mk_pierce_impale_stagger"),
    "ice_meteor": AttackCardSpec("ice_meteor", "2", "Kruhová Smršť", "AOE_ORBITAL_DROP", "CRYO", 3, 0, 5, 1, False, 3, "anim_meteor_sky_drop", "mk_overhead_slam_frost_shatter"),
    "mortar_salvo": AttackCardSpec("mortar_salvo", "3", "Dúhová Baráž", "BALLISTIC_MORTAR_AOE", "MORTAR_FIRE", 3, 0, 6, 1, True, 2, "anim_mortar_parabolic_arc", "mk_artillery_launch_knockback"),
    "prism_guard": AttackCardSpec("prism_guard", "4", "Fázový Štít", "DEFENSE_HEAL_WARD", "KRYSTAL_RUNE", 0, 2, 2, 0, False, 2, "anim_prism_dome_fortify", "mk_parry_counter_shield_push"),
    "whirlwind": AttackCardSpec("whirlwind", "5", "Bleskový Vírový Rez", "AOE_MELEE_SPIN", "PHASE_LIGHTNING", 2, 0, 2, 2, False, 2, "anim_whirlwind_dual_ring", "mk_spinning_uppercut_tornado"),
    "algebraic_pulse": AttackCardSpec("algebraic_pulse", "6", "Rúnová Pečať", "ELEMENT_SELECTOR_CHAIN", "PHASE_LIGHTNING", 2, 0, 4, 1, False, 2, "anim_algebraic_chain_tether", "mk_tether_pull_chain_shock"),
    "beacon_trap": AttackCardSpec("beacon_trap", "7", "Tieňový Výpad", "TACTICAL_REPOSITION_TRAP", "KRYSTAL_RUNE", 1, 0, 3, 1, False, 1, "anim_beacon_step_glyph", "mk_shadow_dash_elbow_seal"),
    "ext_theory": AttackCardSpec("ext_theory", "8", "Rezolithový Aegis", "HYBRID_COMBO_FINISHER", "KRYSTAL_RUNE", 2, 2, 3, 1, False, 3, "anim_combo_double_beam", "mk_fatal_twin_beam_finisher"),
}


def compute_algebraic_element_multiplier(attacker_element: str, defender_element: str) -> float:
    if attacker_element not in ELEMENTAL_SELECTORS:
        raise ContractViolation(f"Unsupported attacker element selector: {attacker_element}")
    if defender_element not in ELEMENTAL_SELECTORS:
        raise ContractViolation(f"Unsupported defender element: {defender_element}")
    row = ELEMENTAL_SELECTORS[attacker_element]["index"]
    col = ELEMENTAL_SELECTORS[defender_element]["index"]
    return ALGEBRAIC_AFFINITY_MATRIX[row][col]


def validate_control_authority(action_kind: str, input_source: str, selected_card_id: Optional[str]) -> None:
    """Enforce global control invariant:
      - Mouse accesses/moves character or marks target (`MOVE_OR_MARK`),
      - Attack execution is allowed STRICTLY via Card selection (`input_source == "CARD"`).
    """
    if input_source not in ("MOUSE", "CARD"):
        raise ContractViolation(f"Unknown input_source: {input_source}")

    if action_kind == "ATTACK":
        if input_source != "CARD":
            raise ContractViolation(
                "Control invariant violation: Attacks must always be executed via Attack Cards, never raw MOUSE clicks (Delta S = 0)."
            )
        if not selected_card_id or selected_card_id not in CARD_ARSENAL:
            raise ContractViolation(f"Invalid or missing Attack Card ID: {selected_card_id}")


class StatisticalVisualActionPlanner:
    """Pairs statistical lethality estimation with multi-round card-action queue planning."""

    @staticmethod
    def adaptively_mark_enemies(
        hero_pos: Tuple[int, int],
        enemies: Sequence[Dict[str, Any]],
        selected_card_id: str,
        active_element_selector: str,
    ) -> List[Dict[str, Any]]:
        """Score, rank, and assign adaptive visual aura marks to all visible living enemies."""
        if selected_card_id not in CARD_ARSENAL:
            raise ContractViolation(f"Unknown card_id '{selected_card_id}'.")
        if active_element_selector not in ELEMENTAL_SELECTORS:
            raise ContractViolation(f"Unknown element selector '{active_element_selector}'.")

        card = CARD_ARSENAL[selected_card_id]
        eff_element = active_element_selector
        marked: List[Dict[str, Any]] = []

        for en in enemies:
            hp = int(en.get("hp", 0))
            if hp <= 0:
                continue
            eq, er = int(en.get("q", 0)), int(en.get("r", 0))
            dq = eq - hero_pos[0]
            dr = er - hero_pos[1]
            hops = int((abs(dq) + abs(dq + dr) + abs(dr)) // 2)
            in_range = hops <= card.range_hex

            enemy_elem = str(en.get("element", "CRYO"))
            alg_mult = compute_algebraic_element_multiplier(eff_element, enemy_elem)
            p_hit = round(max(0.20, min(0.98, 0.94 - 0.08 * max(0, hops - 1))), 3)
            expected_dmg = round(max(0.0, card.base_dmg * alg_mult * p_hit), 3) if in_range or card.is_mortar else 0.0

            if not in_range:
                mark_tier = "OUT_OF_RANGE_MONITOR"
                aura_hex = "#64748b"
            elif expected_dmg >= hp:
                mark_tier = "ADAPTIVE_LETHAL_TARGET"
                aura_hex = "#fb7185"
            elif alg_mult >= 1.4:
                mark_tier = "WEAKNESS_AMPLIFIED"
                aura_hex = "#fbbf24"
            else:
                mark_tier = "TACTICAL_IN_RANGE"
                aura_hex = "#38bdf8"

            marked.append(
                {
                    "enemy_id": en["id"],
                    "distance_hops": hops,
                    "in_reach": in_range,
                    "hit_probability": p_hit,
                    "algebraic_multiplier": alg_mult,
                    "expected_statistical_damage": expected_dmg,
                    "adaptive_mark_tier": mark_tier,
                    "visual_aura_hex": aura_hex,
                }
            )

        marked.sort(key=lambda m: (not m["in_reach"], -m["expected_statistical_damage"], m["distance_hops"]))
        return marked

    @classmethod
    def plan_multi_round_sequence(
        cls,
        hero_pos: Tuple[int, int],
        enemies: Sequence[Dict[str, Any]],
        queued_steps: Sequence[Dict[str, Any]],
        uma_budget_ratio: float = 0.42,
    ) -> Dict[str, Any]:
        """Validate a multi-round card-action plan upfront and emit pure step-by-step
        visual + statistical projection frames (`Render(S) != S`) so the player watches execution cleanly.
        """
        if not queued_steps or len(queued_steps) > 8:
            raise ContractViolation("Multi-round queue must contain 1 to 8 planned steps.")
        if uma_budget_ratio >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(f"UMA budget {uma_budget_ratio} reaches cap {UMA_SATURATION_THRESHOLD}.")

        # Mutable simulation workspace (authority state outside remains untouched until commit)
        sim_enemies = {e["id"]: dict(e) for e in enemies if int(e.get("hp", 0)) > 0}
        cur_pos = (int(hero_pos[0]), int(hero_pos[1]))
        hero_hp = VITAL_MAX_HP
        timeline: List[Dict[str, Any]] = []

        for round_idx, step in enumerate(queued_steps, start=1):
            card_id = step.get("card_id", "")
            input_source = step.get("input_source", "CARD")
            elem_sel = step.get("element_selector", CARD_ARSENAL[card_id].element if card_id in CARD_ARSENAL else "CRYO")
            validate_control_authority("ATTACK", input_source=input_source, selected_card_id=card_id)

            card = CARD_ARSENAL[card_id]
            target_q_raw = step.get("target_q")
            target_r_raw = step.get("target_r")

            # Auto-select nearest living victim in reach when no explicit target coordinate is pinned
            if target_q_raw is None or target_r_raw is None:
                living = [en for en in sim_enemies.values() if int(en.get("hp", 0)) > 0]
                living.sort(
                    key=lambda en: int(
                        (
                            abs(int(en["q"]) - cur_pos[0])
                            + abs((int(en["q"]) - cur_pos[0]) + (int(en["r"]) - cur_pos[1]))
                            + abs(int(en["r"]) - cur_pos[1])
                        )
                        // 2
                    )
                )
                if living:
                    target_q = int(living[0]["q"])
                    target_r = int(living[0]["r"])
                else:
                    target_q, target_r = cur_pos
            else:
                target_q = int(target_q_raw)
                target_r = int(target_r_raw)

            dq = target_q - cur_pos[0]
            dr = target_r - cur_pos[1]
            reach_hops = int((abs(dq) + abs(dq + dr) + abs(dr)) // 2)
            in_reach = reach_hops <= card.range_hex

            if card.heal > 0:
                hero_hp = min(VITAL_MAX_HP, hero_hp + card.heal)

            # Evaluate AoE / Mortar / Single hits across matching radius around target hex
            affected_enemies: List[Dict[str, Any]] = []
            if in_reach and card.base_dmg > 0:
                for eid, en in sim_enemies.items():
                    if int(en["hp"]) <= 0:
                        continue
                    edq = int(en["q"]) - target_q
                    edr = int(en["r"]) - target_r
                    blast_dist = int((abs(edq) + abs(edq + edr) + abs(edr)) // 2)
                    if blast_dist <= card.aoe_radius:
                        mult = compute_algebraic_element_multiplier(elem_sel, str(en.get("element", "CRYO")))
                        dealt = max(1, int(round(card.base_dmg * mult)))
                        en["hp"] = max(0, int(en["hp"]) - dealt)
                        affected_enemies.append(
                            {"enemy_id": eid, "damage_projected": dealt, "remaining_hp": en["hp"], "blast_dist": blast_dist}
                        )

            adaptive_snapshot = cls.adaptively_mark_enemies(
                cur_pos,
                list(sim_enemies.values()),
                selected_card_id=card_id,
                active_element_selector=elem_sel,
            )

            timeline.append(
                {
                    "round": round_idx,
                    "card_id": card.card_id,
                    "card_name": card.name,
                    "move_variation": card.move_variation,
                    "animation_id": card.animation_id,
                    "element_selector": elem_sel,
                    "target_hex": [target_q, target_r],
                    "reach_hops": reach_hops,
                    "in_reach": in_reach,
                    "is_mortar": card.is_mortar,
                    "aoe_radius": card.aoe_radius,
                    "affected_enemies": affected_enemies,
                    "projected_hero_hp": hero_hp,
                    "adaptive_marks_after_step": adaptive_snapshot,
                }
            )

        plan_digest = hashlib.sha256(f"{hero_pos}:{len(queued_steps)}:{uma_budget_ratio}".encode("utf-8")).hexdigest()[:12]
        return {
            "plan_id": f"PLN_{plan_digest.upper()}",
            "render_projection_only": True,
            "control_contract": {"mouse": "HERO_ACCESS_MOVE_MARK_ONLY", "cards": "ATTACK_EXECUTION_ONLY"},
            "total_rounds": len(timeline),
            "projection_timeline": timeline,
            "vital_max_hp_invariant": VITAL_MAX_HP,
            "uma_ceiling": UMA_SATURATION_THRESHOLD,
        }

    @staticmethod
    def get_ai_observable_card_moves(
        cooldowns: Optional[Dict[str, float]] = None,
        available_mana: int = 9,
    ) -> Dict[str, Any]:
        """Expose full live inventory of available card moves to enemy/director AI."""
        cd_map = cooldowns or {}
        moves = []
        for spec in CARD_ARSENAL.values():
            rem_cd = max(0.0, float(cd_map.get(spec.card_id, 0.0)))
            moves.append(
                {
                    "card_id": spec.card_id,
                    "move_variation": spec.move_variation,
                    "element": spec.element,
                    "range_hex": spec.range_hex,
                    "aoe_radius": spec.aoe_radius,
                    "is_mortar": spec.is_mortar,
                    "ready": (rem_cd <= 0.0) and (available_mana >= spec.mana_cost),
                    "cooldown_remaining": rem_cd,
                }
            )
        return {
            "ai_card_awareness_active": True,
            "total_card_count": len(moves),
            "ready_card_ids": [m["card_id"] for m in moves if m["ready"]],
            "card_moves": moves,
        }

    @staticmethod
    def interact_with_npc_via_card_or_dialogue(
        npc_id: str,
        interaction_mode: str,
        card_id: Optional[str] = None,
        dialogue_intent: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Allow cursor-targeted exploration to resolve NPC actions either via tactical cards
        or accompanying diplomatic dialogues while keeping VITAL_MAX_HP == 6.
        """
        if not npc_id or not npc_id.strip():
            raise ContractViolation("npc_id must be non-empty.")
        if interaction_mode not in ("CARD", "DIALOGUE"):
            raise ContractViolation("NPC interaction_mode must be 'CARD' or 'DIALOGUE'.")

        if interaction_mode == "CARD":
            if not card_id or card_id not in CARD_ARSENAL:
                raise ContractViolation(f"Unknown card_id '{card_id}' for NPC card interaction.")
            card = CARD_ARSENAL[card_id]
            return {
                "npc_id": npc_id,
                "mode": "CARD",
                "applied_card": card.card_id,
                "element": card.element,
                "peaceful_influence_delta": 1 if card.heal > 0 else -1,
                "vital_max_hp_invariant": VITAL_MAX_HP,
            }

        allowed_intents = ("GREET_ENVOY", "SIGN_TRUCE", "TRADE_SUPPLY", "SING_MOR_HO")
        if dialogue_intent not in allowed_intents:
            raise ContractViolation(f"Unsupported companion dialogue_intent: {dialogue_intent}")
        return {
            "npc_id": npc_id,
            "mode": "DIALOGUE",
            "dialogue_intent": dialogue_intent,
            "peaceful_influence_delta": 2,
            "vital_max_hp_invariant": VITAL_MAX_HP,
        }

    @staticmethod
    def run_midgame_introspection(
        hero_pos: Tuple[int, int],
        hero_hp: int,
        enemies: Sequence[Dict[str, Any]],
        selected_enemy_id: Optional[str],
        active_card_id: str,
        uma_utilization: float,
        recent_step_trace: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Perform read-only mid-game introspection (`Observer != Authority`): inspects live card
        readiness, resolves nearest-victim fallback when unmarked, verifies invariants, and emits
        an explainable causal snapshot of active game steps.
        """
        if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(f"Introspection detected UMA saturation violation: {uma_utilization}")
        if not (0 <= hero_hp <= VITAL_MAX_HP):
            raise ContractViolation(f"Introspection detected HP invariant violation: {hero_hp} > {VITAL_MAX_HP}")
        if active_card_id not in CARD_ARSENAL:
            raise ContractViolation(f"Unknown active_card_id '{active_card_id}'.")

        living = [e for e in enemies if int(e.get("hp", 0)) > 0]
        living.sort(
            key=lambda e: int(
                (
                    abs(int(e["q"]) - hero_pos[0])
                    + abs((int(e["q"]) - hero_pos[0]) + (int(e["r"]) - hero_pos[1]))
                    + abs(int(e["r"]) - hero_pos[1])
                )
                // 2
            )
        )
        effective_target = next((e["id"] for e in living if e["id"] == selected_enemy_id), None)
        auto_acquired = False
        if effective_target is None and living:
            effective_target = living[0]["id"]
            auto_acquired = True

        return {
            "observer_only": True,
            "state_delta": 0,
            "hero_pos": list(hero_pos),
            "hero_hp": hero_hp,
            "vital_max_hp_invariant": VITAL_MAX_HP,
            "uma_utilization": uma_utilization,
            "uma_margin_remaining": round(UMA_SATURATION_THRESHOLD - uma_utilization, 4),
            "active_card_id": active_card_id,
            "selected_enemy_id": selected_enemy_id,
            "effective_target_id": effective_target,
            "auto_acquired_nearest_victim": auto_acquired,
            "living_threat_count": len(living),
            "midgame_step_trace": list(recent_step_trace),
        }
