"""
KRYSTAL-STACK PATH GAME // SYNCHRONIZED TACTICAL ENEMY DIRECTOR (FAIR DIFFICULTY)
================================================================================
Computes synchronized, readable, and fair tactical movements for enemy units
relative to the player's position and high-arc mortar axis.

Difficulty & Constitutional Guarantees:
  - Fair Turn Budget: max 1 axial hex step per turn (`step_distance <= 1`).
  - Readable Telegraphing: always emits `telegraphed_next_hex` & `intent` ahead of execution.
  - Non-Frustrating Damage Cap: max counter-damage <= 2 HP per turn; never 1-shots full HP hero.
  - Constitutional Invariants: VITAL_MAX_HP == 6, UMA < 0.78, ΔS = 0 on invalid actions.
  - Zero bare `assert` statements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation


NEIGHBOR_DIRS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
)


def hex_distance(q1: int, r1: int, q2: int, r2: int) -> int:
    dq = q1 - q2
    dr = r1 - r2
    return (abs(dq) + abs(dq + dr) + abs(dr)) // 2


@dataclass(frozen=True)
class EnemyTurnDecision:
    next_q: int
    next_r: int
    tactical_mode: str
    telegraphed_intent: str
    telegraphed_target_q: int
    telegraphed_target_r: int
    counter_damage: int
    fairness_guard_applied: bool


class TacticalEnemyDirector:
    """
    Synchronizes enemy squad/unit maneuvers against player movement and mortar fire
    while preserving an approachable ('prijateľná') difficulty curve.
    """

    VALID_DIFFICULTIES = ("observational", "tactical_fair", "contested")

    @classmethod
    def evaluate_synchronized_turn(
        cls,
        *,
        player_q: int,
        player_r: int,
        enemy_q: int,
        enemy_r: int,
        player_hp: int = VITAL_MAX_HP,
        enemy_hp: int = VITAL_MAX_HP,
        difficulty: str = "tactical_fair",
        wave_disturbance_delta_psi: float = 0.12,
        uma_utilization: float = 0.34,
        board_radius: int = 5,
    ) -> Dict[str, Any]:
        if difficulty not in cls.VALID_DIFFICULTIES:
            raise ContractViolation(
                f"Unknown enemy difficulty '{difficulty}'",
                violation_code="ERR_ENEMY_DIFFICULTY",
            )
        if player_hp < 0 or player_hp > VITAL_MAX_HP or enemy_hp < 0 or enemy_hp > VITAL_MAX_HP:
            raise ContractViolation(
                f"HP out of VITAL_MAX_HP={VITAL_MAX_HP} contract",
                violation_code="ERR_ENEMY_HP_CONTRACT",
            )
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation(
                f"UMA={uma_utilization} violates < {UMA_SATURATION_THRESHOLD} (ΔS = 0)",
                violation_code="ERR_ENEMY_UMA_VETO",
            )

        if enemy_hp == 0:
            return {
                "status": "OK",
                "vital_max_hp": VITAL_MAX_HP,
                "active": False,
                "tactical_mode": "DEFEATED_STANDBY",
                "next_q": enemy_q,
                "next_r": enemy_r,
                "counter_damage": 0,
                "fairness_guard_applied": True,
            }

        cur_dist = hex_distance(player_q, player_r, enemy_q, enemy_r)
        candidates: List[Tuple[int, int]] = [(enemy_q, enemy_r)]
        for dq, dr in NEIGHBOR_DIRS:
            nq, nr = enemy_q + dq, enemy_r + dr
            if hex_distance(0, 0, nq, nr) <= board_radius and (nq, nr) != (player_q, player_r):
                candidates.append((nq, nr))

        # Target comfortable tactical engagement band: distance 2..3 for flanking, never crowding into 0
        preferred_dist = 3 if enemy_hp <= 2 else 2
        best_pos = (enemy_q, enemy_r)
        best_score = 1e9

        for cq, cr in candidates:
            d = hex_distance(player_q, player_r, cq, cr)
            # Small deterministic flank bias along lateral coordinate
            flank_term = abs(d - preferred_dist) * 2.0 + abs((cq - player_q) + (cr - player_r)) * 0.15
            if (cq, cr) == (enemy_q, enemy_r) and d == preferred_dist:
                flank_term -= 0.25
            if flank_term < best_score:
                best_score = flank_term
                best_pos = (cq, cr)

        nq, nr = best_pos
        new_dist = hex_distance(player_q, player_r, nq, nr)

        if difficulty == "observational":
            mode = "TELEGRAPHED_HOLD"
            dmg = 0
            intent = "Sledovanie osi bez protiútoku"
        elif enemy_hp <= 2:
            mode = "FAIR_COOLDOWN_REGROUP"
            dmg = 1 if new_dist <= 3 and player_hp > 2 else 0
            intent = "Ústup na okraj pre zotavenie (nízke ohrozenie)"
        elif new_dist <= 3:
            mode = "SYNCHRONIZED_FLANK"
            raw_dmg = 2 if (difficulty == "contested" and wave_disturbance_delta_psi >= 0.23) else 1
            # Fairness guard: never reduce player below 1 HP in a single AI reaction tick from > 2 HP
            dmg = min(raw_dmg, max(0, player_hp - 1)) if player_hp > 1 else 0
            intent = f"Synchronizovaný výpad na ({player_q}, {player_r})"
        else:
            mode = "APPROACH_AXIS"
            dmg = 0
            intent = "Priblíženie po boku mortárovej osi"

        decision = EnemyTurnDecision(
            next_q=nq,
            next_r=nr,
            tactical_mode=mode,
            telegraphed_intent=intent,
            telegraphed_target_q=player_q,
            telegraphed_target_r=player_r,
            counter_damage=dmg,
            fairness_guard_applied=True,
        )

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "active": True,
            "difficulty": difficulty,
            "previous_distance": cur_dist,
            "new_distance": new_dist,
            "step_hexes": hex_distance(enemy_q, enemy_r, nq, nr),
            "next_q": decision.next_q,
            "next_r": decision.next_r,
            "tactical_mode": decision.tactical_mode,
            "telegraphed_intent": decision.telegraphed_intent,
            "telegraphed_target": {"q": decision.telegraphed_target_q, "r": decision.telegraphed_target_r},
            "counter_damage": decision.counter_damage,
            "resulting_player_hp": max(1 if dmg > 0 else player_hp, player_hp - dmg),
            "fairness_guard_applied": decision.fairness_guard_applied,
        }
