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

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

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
    MOVEMENT_ARCHETYPES: Dict[str, Dict[str, Any]] = {
        "FLANK_SKIRMISHER": {
            "preferred_band": 2,
            "lunge_speed": 4.4,
            "windup_s": 0.36,
            "stride_arc_m": 0.48,
            "slash_style": "DUAL_CROSS_SLICE",
            "counter_window_s": 0.42,
        },
        "HEAVY_BERSERKER": {
            "preferred_band": 1,
            "lunge_speed": 3.5,
            "windup_s": 0.52,
            "stride_arc_m": 0.25,
            "slash_style": "OVERHEAD_CLEAVE",
            "counter_window_s": 0.55,
        },
        "CASTER_KITE": {
            "preferred_band": 3,
            "lunge_speed": 3.8,
            "windup_s": 0.44,
            "stride_arc_m": 0.62,
            "slash_style": "ARCANE_LANCE_RETREAT",
            "counter_window_s": 0.48,
        },
        "APEX_DUELIST": {
            "preferred_band": 2,
            "lunge_speed": 5.1,
            "windup_s": 0.34,
            "stride_arc_m": 0.54,
            "slash_style": "SYMPLECTIC_PIROUETTE",
            "counter_window_s": 0.38,
        },
    }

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
        movement_archetype: str = "FLANK_SKIRMISHER",
        wave_disturbance_delta_psi: float = 0.12,
        uma_utilization: float = 0.34,
        board_radius: int = 5,
    ) -> Dict[str, Any]:
        if difficulty not in cls.VALID_DIFFICULTIES:
            raise ContractViolation(
                f"Unknown enemy difficulty '{difficulty}'",
                violation_code="ERR_ENEMY_DIFFICULTY",
            )
        if movement_archetype not in cls.MOVEMENT_ARCHETYPES:
            raise ContractViolation(
                f"Unknown enemy movement_archetype '{movement_archetype}'",
                violation_code="ERR_ENEMY_ARCHETYPE",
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

        arch_cfg = cls.MOVEMENT_ARCHETYPES[movement_archetype]
        # Target comfortable tactical engagement band calibrated by archetype & HP
        preferred_dist = 3 if enemy_hp <= 2 else int(arch_cfg["preferred_band"])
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
            combat_maneuver = "CIRCLE_STANCE_HOLD"
        elif enemy_hp <= 2:
            mode = "FAIR_COOLDOWN_REGROUP"
            dmg = 1 if new_dist <= 3 and player_hp > 2 else 0
            intent = "Ústup na okraj pre zotavenie (nízke ohrozenie)"
            combat_maneuver = "EVASIVE_BACKSTEP"
        elif new_dist <= 3:
            mode = "SYNCHRONIZED_FLANK"
            raw_dmg = 2 if (difficulty == "contested" and wave_disturbance_delta_psi >= 0.23) else 1
            # Fairness guard: never reduce player below 1 HP in a single AI reaction tick from > 2 HP
            dmg = min(raw_dmg, max(0, player_hp - 1)) if player_hp > 1 else 0
            intent = f"Synchronizovaný výpad na ({player_q}, {player_r})"
            combat_maneuver = "HEAVY_CLEAVE" if movement_archetype == "HEAVY_BERSERKER" else (
                "FEINT_LUNGE" if movement_archetype == "APEX_DUELIST" else "CIRCLE_FLANK"
            )
        else:
            mode = "APPROACH_AXIS"
            dmg = 0
            intent = "Priblíženie po boku mortárovej osi"
            combat_maneuver = "ARCANE_REPOSITION" if movement_archetype == "CASTER_KITE" else "CLOSING_STRIDE"

        dq_axis = float(player_q - nq)
        dr_axis = float(player_r - nr)
        axis_len = math.hypot(dq_axis, dr_axis) or 1.0
        lunge_vec = (round(dq_axis / axis_len, 4), round(dr_axis / axis_len, 4))
        battle_choreography = {
            "movement_archetype": movement_archetype,
            "combat_maneuver": combat_maneuver,
            "slash_style": arch_cfg["slash_style"],
            "approach_stride_m": round(float(arch_cfg["stride_arc_m"]), 3),
            "windup_telegraph_s": float(arch_cfg["windup_s"]),
            "lunge_speed": float(arch_cfg["lunge_speed"]),
            "lunge_vector_qr": [lunge_vec[0], lunge_vec[1]],
            "clash_midpoint_ratio": 0.72 if dmg > 0 else 0.45,
            "recovery_step_s": 0.28,
            "counter_window_s": float(arch_cfg["counter_window_s"]),
            "mutual_clash_expected": bool(dmg > 0 or combat_maneuver in ("CIRCLE_FLANK", "HEAVY_CLEAVE", "FEINT_LUNGE")),
            "fast_render_keyframe_slots": 4,
        }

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
            "battle_choreography": battle_choreography,
        }

    @classmethod
    def synthesize_witcher_contract_encounter(
        cls,
        *,
        sector_id: str = "SEC_TATRY_DUNAJ_01",
        city_key: str = "bratislava_castle_danube",
        player_q: int = 0,
        player_r: int = 0,
        uma_utilization: float = 0.34,
        chosen_branch: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Synthesizes an immersive Witcher-3-style monster contract encounter anchored in
        Krystal Stack's distinct Tatry/Danube visual identity, complete with clues, alchemy oils,
        branching moral/tactical paths, multi-archetype enemy choreography, and fast-render budgets.
        """
        if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"UMA={uma_utilization} violates < {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
                violation_code="ERR_WITCHER_UMA_VETO",
            )
        valid_branches = ("INVESTIGATE_CLUES", "APPLY_ALCHEMICAL_OIL", "CHALLENGE_DIRECT_DUEL")
        if chosen_branch is not None and chosen_branch not in valid_branches:
            raise ContractViolation(
                f"Unknown Witcher contract branch '{chosen_branch}'",
                violation_code="ERR_WITCHER_BRANCH",
            )

        seed_hex = hashlib.sha256(f"{sector_id}|{city_key}".encode("utf-8")).hexdigest()
        contracts = (
            {
                "contract_id": "KONTRAKT_VAH_LESHEN",
                "title": "Kontrakt: Prízrak Dunajských Terás",
                "monster_name": "Karpatský Prízrak (Apex Duelist)",
                "weakness_oil": "Olej proti Prízrakom (+1 DMG & prelomenie krytu)",
                "recommended_sign": "Bariéra Quen / Iskra Igni",
                "recommended_recipe": "TATRA_SWORD",
                "archetype": "APEX_DUELIST",
                "clue_locations_qr": [[player_q + 1, player_r], [player_q + 2, player_r - 1]],
            },
            {
                "contract_id": "KONTRAKT_TATRY_GRIFFIN",
                "title": "Kontrakt: Okovaný Tieň spod Kriváňa",
                "monster_name": "Železný Strážca Brán (Heavy Berserker)",
                "weakness_oil": "Búrkový Olej (+1 DMG proti brneniu)",
                "recommended_sign": "Blesk Zvitok / Úder Aard",
                "recommended_recipe": "STORM_SCROLL",
                "archetype": "HEAVY_BERSERKER",
                "clue_locations_qr": [[player_q - 1, player_r + 2], [player_q + 1, player_r + 1]],
            },
            {
                "contract_id": "KONTRAKT_NOIR_WRAITH",
                "title": "Kontrakt: Hmla nad Kamennou Pasážou",
                "monster_name": "Nočný Káčerový Mág (Caster Kite)",
                "weakness_oil": "Strieborný Nitrát (+1 DMG pri protiútoku)",
                "recommended_sign": "Prizma Štít / Časová Vlna",
                "recommended_recipe": "FAIRY_ELIXIR",
                "archetype": "CASTER_KITE",
                "clue_locations_qr": [[player_q + 2, player_r], [player_q + 1, player_r - 2]],
            },
        )
        c_idx = int(seed_hex[:4], 16) % len(contracts)
        base_contract = contracts[c_idx]
        target_eq, target_er = base_contract["clue_locations_qr"][1]
        turn_plan = cls.evaluate_synchronized_turn(
            player_q=player_q,
            player_r=player_r,
            enemy_q=target_eq,
            enemy_r=target_er,
            player_hp=VITAL_MAX_HP,
            enemy_hp=VITAL_MAX_HP,
            difficulty="contested",
            movement_archetype=base_contract["archetype"],
            wave_disturbance_delta_psi=0.25,
            uma_utilization=uma_utilization,
        )
        active_branch = chosen_branch or "INVESTIGATE_CLUES"

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "sector_id": sector_id,
            "city_key": city_key,
            "render_ne_state": True,
            "witcher_contract": {
                "contract_id": base_contract["contract_id"],
                "title": base_contract["title"],
                "monster_name": base_contract["monster_name"],
                "weakness_oil": base_contract["weakness_oil"],
                "recommended_sign": base_contract["recommended_sign"],
                "recommended_recipe": base_contract["recommended_recipe"],
                "clue_locations_qr": base_contract["clue_locations_qr"],
                "active_branch": active_branch,
                "branching_options": [
                    {
                        "branch_id": "INVESTIGATE_CLUES",
                        "label": "Medailón & Stopy",
                        "effect": "Odhalí slabiny nepriateľa a zberné body na mape bez okamžitej straty HP.",
                    },
                    {
                        "branch_id": "APPLY_ALCHEMICAL_OIL",
                        "label": "Alchymistická Príprava",
                        "effect": "Nanesie olej na čepeľ (+1 DMG v súboji) a aktivuje obranný Quen kryt.",
                    },
                    {
                        "branch_id": "CHALLENGE_DIRECT_DUEL",
                        "label": "Priamy Súboj",
                        "effect": "Okamžitý symplektický výpad oboch bojovníkov o vysokú trofej a XP.",
                    },
                ],
            },
            "enemy_combat_unit": {
                "archetype": base_contract["archetype"],
                "pos_qr": [target_eq, target_er],
                "hp": VITAL_MAX_HP,
                "synchronized_turn": turn_plan,
            },
            "fast_render_pipeline_spec": {
                "max_draw_call_budget": 145,
                "instanced_slash_pool_size": 12,
                "symplectic_substeps": 4,
                "shader_profile": "KRYSTAL_NOIR_GOLD_TATRY",
            },
        }
