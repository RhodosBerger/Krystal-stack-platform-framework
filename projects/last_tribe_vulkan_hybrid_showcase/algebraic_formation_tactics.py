#!/usr/bin/env python3
"""
KRYSTAL ENGINE V2 // ALGEBRAIC FORMATION & GUARDIAN TACTICS ENGINE
==================================================================
Dihedral D6 axial hex formation generator + composable Race/Tribe algebraic
operators + Guardian tactical doctrines (`INTERPOSE`, `PHALANX_LOCK`,
`CORRIDOR_PEEL`) with zero bare `assert` statements.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA utilization < 0.78 (ContractViolation -> Delta S == 0)
  - Distance-preserving D6 symmetry: hex_distance(rotate_d6(u, h)) == hex_distance(u)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.tactical_enemy_director import (
    NEIGHBOR_DIRS,
    hex_distance,
)

HexCoord = Tuple[int, int]

CLASS_IDS: Tuple[str, ...] = ("GUARD", "ZERK", "ARCHON", "RANGER")
RACE_IDS: Tuple[str, ...] = ("HORALI", "PODOLANCI", "BRALNI", "VILI_MAGOVIA")
DOCTRINE_IDS: Tuple[str, ...] = ("INTERPOSE", "PHALANX_LOCK", "CORRIDOR_PEEL")

# Canonical h=0 (+q East) relative offsets: (dq, dr, role)
CLASS_FORMATIONS: Dict[str, Dict[str, Any]] = {
    "GUARD": {
        "label": "🛡️ Klin Štítov (Aegis Wedge)",
        "symmetry": "C3_FRONT_ARC",
        "slots": ((0, 0, "VIP"), (1, 0, "VANGUARD"), (1, -1, "LEFT_BRACE"), (0, 1, "RIGHT_BRACE"), (-1, 0, "BANNER")),
        "armor_bonus": 1,
        "burst_bonus": 0,
    },
    "ZERK": {
        "label": "⚔️ Kliešťový Polmesiac (Twin Pincer)",
        "symmetry": "Z2_SPLIT_FLANK",
        "slots": ((0, 0, "LEADER"), (1, 0, "STRIKER_A"), (0, 1, "STRIKER_B"), (-1, 2, "ENVELOPER")),
        "armor_bonus": 0,
        "burst_bonus": 1,
    },
    "ARCHON": {
        "label": "🔮 Rezonančný Trojuholník (D3 Ring)",
        "symmetry": "D3_SANCTUARY",
        "slots": ((0, 0, "CASTER"), (2, -1, "WARDEN_1"), (-1, 2, "WARDEN_2"), (-1, -1, "WARDEN_3")),
        "armor_bonus": 0,
        "burst_bonus": 0,
    },
    "RANGER": {
        "label": "🏹 Diagonálny Ešelón (Zbojnícky Sled)",
        "symmetry": "D2_SKIRMISH_LANE",
        "slots": ((0, 0, "SCOUT"), (1, -2, "POINT"), (-1, 1, "REARGUARD"), (-2, 1, "FLANK_WATCH")),
        "armor_bonus": 0,
        "burst_bonus": 0,
    },
}

RACE_OPERATORS: Dict[str, Dict[str, Any]] = {
    "HORALI": {
        "label": "⛰️ Horali (Tatry)",
        "terrain_affinity": "ALPINE_GRANITE",
        "high_ground_cover": 1,
        "compress_radius_1": False,
        "mirror_on_odd_turn": False,
        "phase_shift_per_turn": 0,
        "alliance_truce_bonus": 0,
        "cd_mult": 1.0,
        "vats_floor_bonus": 0.02,
    },
    "PODOLANCI": {
        "label": "🌊 Podolanci (Dunaj & Váh)",
        "terrain_affinity": "WET_MUD_VALLEY",
        "high_ground_cover": 0,
        "compress_radius_1": True,
        "mirror_on_odd_turn": False,
        "phase_shift_per_turn": 0,
        "alliance_truce_bonus": 8,
        "cd_mult": 0.95,
        "vats_floor_bonus": 0.04,
    },
    "BRALNI": {
        "label": "🏰 Bralní Strážcovia (Pevnosti)",
        "terrain_affinity": "STONE_ROAD",
        "high_ground_cover": 1,
        "compress_radius_1": False,
        "mirror_on_odd_turn": False,
        "phase_shift_per_turn": 0,
        "alliance_truce_bonus": 4,
        "cd_mult": 1.0,
        "vats_floor_bonus": 0.05,
    },
    "VILI_MAGOVIA": {
        "label": "🧚 Víli Mágovia (Les Víl)",
        "terrain_affinity": "MAGIC_FAIRY_WOODS",
        "high_ground_cover": 0,
        "compress_radius_1": False,
        "mirror_on_odd_turn": True,
        "phase_shift_per_turn": 1,
        "alliance_truce_bonus": 5,
        "cd_mult": 0.85,
        "vats_floor_bonus": 0.06,
    },
}

GUARDIAN_DOCTRINES: Dict[str, Dict[str, Any]] = {
    "INTERPOSE": {
        "label": "🛡️ Zachytenie (Midpoint Interpose)",
        "max_step": 1,
        "description": "Strážca vstúpi 1 hex do polovičného stredu medzi Hrdinom a Hrozbou.",
    },
    "PHALANX_LOCK": {
        "label": "🪨 Uzamknutá Falanga (ΔS=0 Lock)",
        "max_step": 0,
        "description": "Pevne drží D6 vrcholy formácie; neplatný posun je odmietnutý (ΔS=0).",
    },
    "CORRIDOR_PEEL": {
        "label": "🏳️ Krytý Ústup (City Corridor Peel)",
        "max_step": 1,
        "description": "Natočí štítovú os smerom k spriatelenej ceste najbližšieho mesta SR.",
    },
}


def rotate_d6(dq: int, dr: int, steps: int = 1) -> HexCoord:
    """Apply k * 60-degree counter-clockwise axial rotation R_1(dq, dr) = (-dr, dq + dr)."""
    q, r = int(dq), int(dr)
    for _ in range(int(steps) % 6):
        q, r = -r, q + r
    return (q, r)


def reflect_d6(dq: int, dr: int) -> HexCoord:
    """Apply axial mirror reflection M(dq, dr) = (dr, dq) across main diagonal."""
    return (int(dr), int(dq))


def quantize_heading_d6(dq: int, dr: int) -> int:
    """Quantize a non-zero axial vector onto discrete D6 heading h in {0..5}."""
    if dq == 0 and dr == 0:
        return 0
    best_h = 0
    best_dot = -10**9
    wx = 1.5 * dq
    wz = math.sqrt(3.0) * (dr + 0.5 * dq)
    for idx, (ndq, ndr) in enumerate(NEIGHBOR_DIRS):
        nx = 1.5 * ndq
        nz = math.sqrt(3.0) * (ndr + 0.5 * ndq)
        dot = wx * nx + wz * nz
        if dot > best_dot:
            best_dot = dot
            best_h = idx
    return best_h


def _compress_to_radius_1(dq: int, dr: int) -> HexCoord:
    if dq == 0 and dr == 0:
        return (0, 0)
    if hex_distance(0, 0, dq, dr) <= 1:
        return (dq, dr)
    h = quantize_heading_d6(dq, dr)
    return NEIGHBOR_DIRS[h]


def evaluate_guardian_formation(
    *,
    class_id: str = "GUARD",
    race_id: str = "HORALI",
    doctrine_id: str = "INTERPOSE",
    vip_q: int = 0,
    vip_r: int = 0,
    threat_q: int = 2,
    threat_r: int = -1,
    turn_index: int = 1,
    uma_utilization: float = 0.34,
    blocked_hexes: Optional[Iterable[HexCoord]] = None,
    hero_hp: int = VITAL_MAX_HP,
) -> Dict[str, Any]:
    """
    Compose class D6 formation, race operator, and guardian doctrine into concrete
    passable axial hex positions with explicit Delta S = 0 obstacle invariance.
    """
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA={uma_utilization:.3f} exceeds safe ceiling < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_FORMATION_UMA",
        )
    if hero_hp < 0 or hero_hp > VITAL_MAX_HP:
        raise ContractViolation(
            f"HP={hero_hp} violates VITAL_MAX_HP={VITAL_MAX_HP}",
            violation_code="ERR_FORMATION_HP",
        )
    if class_id not in CLASS_FORMATIONS:
        raise ContractViolation(f"Unknown class '{class_id}'", violation_code="ERR_FORMATION_CLASS")
    if race_id not in RACE_OPERATORS:
        raise ContractViolation(f"Unknown race '{race_id}'", violation_code="ERR_FORMATION_RACE")
    if doctrine_id not in GUARDIAN_DOCTRINES:
        raise ContractViolation(f"Unknown doctrine '{doctrine_id}'", violation_code="ERR_FORMATION_DOCTRINE")

    c_spec = CLASS_FORMATIONS[class_id]
    r_spec = RACE_OPERATORS[race_id]
    d_spec = GUARDIAN_DOCTRINES[doctrine_id]
    blocked: Set[HexCoord] = set(blocked_hexes or ())

    base_heading = quantize_heading_d6(threat_q - vip_q, threat_r - vip_r)
    if doctrine_id == "CORRIDOR_PEEL":
        heading = (base_heading + 3) % 6  # Orient shield wall along rear peel corridor
    else:
        heading = (base_heading + int(r_spec["phase_shift_per_turn"]) * (turn_index % 2)) % 6

    resolved_slots: List[Dict[str, Any]] = []
    used_coords: Set[HexCoord] = set()
    fallbacks_applied = 0

    for raw_dq, raw_dr, role in c_spec["slots"]:
        dq, dr = int(raw_dq), int(raw_dr)
        if r_spec["compress_radius_1"]:
            dq, dr = _compress_to_radius_1(dq, dr)
        if r_spec["mirror_on_odd_turn"] and (turn_index % 2 == 1):
            dq, dr = reflect_d6(dq, dr)

        rq, rr = rotate_d6(dq, dr, heading)
        cand = (vip_q + rq, vip_r + rr)

        status = "EXACT"
        if cand in blocked or (cand in used_coords and role != "VIP"):
            # Chirality reflection fallback first, then tangential neighbor scan, else ΔS = 0 anchor
            mq, mr = reflect_d6(rq, rr)
            mirror_cand = (vip_q + mq, vip_r + mr)
            if mirror_cand not in blocked and mirror_cand not in used_coords:
                cand = mirror_cand
                status = "MIRROR_FALLBACK"
                fallbacks_applied += 1
            else:
                placed = False
                if doctrine_id != "PHALANX_LOCK":
                    for ndq, ndr in NEIGHBOR_DIRS:
                        alt = (cand[0] + ndq, cand[1] + ndr)
                        if alt not in blocked and alt not in used_coords:
                            cand = alt
                            status = "TANGENT_FALLBACK"
                            fallbacks_applied += 1
                            placed = True
                            break
                if not placed:
                    cand = (vip_q, vip_r)
                    status = "HOLD_DELTA_S_ZERO"
                    fallbacks_applied += 1

        used_coords.add(cand)
        resolved_slots.append(
            {
                "role": role,
                "q": cand[0],
                "r": cand[1],
                "offset_dq": rq,
                "offset_dr": rr,
                "resolution": status,
                "ring_radius": hex_distance(vip_q, vip_r, cand[0], cand[1]),
            }
        )

    # Midpoint Interception Vector for Guardian Doctrine
    mid_q = round((vip_q + threat_q) * 0.5)
    mid_r = round((vip_r + threat_r) * 0.5)
    if (mid_q, mid_r) in blocked:
        mid_q, mid_r = vip_q, vip_r

    guardian_cover = c_spec["armor_bonus"] + r_spec["high_ground_cover"]
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "uma_utilization": round(uma_utilization, 4),
        "class_id": class_id,
        "class_label": c_spec["label"],
        "race_id": race_id,
        "race_label": r_spec["label"],
        "doctrine_id": doctrine_id,
        "doctrine_label": d_spec["label"],
        "heading_d6": heading,
        "turn_index": int(turn_index),
        "intercept_midpoint": {"q": mid_q, "r": mid_r, "blocked": (vip_q == mid_q and vip_r == mid_r and (round((vip_q + threat_q) * 0.5), round((vip_r + threat_r) * 0.5)) in blocked)},
        "slots": resolved_slots,
        "modifiers": {
            "guardian_cover": guardian_cover,
            "burst_bonus": c_spec["burst_bonus"],
            "cd_mult": r_spec["cd_mult"],
            "alliance_truce_bonus": r_spec["alliance_truce_bonus"],
            "vats_floor_bonus": r_spec["vats_floor_bonus"],
        },
        "fallbacks_applied": fallbacks_applied,
        "codes": {
            "class_idx": CLASS_IDS.index(class_id),
            "race_idx": RACE_IDS.index(race_id),
            "doctrine_idx": DOCTRINE_IDS.index(doctrine_id),
        },
    }
