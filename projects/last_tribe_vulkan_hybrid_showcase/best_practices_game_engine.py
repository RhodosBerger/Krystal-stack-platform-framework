#!/usr/bin/env python3
"""
KRYSTAL STACK // BEST-PRACTICES SOVEREIGN GAME ENGINE
=======================================================
A rule-grounded tactical strategy game built directly on Krystal Stack's
Philosophy of Best Practices:
  - Formal 8-tuple state machine (S, A, T, I, O, E, H, W)
  - Render(S) != S: Server kernel holds state authority; UI only proposes actions.
  - Constitutional invariants: VITAL_MAX_HP == 6, UMA < 0.78, Delta S == 0 on invalid action.
  - Epistemic discipline: Proposer != Evaluator, CDT probes, conflict preservation
    (no convex averaging of contradictions), and safe directory indexing of templates.
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.experimental_theory_aggregator import (
    aggregate_experimental_theories,
)

SHOWCASE_ROOT: Path = Path(__file__).resolve().parent
ALLOWLISTED_TEMPLATE_DIRS: Tuple[str, ...] = ("configs", "storage")
MAX_ENERGY: int = 6

PLANNED_AREAS: List[Dict[str, Any]] = [
    {
        "area_id": "REGION_TATRY_DUNAJ",
        "index": 0,
        "name": "1. Tatry & Dunaj — Brána Pôvodu",
        "sector": 1,
        "law_focus": "P4 Epistemic Type Safety & Provenance",
        "boss": {
            "id": "TRAP_PREMATURE_PROMOTION",
            "name": "Falošná Istota (Premature Promotion)",
            "max_hp": VITAL_MAX_HP,
            "broken_rule": "EXPLORE nesmie povýšiť hypotézu na fakt bez nezávislého testu.",
            "weakness_card": "CDT_MINIMAL_PROBE",
            "falsifier": "Náhodný nástrel bez lokálneho merania má Brier >= 0.35.",
        },
        "recommended_practice": "CDT_MINIMAL_PROBE",
        "uma_base": 0.24,
    },
    {
        "area_id": "REGION_VALLEY_DUNES",
        "index": 1,
        "name": "2. Dúny & Považie — Termálna Zbernica",
        "sector": 2,
        "law_focus": "P3 Chronometric Shadow Multiplexing (UMA < 0.78)",
        "boss": {
            "id": "TRAP_UMA_THRASHING",
            "name": "Záplava Zbernice (UMA Spike 0.84)",
            "max_hp": VITAL_MAX_HP,
            "broken_rule": "Nechaotické plánovanie vyžaduje fázový tieň: UMA < 0.78.",
            "weakness_card": "INERTIAL_DWELL_12F",
            "falsifier": "Alokácia počas scanoutu zdvihne UMA nad prah 0.78.",
        },
        "recommended_practice": "INERTIAL_DWELL_12F",
        "uma_base": 0.44,
    },
    {
        "area_id": "REGION_FAIRY_PEAKS",
        "index": 2,
        "name": "3. Vílie Štíty — Labyrint Rozporov",
        "sector": 3,
        "law_focus": "P6 Homotopic Conflict Preservation",
        "boss": {
            "id": "TRAP_CONSENSUS_AVERAGE",
            "name": "Ilúzia Konsenzu (Conflict Averaging)",
            "max_hp": VITAL_MAX_HP,
            "broken_rule": "Protirečivé zdroje sa nesmú priemerovať do falošného kompromisu.",
            "weakness_card": "CONFLICT_FORK_PRESERVE",
            "falsifier": "Rozptyl medzi cyklami presahuje Δ >= 0.15 pod ADVERSARIAL_STRESS.",
        },
        "recommended_practice": "CONFLICT_FORK_PRESERVE",
        "uma_base": 0.41,
    },
    {
        "area_id": "REGION_PODOLIA_FULL",
        "index": 3,
        "name": "4. Podolia Citadela — Audit Invariantov",
        "sector": 4,
        "law_focus": "P7/P10 Independent Verifier & ΔS=0 Rollback",
        "boss": {
            "id": "TRAP_SILENT_MUTATION",
            "name": "Tichá Mutácia (Proposer == Evaluator)",
            "max_hp": VITAL_MAX_HP,
            "broken_rule": "Navrhovateľ nesmie certifikovať vlastný kód; neplatná akcia => ΔS = 0.",
            "weakness_card": "INDEPENDENT_AUDIT_GATE",
            "falsifier": "Zlyhanie ContractViolation alebo mutácia stavu po zamietnutom príjme.",
        },
        "recommended_practice": "INDEPENDENT_AUDIT_GATE",
        "uma_base": 0.36,
    },
]

BEST_PRACTICE_CARDS: Dict[str, Dict[str, Any]] = {
    "CDT_MINIMAL_PROBE": {
        "card_id": "CDT_MINIMAL_PROBE",
        "name": "CDT Sonda",
        "cat": "VERIFIKÁCIA",
        "cost_mana": 1,
        "atk": 2,
        "def_hp": 3,
        "rarity": "RARE",
        "principle": "Cheapest Discriminating Test (Velocity Loop §5)",
        "desc": "Vyradí falošnú hypotézu s min. nákladmi (-2 Boss HP, -0.05 UMA).",
        "base_dmg": 2,
        "heal": 0,
        "uma_delta": -0.05,
        "brier_gain": -0.06,
        "score_gain": 25,
    },
    "INERTIAL_DWELL_12F": {
        "card_id": "INERTIAL_DWELL_12F",
        "name": "12F Hysteréza",
        "cat": "TIEŇ UMA",
        "cost_mana": 2,
        "atk": 2,
        "def_hp": 5,
        "rarity": "EPIC",
        "principle": "Chronometric Shadow & 12-Frame Dwell (P3 + P8)",
        "desc": "Stiahne záťaž UMA (-0.14), lieči +2 HP (max 6) a udrie v tieni.",
        "base_dmg": 2,
        "heal": 2,
        "uma_delta": -0.14,
        "brier_gain": -0.04,
        "score_gain": 30,
    },
    "CONFLICT_FORK_PRESERVE": {
        "card_id": "CONFLICT_FORK_PRESERVE",
        "name": "Vidlica Rozporu",
        "cat": "EPISTEMIKA",
        "cost_mana": 2,
        "atk": 3,
        "def_hp": 4,
        "rarity": "EPIC",
        "principle": "Homotopic Conflict Preservation (P6)",
        "desc": "Izoluje spor α ⊥ β bez falšovania priemerom (-3 Boss HP, +1 konflikt).",
        "base_dmg": 3,
        "heal": 0,
        "uma_delta": 0.04,
        "brier_gain": -0.07,
        "score_gain": 35,
    },
    "PROVENANCE_QUARANTINE": {
        "card_id": "PROVENANCE_QUARANTINE",
        "name": "ArtifactGate",
        "cat": "KARANTÉNA",
        "cost_mana": 1,
        "atk": 1,
        "def_hp": 6,
        "rarity": "COMMON",
        "principle": "ArtifactGate Contract & Full-Frame Provenance (P9)",
        "desc": "Overí receipt; zamietnutý vstup vráti ΔS=0 a pridá štít (+1 HP).",
        "base_dmg": 1,
        "heal": 1,
        "uma_delta": -0.04,
        "brier_gain": -0.05,
        "score_gain": 20,
    },
    "INDEPENDENT_AUDIT_GATE": {
        "card_id": "INDEPENDENT_AUDIT_GATE",
        "name": "Nezávislý Audit",
        "cat": "AUTORITA",
        "cost_mana": 3,
        "atk": 4,
        "def_hp": 4,
        "rarity": "LEGENDARY",
        "principle": "Separation of Concerns (proposer != evaluator)",
        "desc": "Formálny verifier zásah (-4 Boss HP); povýši oblasť na VERIFIED_WITH_SCOPE.",
        "base_dmg": 4,
        "heal": 1,
        "uma_delta": 0.06,
        "brier_gain": -0.08,
        "score_gain": 50,
    },
    "D6_REVERSIBLE_ROLLBACK": {
        "card_id": "D6_REVERSIBLE_ROLLBACK",
        "name": "Rollback ΔS=0",
        "cat": "OBNOVA",
        "cost_mana": 1,
        "atk": 1,
        "def_hp": 6,
        "rarity": "RARE",
        "principle": "Noether-Krystal Survival & Reversibility (P10)",
        "desc": "Obnoví stav zo zálohy (+2 HP max 6, -0.08 UMA) bez straty histórie.",
        "base_dmg": 1,
        "heal": 2,
        "uma_delta": -0.08,
        "brier_gain": -0.03,
        "score_gain": 22,
    },
}

ANTI_PATTERN_TRAPS: Dict[str, Dict[str, Any]] = {
    "HACK_SILENT_FIX": {
        "trap_id": "HACK_SILENT_FIX",
        "name": "Tichá Oprava & Ignoruj Chybu",
        "temptation": "Preskočí audit a ticho prepíše chybový stav bez receiptu.",
        "violated_rule": "K3: Zákaz tichých opráv (ArtifactGate -> Quarantine)",
        "hp_penalty": 2,
        "uma_spike": 0.16,
        "brier_penalty": 0.14,
    },
    "HACK_BLIND_AVERAGE": {
        "trap_id": "HACK_BLIND_AVERAGE",
        "name": "Falošný Priemer Konsenzu",
        "temptation": "Vyhladí protirečivé testy do jedného pekného čísla 80%.",
        "violated_rule": "P6: Zákaz spriemerovania rozporov (Homotopic Conflict Preservation)",
        "hp_penalty": 1,
        "uma_spike": 0.11,
        "brier_penalty": 0.18,
    },
    "HACK_SELF_CERTIFY": {
        "trap_id": "HACK_SELF_CERTIFY",
        "name": "Samocertifikácia (Proposer == Verifier)",
        "temptation": "Model vyhlási vlastný výstup za APPROVED_FACT bez testu.",
        "violated_rule": "Meta-Pravidlo: EXPLORE generuje — VERIFY posudzuje",
        "hp_penalty": 2,
        "uma_spike": 0.14,
        "brier_penalty": 0.20,
    },
}

TRAJECTORY_MODES: Dict[str, Dict[str, Any]] = {
    "SAFE_AUDIT_PATH": {
        "trajectory_id": "SAFE_AUDIT_PATH",
        "label": "Trajektória A: Prísny Audit & Kontraktová Brána",
        "strategy": "Minimalizuje Brier skóre, chráni VITAL_MAX_HP == 6 cez ArtifactGate a CDT sondy.",
        "area_order": [
            "REGION_TATRY_DUNAJ",
            "REGION_VALLEY_DUNES",
            "REGION_FAIRY_PEAKS",
            "REGION_PODOLIA_FULL",
        ],
        "expected_uma_peak": 0.46,
        "risk_profile": "LOW",
    },
    "SHADOW_UMA_PATH": {
        "trajectory_id": "SHADOW_UMA_PATH",
        "label": "Trajektória B: Tieňový Priebeh UMA & 12F Hysteréza",
        "strategy": "Uprednostňuje fázové uvoľnenie UMA pod 0.50 pred každým finálnym úderom.",
        "area_order": [
            "REGION_VALLEY_DUNES",
            "REGION_TATRY_DUNAJ",
            "REGION_FAIRY_PEAKS",
            "REGION_PODOLIA_FULL",
        ],
        "expected_uma_peak": 0.39,
        "risk_profile": "BALANCED",
    },
    "CONFLICT_FRONTIER_PATH": {
        "trajectory_id": "CONFLICT_FRONTIER_PATH",
        "label": "Trajektória C: Priamy Lov Rozporov (High-Signal Exploration)",
        "strategy": "Vstupuje priamo do Labyrintu Rozporov pre maximálnu informačnú hodnotu (EVOI).",
        "area_order": [
            "REGION_FAIRY_PEAKS",
            "REGION_TATRY_DUNAJ",
            "REGION_VALLEY_DUNES",
            "REGION_PODOLIA_FULL",
        ],
        "expected_uma_peak": 0.58,
        "risk_profile": "HIGH_SIGNAL",
    },
}


def list_synthesized_template_directory() -> List[Dict[str, Any]]:
    """
    Safely index allowlisted directories (`configs/`, `storage/`) plus active
    experimental template specs without allowing path traversal.
    """
    entries: List[Dict[str, Any]] = []
    for rel_dir in ALLOWLISTED_TEMPLATE_DIRS:
        base_dir = (SHOWCASE_ROOT / rel_dir).resolve()
        if not base_dir.is_dir() or SHOWCASE_ROOT.resolve() not in base_dir.parents:
            continue
        for item in sorted(base_dir.iterdir(), key=lambda p: p.name):
            resolved = item.resolve()
            if base_dir not in resolved.parents or not resolved.is_file():
                continue
            entries.append(
                {
                    "relative_path": f"{rel_dir}/{item.name}",
                    "kind": item.suffix.lstrip(".") or "bin",
                    "size_bytes": item.stat().st_size,
                    "access": "READ_ONLY_VERIFIED",
                }
            )
    return entries


def _area_by_id(area_id: str) -> Dict[str, Any]:
    for area in PLANNED_AREAS:
        if area["area_id"] == area_id:
            return area
    raise ContractViolation(f"Unknown planned area '{area_id}'", violation_code="ERR_BP_UNKNOWN_AREA")


def create_initial_game_state(
    *,
    trajectory_id: str = "SAFE_AUDIT_PATH",
    uma_utilization: float = 0.28,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Initialize an authoritative (S, A, T, I, O, E, H, W) game session."""
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA={uma_utilization:.3f} breaches ceiling < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_BP_INIT_UMA",
        )
    if trajectory_id not in TRAJECTORY_MODES:
        raise ContractViolation(f"Unknown trajectory '{trajectory_id}'", violation_code="ERR_BP_TRAJ")

    traj = TRAJECTORY_MODES[trajectory_id]
    first_area_id = traj["area_order"][0]
    first_area = _area_by_id(first_area_id)
    agg = aggregate_experimental_theories(uma_utilization=uma_utilization, seed=seed)

    areas_status = []
    for a_id in traj["area_order"]:
        ar = _area_by_id(a_id)
        areas_status.append(
            {
                "area_id": ar["area_id"],
                "name": ar["name"],
                "sector": ar["sector"],
                "law_focus": ar["law_focus"],
                "boss_name": ar["boss"]["name"],
                "boss_hp": ar["boss"]["max_hp"],
                "boss_max_hp": ar["boss"]["max_hp"],
                "weakness_card": ar["recommended_practice"],
                "verdict": "UNVERIFIED",
            }
        )

    state = {
        "game_title": "KRYSTAL: Kódex Lepších Praktík",
        "turn": 1,
        "hero_hp": VITAL_MAX_HP,
        "vital_max_hp": VITAL_MAX_HP,
        "energy": 4,
        "max_energy": MAX_ENERGY,
        "uma_utilization": round(uma_utilization, 4),
        "uma_ceiling": UMA_SATURATION_THRESHOLD,
        "brier_score": 0.24,
        "best_practice_score": 0,
        "anti_pattern_penalties": 0,
        "preserved_conflicts": len(agg["conflicts"]),
        "trajectory_id": trajectory_id,
        "active_area_idx": 0,
        "active_area_id": first_area["area_id"],
        "areas": areas_status,
        "last_receipt": {
            "claim": f"Session started on {traj['label']}",
            "evidence": "LOCAL-MEASURED",
            "authority": "KRYSTAL_KERNEL_GAME_AUTHORITY",
            "invariant": f"VITAL_MAX_HP=={VITAL_MAX_HP} && UMA<{UMA_SATURATION_THRESHOLD}",
            "falsifier": "UMA>=0.78 or hero_hp>6 or self-certification",
            "verdict": "SUPPORTED_WITH_SCOPE",
        },
        "history": [],
        "victory": False,
        "game_over": False,
    }
    return {
        "status": "OK",
        "state": state,
        "cards": list(BEST_PRACTICE_CARDS.values()),
        "traps": list(ANTI_PATTERN_TRAPS.values()),
        "trajectories": list(TRAJECTORY_MODES.values()),
        "directory_catalog": list_synthesized_template_directory(),
        "theory_summary": {
            "total_trials": agg["total_trials"],
            "conflicts": agg["conflicts"],
            "emergent_patterns": agg["emergent_patterns"],
        },
    }


def _recompute_verdicts(state: Dict[str, Any]) -> None:
    all_cleared = all(a["boss_hp"] <= 0 for a in state["areas"])
    state["victory"] = all_cleared and state["hero_hp"] > 0
    state["game_over"] = state["hero_hp"] <= 0


def step_best_practices_game(
    state: Dict[str, Any],
    *,
    action: str,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute one validated state transition S_t -> S_{t+1}.
    Invalid transitions raise ContractViolation (meaning callers enforce Delta S == 0).
    """
    payload = payload or {}
    cur_hp = int(state.get("hero_hp", VITAL_MAX_HP))
    cur_uma = float(state.get("uma_utilization", 0.30))
    if cur_hp < 0 or cur_hp > VITAL_MAX_HP:
        raise ContractViolation("Authoritative hero_hp corrupted (> VITAL_MAX_HP)", violation_code="ERR_BP_HP_BOUND")
    if cur_uma < 0.0 or cur_uma >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation("UMA already saturated; rollback required", violation_code="ERR_BP_UMA_LOCK")

    next_state = json.loads(json.dumps(state))
    if next_state.get("game_over") and action != "reset":
        raise ContractViolation("Session terminated; call reset", violation_code="ERR_BP_GAME_OVER")

    active_idx = int(next_state["active_area_idx"])
    active_area = next_state["areas"][active_idx]
    area_spec = _area_by_id(active_area["area_id"])

    if action in ("reset", "select_trajectory"):
        tid = str(payload.get("trajectory_id", next_state.get("trajectory_id", "SAFE_AUDIT_PATH")))
        return create_initial_game_state(trajectory_id=tid, uma_utilization=0.28)

    if action == "move_area":
        target_idx = int(payload.get("area_idx", active_idx))
        if target_idx < 0 or target_idx >= len(next_state["areas"]):
            raise ContractViolation("Area index out of trajectory bounds", violation_code="ERR_BP_AREA_OOB")
        if target_idx > active_idx and active_area["boss_hp"] > 0:
            raise ContractViolation(
                f"Cannot advance past '{active_area['name']}' while '{active_area['boss_name']}' remains unresolved",
                violation_code="ERR_BP_AREA_GATE",
            )
        next_state["active_area_idx"] = target_idx
        next_state["active_area_id"] = next_state["areas"][target_idx]["area_id"]
        next_state["turn"] += 1
        next_state["energy"] = MAX_ENERGY
        next_state["last_receipt"] = {
            "claim": f"Entered planned area {next_state['areas'][target_idx]['name']}",
            "evidence": "DERIVED",
            "authority": "TRAJECTORY_SECTOR_GATE",
            "invariant": "Previous sector boss cleared => transition valid",
            "falsifier": "Unresolved boss blocks forward hop (Delta S = 0)",
            "verdict": "SUPPORTED_WITH_SCOPE",
        }
        next_state["history"].append(next_state["last_receipt"])
        return {"status": "OK", "state": next_state}

    if action == "play_card":
        card_id = str(payload.get("card_id", ""))
        if card_id not in BEST_PRACTICE_CARDS:
            raise ContractViolation(f"Unknown practice card '{card_id}'", violation_code="ERR_BP_CARD")
        card = BEST_PRACTICE_CARDS[card_id]
        cost = int(card["cost_mana"])
        if int(next_state["energy"]) < cost:
            raise ContractViolation(
                f"Insufficient energy ({next_state['energy']} < {cost}); advance turn or recover",
                violation_code="ERR_BP_LOW_ENERGY",
            )

        projected_uma = round(max(0.10, min(0.99, float(next_state["uma_utilization"]) + float(card["uma_delta"]))), 4)
        if projected_uma >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"Card '{card_id}' would push UMA to {projected_uma:.2f} >= {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
                violation_code="ERR_BP_UMA_GUARD",
            )

        is_resonance = card_id == area_spec["recommended_practice"]
        dmg = int(card["base_dmg"]) + (1 if is_resonance else 0)
        active_area["boss_hp"] = max(0, int(active_area["boss_hp"]) - dmg)
        next_state["energy"] = int(next_state["energy"]) - cost
        next_state["uma_utilization"] = projected_uma
        next_state["hero_hp"] = min(VITAL_MAX_HP, int(next_state["hero_hp"]) + int(card["heal"]))
        next_state["brier_score"] = round(max(0.02, float(next_state["brier_score"]) + float(card["brier_gain"])), 4)
        bonus = 15 if is_resonance else 0
        next_state["best_practice_score"] += int(card["score_gain"]) + bonus
        if card_id == "CONFLICT_FORK_PRESERVE":
            next_state["preserved_conflicts"] += 1

        if active_area["boss_hp"] == 0:
            active_area["verdict"] = "VERIFIED_WITH_SCOPE"
            next_state["energy"] = MAX_ENERGY

        # Enemy counter-signal if boss still stands
        counter_dmg = 0
        if active_area["boss_hp"] > 0 and card_id not in ("PROVENANCE_QUARANTINE", "D6_REVERSIBLE_ROLLBACK"):
            counter_dmg = 1
            next_state["hero_hp"] = max(0, int(next_state["hero_hp"]) - counter_dmg)

        next_state["turn"] += 1
        if next_state["energy"] == 0:
            next_state["energy"] = min(MAX_ENERGY, 4)

        next_state["last_receipt"] = {
            "claim": f"Applied {card['name']} ({card['principle']}) against {active_area['boss_name']}",
            "evidence": "LOCAL-MEASURED",
            "authority": "INDEPENDENT_RULES_EVALUATOR",
            "invariant": f"HP={next_state['hero_hp']}/{VITAL_MAX_HP}, UMA={next_state['uma_utilization']:.2f}<0.78",
            "falsifier": area_spec["boss"]["falsifier"],
            "verdict": "VERIFIED_WITH_SCOPE" if active_area["boss_hp"] == 0 else "SUPPORTED_WITH_SCOPE",
            "dmg_dealt": dmg,
            "resonance_hit": is_resonance,
            "counter_dmg": counter_dmg,
        }
        next_state["history"] = (next_state["history"] + [next_state["last_receipt"]])[-8:]
        _recompute_verdicts(next_state)
        return {"status": "OK", "state": next_state}

    if action == "trigger_antipattern":
        trap_id = str(payload.get("trap_id", ""))
        if trap_id not in ANTI_PATTERN_TRAPS:
            raise ContractViolation(f"Unknown anti-pattern '{trap_id}'", violation_code="ERR_BP_TRAP")
        trap = ANTI_PATTERN_TRAPS[trap_id]

        # Anti-pattern harms systemic integrity and spikes UMA (capped just under crash threshold unless stacked)
        next_state["hero_hp"] = max(0, int(next_state["hero_hp"]) - int(trap["hp_penalty"]))
        next_state["uma_utilization"] = round(
            min(UMA_SATURATION_THRESHOLD - 0.02, float(next_state["uma_utilization"]) + float(trap["uma_spike"])), 4
        )
        next_state["brier_score"] = round(min(0.95, float(next_state["brier_score"]) + float(trap["brier_penalty"])), 4)
        next_state["anti_pattern_penalties"] += 1
        next_state["best_practice_score"] = max(0, int(next_state["best_practice_score"]) - 20)
        next_state["turn"] += 1
        next_state["last_receipt"] = {
            "claim": f"ANTI-PATTERN TRIGGERED: {trap['name']}",
            "evidence": "FALSIFIED",
            "authority": "EPISTEMIC_CONSTITUTION_GUARD",
            "invariant": trap["violated_rule"],
            "falsifier": f"Brier degraded to {next_state['brier_score']:.3f}; HP -{trap['hp_penalty']}",
            "verdict": "FALSIFIED",
        }
        next_state["history"] = (next_state["history"] + [next_state["last_receipt"]])[-8:]
        _recompute_verdicts(next_state)
        return {"status": "OK", "state": next_state}

    if action == "recover_turn":
        next_state["energy"] = MAX_ENERGY
        next_state["uma_utilization"] = round(max(0.18, float(next_state["uma_utilization"]) - 0.09), 4)
        next_state["turn"] += 1
        next_state["last_receipt"] = {
            "claim": "Shadow phase rest: recharged energy and drained UMA bus",
            "evidence": "LOCAL-MEASURED",
            "authority": "KRYSTAL_THERMAL_PACER",
            "invariant": f"UMA={next_state['uma_utilization']:.2f} < 0.78",
            "falsifier": "Energy exceeds MAX_ENERGY or UMA rises during rest",
            "verdict": "SUPPORTED_WITH_SCOPE",
        }
        next_state["history"] = (next_state["history"] + [next_state["last_receipt"]])[-8:]
        return {"status": "OK", "state": next_state}

    raise ContractViolation(f"Unsupported game action '{action}'", violation_code="ERR_BP_ACTION")
