#!/usr/bin/env python3
"""
KRYSTAL STACK // BEST-PRACTICES SOVEREIGN GAME ENGINE
=======================================================
A rule-grounded tactical strategy game built directly on Krystal Stack's
Philosophy of Best Practices:
  - Formal 8-tuple state machine (S, A, T, I, O, E, H, W)
  - Render(S) != S: Server kernel holds state authority; UI only proposes actions.
  - Constitutional invariants: VITAL_MAX_HP == 6, UMA < 0.78, Delta S == 0 on invalid action.
  - Epistemic discipline: Proposer != Evaluator, CDT conflict duels, reversible Undo stack,
    interactive read-only directory template loaders, and persistent run telemetry.
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.action_knowledge_model import ActionKnowledgeBase
from projects.last_tribe_vulkan_hybrid_showcase.experimental_theory_aggregator import (
    aggregate_experimental_theories,
    evaluate_template_cycle,
)
from projects.last_tribe_vulkan_hybrid_showcase.purposeful_artifact_forge import list_forged_artifacts
from projects.last_tribe_vulkan_hybrid_showcase.purposeful_scenario_synthesizer import (
    evaluate_artifact_synergy,
    resolve_tactical_encounter_choice,
    synthesize_tactical_encounter,
)

SHOWCASE_ROOT: Path = Path(__file__).resolve().parent
ALLOWLISTED_TEMPLATE_DIRS: Tuple[str, ...] = ("configs", "storage")
DEFAULT_RUNS_LOG: Path = SHOWCASE_ROOT / "storage" / "best_practices_runs.jsonl"
MAX_ENERGY: int = 6
HAND_SIZE: int = 4
MAX_UNDO_DEPTH: int = 12

BOSS_INTENT_CYCLE: Tuple[Dict[str, Any], ...] = (
    {
        "intent_id": "HEAVY_AUDIT_STRIKE",
        "label": "Útok na Integritu (-2 HP)",
        "counter_hint": "Blokuje ArtifactGate alebo Rollback ΔS=0",
        "hp_dmg": 2,
        "uma_delta": 0.03,
        "brier_delta": 0.0,
    },
    {
        "intent_id": "SPIKE_UMA",
        "label": "Výboj Zbernice (+0.15 UMA)",
        "counter_hint": "Tlmí 12F Hysteréza alebo Rollback ΔS=0",
        "hp_dmg": 1,
        "uma_delta": 0.15,
        "brier_delta": 0.0,
    },
    {
        "intent_id": "BLIND_AVERAGE_HAZE",
        "label": "Ilúzia Konsenzu (+0.06 Brier)",
        "counter_hint": "Neutralizuje Vidlica Rozporu alebo CDT Sonda",
        "hp_dmg": 1,
        "uma_delta": 0.04,
        "brier_delta": 0.06,
    },
)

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
        "desc": "Vyradí falošnú hypotézu (-2 Boss HP, -0.05 UMA, ruší zahmlievanie).",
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
        "desc": "Stiahne záťaž UMA (-0.14), lieči +2 HP (max 6) a tlmí SPIKE_UMA.",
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
        "desc": "Izoluje spor α ⊥ β bez falšovania priemerom (-3 Boss HP).",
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
        "desc": "Plný štít na tento ťah (0 dmg od bossa) +1 HP a -0.04 UMA.",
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
        "desc": "Formálny verifier zásah (-4 Boss HP, +1 HP); povýši oblasť.",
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
        "desc": "Blokuje úder bossa, obnoví +2 HP (max 6) a zníži UMA o -0.08.",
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


def _resolve_allowlisted_file(relative_path: str) -> Path:
    """Resolve and validate a relative path strictly inside ALLOWLISTED_TEMPLATE_DIRS."""
    clean = str(relative_path).replace("\\", "/").lstrip("/")
    if not clean or ".." in clean.split("/"):
        raise ContractViolation(f"Blocked unsafe relative path '{relative_path}'", violation_code="ERR_BP_PATH_TRAVERSAL")
    top_dir = clean.split("/", 1)[0]
    if top_dir not in ALLOWLISTED_TEMPLATE_DIRS:
        raise ContractViolation(f"Directory '{top_dir}' is outside allowlist", violation_code="ERR_BP_DIR_DENIED")
    base_dir = (SHOWCASE_ROOT / top_dir).resolve()
    target = (SHOWCASE_ROOT / clean).resolve()
    if base_dir not in target.parents or not target.is_file():
        raise ContractViolation(f"Template asset not found: '{clean}'", violation_code="ERR_BP_ASSET_MISSING")
    return target


def list_synthesized_template_directory() -> List[Dict[str, Any]]:
    """Safely index allowlisted directories (`configs/`, `storage/`) read-only."""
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


def read_allowlisted_template_modifier(relative_path: str) -> Dict[str, Any]:
    """Read a real file inside `configs/` or `storage/` and extract safe gameplay modifiers."""
    target = _resolve_allowlisted_file(relative_path)
    clean = str(relative_path).replace("\\", "/").lstrip("/")
    modifier: Dict[str, Any] = {
        "relative_path": clean,
        "size_bytes": target.stat().st_size,
        "preview": "",
        "uma_set": None,
        "brier_set": None,
        "energy_bonus": 0,
        "score_bonus": 10,
    }
    if clean.endswith("universal_hardware_presets.json"):
        data = json.loads(target.read_text(encoding="utf-8"))
        presets = data.get("presets", {})
        p_main = presets.get("PRESET_LAPTOP_8GB_WEBGL2", {})
        uma_cap = min(0.45, float(p_main.get("uma_budget_cap", 0.34)))
        modifier["uma_set"] = round(uma_cap * 0.65, 4)
        modifier["preview"] = f"Preset {p_main.get('label', 'WebGL2')} · UMA cap {p_main.get('uma_budget_cap')}"
    elif clean.endswith("acceleration_calibration_trace.jsonl"):
        lines = [ln.strip() for ln in target.read_text(encoding="utf-8").splitlines() if ln.strip()]
        last_rec = json.loads(lines[-1]) if lines else {}
        cal_brier = float(last_rec.get("kmttm_calibrated_brier", 0.165))
        cal_ece = float(last_rec.get("kmttm_calibrated_ece", 0.04))
        modifier["brier_set"] = round(max(0.05, min(0.35, cal_brier)), 4)
        modifier["preview"] = f"Step {last_rec.get('step', '?')} · Calibrated Brier={cal_brier:.4f}, ECE={cal_ece:.4f}"
    elif clean.endswith(".json"):
        raw = target.read_text(encoding="utf-8")[:240].replace("\n", " ")
        modifier["energy_bonus"] = 1
        modifier["preview"] = f"JSON manifest loaded ({len(raw)} chars)"
    else:
        modifier["energy_bonus"] = 1
        modifier["preview"] = f"Binary/trace asset verified ({target.stat().st_size} bytes)"
    return modifier


def list_recorded_runs(runs_file: Optional[Path] = None, limit: int = 6) -> List[Dict[str, Any]]:
    """Return latest recorded Best-Practices Game runs (most recent first)."""
    target = runs_file or DEFAULT_RUNS_LOG
    if not target.is_file():
        return []
    entries: List[Dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            entries.append(json.loads(raw))
        except ValueError:
            continue
    return list(reversed(entries[-max(1, limit) :]))


def _append_run_record(state: Dict[str, Any], runs_file: Optional[Path] = None) -> Dict[str, Any]:
    """Persist a verified session summary to storage/ and ActionKnowledgeBase."""
    target = runs_file or DEFAULT_RUNS_LOG
    target.parent.mkdir(parents=True, exist_ok=True)
    kb = ActionKnowledgeBase()
    kb_res = kb.record_action(
        action_type="BEST_PRACTICES_GAME_RUN",
        segment_target=str(state.get("active_area_id", "REGION_TATRY_DUNAJ")),
        uma_utilization=float(state["uma_utilization"]),
        vital_hp=int(state["hero_hp"]),
        mission_completed="COMPLETE_MOVE_AND_MORTAR" if state.get("victory") else None,
        state_delta={"best_practice_score": state["best_practice_score"], "brier": state["brier_score"]},
    )
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trajectory_id": state["trajectory_id"],
        "victory": bool(state.get("victory")),
        "turn": int(state["turn"]),
        "hero_hp": int(state["hero_hp"]),
        "brier_score": float(state["brier_score"]),
        "best_practice_score": int(state["best_practice_score"]),
        "anti_pattern_penalties": int(state["anti_pattern_penalties"]),
        "action_id": kb_res["action_id"],
    }
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def _area_by_id(area_id: str) -> Dict[str, Any]:
    for area in PLANNED_AREAS:
        if area["area_id"] == area_id:
            return area
    raise ContractViolation(f"Unknown planned area '{area_id}'", violation_code="ERR_BP_UNKNOWN_AREA")


def _push_undo_snapshot(state: Dict[str, Any]) -> None:
    """Capture reversible snapshot of S_t before mutating into S_{t+1}."""
    stack = list(state.get("undo_stack") or [])
    snap = copy.deepcopy({k: v for k, v in state.items() if k != "undo_stack"})
    stack.append(snap)
    state["undo_stack"] = stack[-MAX_UNDO_DEPTH:]


def _intent_for_turn(turn: int) -> Dict[str, Any]:
    return dict(BOSS_INTENT_CYCLE[(max(1, int(turn)) - 1) % len(BOSS_INTENT_CYCLE)])


def _recompute_verdicts(state: Dict[str, Any]) -> None:
    all_cleared = all(a["boss_hp"] <= 0 for a in state["areas"])
    state["victory"] = all_cleared and state["hero_hp"] > 0
    state["game_over"] = state["hero_hp"] <= 0


def create_initial_game_state(
    *,
    trajectory_id: str = "SAFE_AUDIT_PATH",
    uma_utilization: float = 0.28,
    seed: int = 2026,
    runs_file: Optional[Path] = None,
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
    first_area = _area_by_id(traj["area_order"][0])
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

    all_card_ids = list(BEST_PRACTICE_CARDS.keys())
    weak_card = first_area["recommended_practice"]
    hand_card_ids = [weak_card] + [cid for cid in all_card_ids if cid != weak_card][: HAND_SIZE - 1]
    deck_queue = [cid for cid in all_card_ids if cid not in hand_card_ids]

    conflicts_list = [
        {**c, "resolved": False} for c in agg.get("conflicts", [])
    ]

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
        "preserved_conflicts": len(conflicts_list),
        "conflicts": conflicts_list,
        "loaded_templates": [],
        "active_artifact": None,
        "active_synergy": evaluate_artifact_synergy(
            purpose_id=None, area_id=first_area["area_id"], uma_utilization=uma_utilization
        ),
        "active_encounter": {
            **synthesize_tactical_encounter(
                area_id=first_area["area_id"],
                turn=1,
                uma_utilization=uma_utilization,
                purpose_id=None,
            )["encounter"],
            "resolved": False,
        },
        "hand_card_ids": hand_card_ids,
        "deck_queue": deck_queue,
        "boss_intent": _intent_for_turn(1),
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
        "undo_stack": [],
        "run_saved": False,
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
        "saved_runs": list_recorded_runs(runs_file=runs_file),
        "artifacts": list_forged_artifacts(),
        "theory_summary": {
            "total_trials": agg["total_trials"],
            "conflicts": conflicts_list,
            "emergent_patterns": agg["emergent_patterns"],
        },
    }


def step_best_practices_game(
    state: Dict[str, Any],
    *,
    action: str,
    payload: Optional[Dict[str, Any]] = None,
    runs_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute one validated state transition S_t -> S_{t+1}.
    Invalid transitions raise ContractViolation (callers enforce Delta S == 0).
    """
    payload = payload or {}
    cur_hp = int(state.get("hero_hp", VITAL_MAX_HP))
    cur_uma = float(state.get("uma_utilization", 0.30))
    if cur_hp < 0 or cur_hp > VITAL_MAX_HP:
        raise ContractViolation("Authoritative hero_hp corrupted (> VITAL_MAX_HP)", violation_code="ERR_BP_HP_BOUND")
    if cur_uma < 0.0 or cur_uma >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation("UMA already saturated; rollback required", violation_code="ERR_BP_UMA_LOCK")

    if action in ("reset", "select_trajectory"):
        tid = str(payload.get("trajectory_id", state.get("trajectory_id", "SAFE_AUDIT_PATH")))
        return create_initial_game_state(trajectory_id=tid, uma_utilization=0.28, runs_file=runs_file)

    if action == "undo":
        stack = list(state.get("undo_stack") or [])
        if not stack:
            raise ContractViolation("Undo stack empty — cannot revert further", violation_code="ERR_BP_UNDO_EMPTY")
        restored = stack.pop()
        restored["undo_stack"] = stack
        restored["last_receipt"] = {
            "claim": f"Reverted 1 step to Turn {restored['turn']} (ΔS=0 Audit Rollback)",
            "evidence": "LOCAL-MEASURED",
            "authority": "KRYSTAL_UNDO_STACK_GUARD",
            "invariant": f"HP={restored['hero_hp']}/{VITAL_MAX_HP}, UMA={restored['uma_utilization']:.2f}",
            "falsifier": "Restored state breaks VITAL_MAX_HP==6 or UMA<0.78",
            "verdict": "SUPPORTED_WITH_SCOPE",
        }
        return {"status": "OK", "state": restored}

    next_state = copy.deepcopy(state)
    if next_state.get("game_over"):
        raise ContractViolation("Session terminated; call reset or undo", violation_code="ERR_BP_GAME_OVER")

    active_idx = int(next_state["active_area_idx"])
    active_area = next_state["areas"][active_idx]
    area_spec = _area_by_id(active_area["area_id"])

    if action == "save_run":
        entry = _append_run_record(next_state, runs_file=runs_file)
        next_state["run_saved"] = True
        next_state["last_receipt"] = {
            "claim": f"Run archived ({entry['action_id']}) — Score {entry['best_practice_score']}",
            "evidence": "LOCAL-MEASURED",
            "authority": "ACTION_KNOWLEDGE_BASE",
            "invariant": f"HP={entry['hero_hp']}/{VITAL_MAX_HP}, Brier={entry['brier_score']:.3f}",
            "falsifier": "Write outside allowlisted storage/ directory",
            "verdict": "VERIFIED_WITH_SCOPE" if next_state.get("victory") else "SUPPORTED_WITH_SCOPE",
        }
        return {"status": "OK", "state": next_state, "saved_runs": list_recorded_runs(runs_file=runs_file)}

    if action == "apply_directory_template":
        rel_path = str(payload.get("relative_path", ""))
        if rel_path in (next_state.get("loaded_templates") or []):
            raise ContractViolation(f"Template '{rel_path}' already applied this run", violation_code="ERR_BP_TPL_USED")
        mod = read_allowlisted_template_modifier(rel_path)
        _push_undo_snapshot(next_state)
        if mod["uma_set"] is not None:
            next_state["uma_utilization"] = mod["uma_set"]
        if mod["brier_set"] is not None:
            next_state["brier_score"] = min(float(next_state["brier_score"]), float(mod["brier_set"]))
        next_state["energy"] = min(MAX_ENERGY, int(next_state["energy"]) + int(mod["energy_bonus"]))
        next_state["best_practice_score"] += int(mod["score_bonus"])
        next_state["loaded_templates"] = list(next_state.get("loaded_templates") or []) + [rel_path]
        next_state["last_receipt"] = {
            "claim": f"Loaded template '{rel_path}': {mod['preview']}",
            "evidence": "LOCAL-MEASURED",
            "authority": "ALLOWLISTED_DIRECTORY_GATE",
            "invariant": f"UMA={next_state['uma_utilization']:.2f}<0.78, Brier={next_state['brier_score']:.3f}",
            "falsifier": "Path traversal outside configs/ or storage/",
            "verdict": "SUPPORTED_WITH_SCOPE",
        }
        next_state["history"] = (next_state["history"] + [next_state["last_receipt"]])[-8:]
        return {"status": "OK", "state": next_state, "applied_modifier": mod}

    if action == "equip_artifact":
        aid = str(payload.get("artifact_id", ""))
        art = next((a for a in list_forged_artifacts() if a["artifact_id"] == aid), None)
        if art is None:
            raise ContractViolation(f"Unknown purposeful artifact '{aid}'", violation_code="ERR_BP_UNKNOWN_ARTIFACT")
        if art.get("epistemic_status") != "FORGED_WITH_SCOPE":
            raise ContractViolation(
                f"Artifact '{aid}' is quarantined ({art.get('epistemic_status')})",
                violation_code="ERR_BP_QUARANTINED_ARTIFACT",
            )
        _push_undo_snapshot(next_state)
        bonus = art.get("codex_bonus", {})
        next_state["active_artifact"] = art
        syn = evaluate_artifact_synergy(
            purpose_id=art.get("purpose_id"),
            area_id=active_area["area_id"],
            tribe_affinity=str(art.get("tribe_affinity", "HORALI")),
            uma_utilization=float(next_state["uma_utilization"]),
        )
        next_state["active_synergy"] = syn
        syn_b = syn.get("bonuses", {})
        syn_active = syn.get("synergy_id", "NONE") != "NONE"
        syn_heal = int(syn_b.get("heal_bonus", 0)) if syn_active else 0
        syn_uma_delta = float(syn_b.get("uma_delta", 0.0)) if syn_active else 0.0
        syn_score = int(syn_b.get("score_bonus", 0)) if syn_active else 0
        next_state["hero_hp"] = min(VITAL_MAX_HP, int(next_state["hero_hp"]) + int(bonus.get("heal_on_equip", 0)) + syn_heal)
        next_state["uma_utilization"] = round(
            max(0.14, min(UMA_SATURATION_THRESHOLD - 0.02, float(next_state["uma_utilization"]) + float(bonus.get("uma_offset", 0.0)) + syn_uma_delta)),
            4,
        )
        next_state["best_practice_score"] += syn_score
        next_state["last_receipt"] = {
            "claim": f"Equipped '{art['name']}' -> {syn['name']}",
            "evidence": "LOCAL-MEASURED",
            "authority": "PURPOSEFUL_ARTIFACT_FORGE",
            "invariant": f"provenance={art['provenance_digest']} && UMA={next_state['uma_utilization']:.2f}<0.78",
            "falsifier": art["falsifier"],
            "verdict": "VERIFIED_WITH_SCOPE",
        }
        next_state["history"] = (next_state["history"] + [next_state["last_receipt"]])[-8:]
        return {"status": "OK", "state": next_state}

    if action == "resolve_encounter":
        enc = dict(next_state.get("active_encounter") or {})
        if not enc or enc.get("resolved"):
            raise ContractViolation("Active area encounter already resolved", violation_code="ERR_BP_ENC_DONE")
        choice_id = str(payload.get("choice_id", enc["choices"][0]["choice_id"]))
        active_art = next_state.get("active_artifact") or {}
        res_enc = resolve_tactical_encounter_choice(
            encounter_id=str(enc["encounter_id"]),
            choice_id=choice_id,
            hero_hp=int(next_state["hero_hp"]),
            uma_utilization=float(next_state["uma_utilization"]),
            brier_score=float(next_state["brier_score"]),
            purpose_id=active_art.get("purpose_id"),
            area_id=active_area["area_id"],
            tribe_affinity=str(active_art.get("tribe_affinity", "HORALI")),
        )
        _push_undo_snapshot(next_state)
        next_state["hero_hp"] = res_enc["new_hero_hp"]
        next_state["uma_utilization"] = res_enc["new_uma_utilization"]
        next_state["brier_score"] = res_enc["new_brier_score"]
        next_state["best_practice_score"] = max(0, int(next_state["best_practice_score"]) + int(res_enc["score_delta"]))
        if res_enc["verdict"] == "FALSIFIED":
            next_state["anti_pattern_penalties"] += 1
        enc["resolved"] = True
        enc["chosen_verdict"] = res_enc["verdict"]
        enc["chosen_explanation"] = res_enc["receipt"]["claim"]
        next_state["active_encounter"] = enc
        next_state["turn"] += 1
        next_state["last_receipt"] = res_enc["receipt"]
        next_state["history"] = (next_state["history"] + [next_state["last_receipt"]])[-8:]
        _recompute_verdicts(next_state)
        return {"status": "OK", "state": next_state}

    if action == "resolve_conflict_cdt":
        cid = str(payload.get("conflict_id", ""))
        conflicts = list(next_state.get("conflicts") or [])
        target_c = next((c for c in conflicts if c["conflict_id"] == cid), None)
        if target_c is None:
            raise ContractViolation(f"Unknown conflict '{cid}'", violation_code="ERR_BP_UNKNOWN_CONFLICT")
        if target_c.get("resolved"):
            raise ContractViolation(f"Conflict '{cid}' already resolved via CDT", violation_code="ERR_BP_CONFLICT_DONE")
        if int(next_state["energy"]) < 1:
            raise ContractViolation("Need >= 1 Energy to run CDT probe on conflict", violation_code="ERR_BP_LOW_ENERGY")
        _push_undo_snapshot(next_state)
        cdt = evaluate_template_cycle(
            template_id=target_c["template_id"],
            cycle="CYCLE_THERMAL_HYSTERESIS_12F",
            methodology="CDT_ABLATION",
            purpose="BURST_CALIBRATION",
            uma_utilization=float(next_state["uma_utilization"]),
        )
        target_c["resolved"] = True
        target_c["cdt_brier"] = cdt["brier_score"]
        next_state["conflicts"] = conflicts
        next_state["energy"] = int(next_state["energy"]) - 1
        next_state["brier_score"] = round(max(0.02, float(next_state["brier_score"]) - 0.03), 4)
        art_cdt = int((next_state.get("active_artifact") or {}).get("codex_bonus", {}).get("cdt_bonus", 0))
        next_state["best_practice_score"] += 30 + art_cdt
        next_state["turn"] += 1
        next_state["last_receipt"] = {
            "claim": f"CDT isolated '{cid}' (pass={cdt['pass_rate']:.2f}, Brier={cdt['brier_score']:.3f})",
            "evidence": "LOCAL-MEASURED",
            "authority": cdt["evaluator_role"],
            "invariant": f"proposer != evaluator; spread Δ={target_c['spread']:.2f} preserved",
            "falsifier": target_c["residual"],
            "verdict": "VERIFIED_WITH_SCOPE" if cdt["passed_gate"] else "CONFLICT",
        }
        next_state["history"] = (next_state["history"] + [next_state["last_receipt"]])[-8:]
        return {"status": "OK", "state": next_state}

    if action == "move_area":
        target_idx = int(payload.get("area_idx", active_idx))
        if target_idx < 0 or target_idx >= len(next_state["areas"]):
            raise ContractViolation("Area index out of trajectory bounds", violation_code="ERR_BP_AREA_OOB")
        if target_idx > active_idx and active_area["boss_hp"] > 0:
            raise ContractViolation(
                f"Cannot advance past '{active_area['name']}' while '{active_area['boss_name']}' remains unresolved",
                violation_code="ERR_BP_AREA_GATE",
            )
        _push_undo_snapshot(next_state)
        next_state["active_area_idx"] = target_idx
        next_state["active_area_id"] = next_state["areas"][target_idx]["area_id"]
        next_state["turn"] += 1
        next_state["energy"] = MAX_ENERGY
        next_state["boss_intent"] = _intent_for_turn(next_state["turn"])
        act_art = next_state.get("active_artifact") or {}
        next_state["active_synergy"] = evaluate_artifact_synergy(
            purpose_id=act_art.get("purpose_id"),
            area_id=next_state["active_area_id"],
            tribe_affinity=str(act_art.get("tribe_affinity", "HORALI")),
            uma_utilization=float(next_state["uma_utilization"]),
        )
        next_state["active_encounter"] = {
            **synthesize_tactical_encounter(
                area_id=next_state["active_area_id"],
                turn=next_state["turn"],
                uma_utilization=float(next_state["uma_utilization"]),
                purpose_id=act_art.get("purpose_id"),
                tribe_affinity=str(act_art.get("tribe_affinity", "HORALI")),
            )["encounter"],
            "resolved": False,
        }
        # Ensure current sector's recommended practice enters hand if still in queue
        new_weak = next_state["areas"][target_idx]["weakness_card"]
        hand = list(next_state.get("hand_card_ids") or [])
        queue = list(next_state.get("deck_queue") or [])
        if new_weak in queue and hand:
            displaced = hand.pop()
            queue.remove(new_weak)
            hand.insert(0, new_weak)
            queue.append(displaced)
            next_state["hand_card_ids"] = hand
            next_state["deck_queue"] = queue
        next_state["last_receipt"] = {
            "claim": f"Entered planned area {next_state['areas'][target_idx]['name']}",
            "evidence": "DERIVED",
            "authority": "TRAJECTORY_SECTOR_GATE",
            "invariant": "Previous sector boss cleared => transition valid",
            "falsifier": "Unresolved boss blocks forward hop (Delta S = 0)",
            "verdict": "SUPPORTED_WITH_SCOPE",
        }
        next_state["history"] = (next_state["history"] + [next_state["last_receipt"]])[-8:]
        return {"status": "OK", "state": next_state}

    if action == "play_card":
        card_id = str(payload.get("card_id", ""))
        if card_id not in BEST_PRACTICE_CARDS:
            raise ContractViolation(f"Unknown practice card '{card_id}'", violation_code="ERR_BP_CARD")
        hand = list(next_state.get("hand_card_ids") or list(BEST_PRACTICE_CARDS.keys())[:HAND_SIZE])
        if card_id not in hand:
            raise ContractViolation(f"Card '{card_id}' is not in active hand", violation_code="ERR_BP_NOT_IN_HAND")
        card = BEST_PRACTICE_CARDS[card_id]
        cost = int(card["cost_mana"])
        if int(next_state["energy"]) < cost:
            raise ContractViolation(
                f"Insufficient energy ({next_state['energy']} < {cost}); use Oddych [R] or lower-cost card",
                violation_code="ERR_BP_LOW_ENERGY",
            )

        intent = dict(next_state.get("boss_intent") or _intent_for_turn(next_state["turn"]))
        uma_after_card = round(max(0.10, min(0.99, float(next_state["uma_utilization"]) + float(card["uma_delta"]))), 4)
        if uma_after_card >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"Card '{card_id}' would push UMA to {uma_after_card:.2f} >= {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
                violation_code="ERR_BP_UMA_GUARD",
            )

        _push_undo_snapshot(next_state)
        is_resonance = card_id == area_spec["recommended_practice"]
        art_dmg = int((next_state.get("active_artifact") or {}).get("codex_bonus", {}).get("dmg_bonus", 0))
        dmg = int(card["base_dmg"]) + (1 if is_resonance else 0) + art_dmg
        active_area["boss_hp"] = max(0, int(active_area["boss_hp"]) - dmg)
        next_state["energy"] = int(next_state["energy"]) - cost
        next_state["uma_utilization"] = uma_after_card
        next_state["hero_hp"] = min(VITAL_MAX_HP, int(next_state["hero_hp"]) + int(card["heal"]))
        next_state["brier_score"] = round(max(0.02, float(next_state["brier_score"]) + float(card["brier_gain"])), 4)
        next_state["best_practice_score"] += int(card["score_gain"]) + (15 if is_resonance else 0)
        if card_id == "CONFLICT_FORK_PRESERVE":
            next_state["preserved_conflicts"] += 1

        # Cycle played card out of hand and draw next from deck_queue
        queue = list(next_state.get("deck_queue") or [])
        if queue:
            hand.remove(card_id)
            hand.append(queue.pop(0))
            queue.append(card_id)
            next_state["hand_card_ids"] = hand
            next_state["deck_queue"] = queue

        counter_dmg = 0
        if active_area["boss_hp"] == 0:
            active_area["verdict"] = "VERIFIED_WITH_SCOPE"
            next_state["energy"] = MAX_ENERGY
        else:
            # Apply boss intent mitigated by matching best-practice cards
            shielded = card_id in ("PROVENANCE_QUARANTINE", "D6_REVERSIBLE_ROLLBACK")
            if not shielded:
                counter_dmg = int(intent["hp_dmg"])
                next_state["hero_hp"] = max(0, int(next_state["hero_hp"]) - counter_dmg)
            if intent["intent_id"] == "SPIKE_UMA" and card_id not in ("INERTIAL_DWELL_12F", "D6_REVERSIBLE_ROLLBACK"):
                next_state["uma_utilization"] = round(
                    min(UMA_SATURATION_THRESHOLD - 0.01, next_state["uma_utilization"] + float(intent["uma_delta"])), 4
                )
            if intent["intent_id"] == "BLIND_AVERAGE_HAZE" and card_id not in ("CONFLICT_FORK_PRESERVE", "CDT_MINIMAL_PROBE"):
                next_state["brier_score"] = round(min(0.95, next_state["brier_score"] + float(intent["brier_delta"])), 4)

        next_state["turn"] += 1
        next_state["boss_intent"] = _intent_for_turn(next_state["turn"])
        if next_state["energy"] == 0:
            next_state["energy"] = min(MAX_ENERGY, 4)

        next_state["last_receipt"] = {
            "claim": f"Applied {card['name']} against {active_area['boss_name']}",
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
        saved_runs = None
        if next_state["victory"] and not next_state.get("run_saved"):
            _append_run_record(next_state, runs_file=runs_file)
            next_state["run_saved"] = True
            saved_runs = list_recorded_runs(runs_file=runs_file)
        out: Dict[str, Any] = {"status": "OK", "state": next_state}
        if saved_runs is not None:
            out["saved_runs"] = saved_runs
        return out

    if action == "trigger_antipattern":
        trap_id = str(payload.get("trap_id", ""))
        if trap_id not in ANTI_PATTERN_TRAPS:
            raise ContractViolation(f"Unknown anti-pattern '{trap_id}'", violation_code="ERR_BP_TRAP")
        _push_undo_snapshot(next_state)
        trap = ANTI_PATTERN_TRAPS[trap_id]
        next_state["hero_hp"] = max(0, int(next_state["hero_hp"]) - int(trap["hp_penalty"]))
        next_state["uma_utilization"] = round(
            min(UMA_SATURATION_THRESHOLD - 0.02, float(next_state["uma_utilization"]) + float(trap["uma_spike"])), 4
        )
        next_state["brier_score"] = round(min(0.95, float(next_state["brier_score"]) + float(trap["brier_penalty"])), 4)
        next_state["anti_pattern_penalties"] += 1
        next_state["best_practice_score"] = max(0, int(next_state["best_practice_score"]) - 20)
        next_state["turn"] += 1
        next_state["boss_intent"] = _intent_for_turn(next_state["turn"])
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
        _push_undo_snapshot(next_state)
        next_state["energy"] = MAX_ENERGY
        next_state["uma_utilization"] = round(max(0.18, float(next_state["uma_utilization"]) - 0.10), 4)
        # Rotate 1 card from deck_queue into hand for tactical flexibility
        hand = list(next_state.get("hand_card_ids") or [])
        queue = list(next_state.get("deck_queue") or [])
        if hand and queue:
            old = hand.pop(0)
            hand.append(queue.pop(0))
            queue.append(old)
            next_state["hand_card_ids"] = hand
            next_state["deck_queue"] = queue
        next_state["turn"] += 1
        next_state["boss_intent"] = _intent_for_turn(next_state["turn"])
        next_state["last_receipt"] = {
            "claim": "Shadow phase rest: Energy=6, UMA -0.10, cycled 1 hand card",
            "evidence": "LOCAL-MEASURED",
            "authority": "KRYSTAL_THERMAL_PACER",
            "invariant": f"UMA={next_state['uma_utilization']:.2f} < 0.78",
            "falsifier": "Energy exceeds MAX_ENERGY or UMA rises during rest",
            "verdict": "SUPPORTED_WITH_SCOPE",
        }
        next_state["history"] = (next_state["history"] + [next_state["last_receipt"]])[-8:]
        return {"status": "OK", "state": next_state}

    raise ContractViolation(f"Unsupported game action '{action}'", violation_code="ERR_BP_ACTION")
