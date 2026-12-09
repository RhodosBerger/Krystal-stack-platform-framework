#!/usr/bin/env python3
"""
KRYSTAL ENGINE V2 // EXPERIMENTAL EXTENSION TEMPLATES & THEORY AGGREGATOR
=========================================================================
Generates experimental tactical/architectural extension templates tested across
multiple experimental cycles, methodologies, and purposes, synthesizing emergent
patterns and calibrated theories under strict anti-promotion & separation-of-concerns
rules (`proposer != evaluator`).

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA utilization < 0.78 (ContractViolation -> Delta S == 0)
  - No contradictory evidence averaging (preserves EpistemicConflictNode / residual)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation

TEST_CYCLES: Tuple[str, ...] = (
    "CYCLE_THERMAL_HYSTERESIS_12F",
    "CYCLE_DIHEDRAL_TURN_PARITY",
    "CYCLE_CHRONO_SHADOW_PHASE",
    "CYCLE_CIVIC_CONVERGENCE",
)

TEST_METHODOLOGIES: Tuple[str, ...] = (
    "CDT_ABLATION",
    "COUNTERFACTUAL_PARITY",
    "MULTI_ARMED_BENCHMARK",
    "ADVERSARIAL_STRESS",
)

TEST_PURPOSES: Tuple[str, ...] = (
    "SURVIVAL_SHIELDING",
    "FLANK_ARMOR_BREAK",
    "BURST_CALIBRATION",
    "DE_ESCALATION_ECONOMY",
)

EXPERIMENTAL_EXTENSION_TEMPLATES: List[Dict[str, Any]] = [
    {
        "template_id": "EXT_T1_MANIFOLD_AEGIS",
        "name": "Kryštálový Aegis (EXT-1)",
        "cost_mana": 2,
        "atk": 1,
        "def_hp": 3,
        "card_type": "ŠTÍT · HYSTERÉZA",
        "rarity": "EPIC",
        "purpose": "SURVIVAL_SHIELDING",
        "default_cycle": "CYCLE_THERMAL_HYSTERESIS_12F",
        "default_method": "CDT_ABLATION",
        "hypothesis": "12-frame hysteretic shield anchor caps incoming flank spikes while preserving VITAL_MAX_HP == 6.",
        "dmg_delta": 1,
        "heal_delta": 2,
        "range_hex": 2,
        "base_pass_logit": 1.65,
        "uma_cost": 0.24,
    },
    {
        "template_id": "EXT_T2_DIHEDRAL_ECHO",
        "name": "Dihedrálne Echo D6 (EXT-2)",
        "cost_mana": 3,
        "atk": 4,
        "def_hp": 1,
        "card_type": "KÚZLO · SYMETRIA",
        "rarity": "RARE",
        "purpose": "FLANK_ARMOR_BREAK",
        "default_cycle": "CYCLE_DIHEDRAL_TURN_PARITY",
        "default_method": "COUNTERFACTUAL_PARITY",
        "hypothesis": "Mirror-chirality R_1 + M projection strikes twin Pincer angles across obstacles without illegal step state.",
        "dmg_delta": 3,
        "heal_delta": 0,
        "range_hex": 4,
        "base_pass_logit": 1.35,
        "uma_cost": 0.31,
    },
    {
        "template_id": "EXT_T3_UMA_SWARM_ARC",
        "name": "Fázový Výboj 128B (EXT-3)",
        "cost_mana": 4,
        "atk": 5,
        "def_hp": 2,
        "card_type": "BURST · SHADOW-PHASE",
        "rarity": "LEGENDARY",
        "purpose": "BURST_CALIBRATION",
        "default_cycle": "CYCLE_CHRONO_SHADOW_PHASE",
        "default_method": "MULTI_ARMED_BENCHMARK",
        "hypothesis": "Dispatching burst waves inside GPU phase shadows raises damage calibration without exceeding UMA < 0.78.",
        "dmg_delta": 4,
        "heal_delta": 0,
        "range_hex": 5,
        "base_pass_logit": 1.15,
        "uma_cost": 0.42,
    },
    {
        "template_id": "EXT_T4_SLOVAK_COVENANT",
        "name": "Listina Svornosti (EXT-4)",
        "cost_mana": 2,
        "atk": 1,
        "def_hp": 4,
        "card_type": "ALIANCIA · MIER",
        "rarity": "RARE",
        "purpose": "DE_ESCALATION_ECONOMY",
        "default_cycle": "CYCLE_CIVIC_CONVERGENCE",
        "default_method": "MULTI_ARMED_BENCHMARK",
        "hypothesis": "Friendly city communication across Považie-Dunaj lowers enemy aggro and boosts mana sustain (+12% unity).",
        "dmg_delta": 0,
        "heal_delta": 2,
        "range_hex": 3,
        "base_pass_logit": 1.55,
        "uma_cost": 0.22,
    },
    {
        "template_id": "EXT_T5_ADVERSARIAL_VORTEX",
        "name": "Hraničný Vír R-6 (EXT-5)",
        "cost_mana": 3,
        "atk": 3,
        "def_hp": 2,
        "card_type": "STRESS · KANDIDÁT",
        "rarity": "EPIC",
        "purpose": "BURST_CALIBRATION",
        "default_cycle": "CYCLE_CHRONO_SHADOW_PHASE",
        "default_method": "ADVERSARIAL_STRESS",
        "hypothesis": "Under worst-case jitter + obstacle lock, AoE vortex stays bounded without breaking ΔS = 0.",
        "dmg_delta": 2,
        "heal_delta": 1,
        "range_hex": 3,
        "base_pass_logit": 0.35,
        "uma_cost": 0.48,
    },
]

EMERGENT_PATTERNS: List[Dict[str, Any]] = [
    {
        "pattern_id": "PAT_CHRONO_AEGIS_SYNTH",
        "name": "Chrono-Aegis Hysteresis",
        "source_templates": ["EXT_T1_MANIFOLD_AEGIS", "EXT_T3_UMA_SWARM_ARC"],
        "purpose": "SURVIVAL_SHIELDING",
        "rule": "Combine 12-frame defensive dwell with shadow-phase burst discharge (+1 Armor, +1 DMG).",
    },
    {
        "pattern_id": "PAT_DIHEDRAL_COVENANT_WEAVE",
        "name": "Dihedral Covenant Weave",
        "source_templates": ["EXT_T2_DIHEDRAL_ECHO", "EXT_T4_SLOVAK_COVENANT"],
        "purpose": "FLANK_ARMOR_BREAK",
        "rule": "Pair D6 flank reflection with city truce aura for non-chaotic tactical encirclement.",
    },
    {
        "pattern_id": "PAT_ANTI_JITTER_QUARANTINE",
        "name": "Conflict-Preserving Vortex Quarantine",
        "source_templates": ["EXT_T3_UMA_SWARM_ARC", "EXT_T5_ADVERSARIAL_VORTEX"],
        "purpose": "BURST_CALIBRATION",
        "rule": "Quarantine adversarial jitter anomalies without averaging away conflicting cycle telemetry.",
    },
]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def evaluate_template_cycle(
    *,
    template_id: str,
    cycle: str,
    methodology: str,
    purpose: str,
    uma_utilization: float = 0.34,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run one calibrated deterministic evaluation of an experimental template."""
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA={uma_utilization:.3f} breaches ceiling < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_THEORY_UMA_BREACH",
        )
    tpl = next((t for t in EXPERIMENTAL_EXTENSION_TEMPLATES if t["template_id"] == template_id), None)
    if tpl is None:
        raise ContractViolation(f"Unknown experimental template '{template_id}'", violation_code="ERR_THEORY_TEMPLATE")
    if cycle not in TEST_CYCLES:
        raise ContractViolation(f"Unknown test cycle '{cycle}'", violation_code="ERR_THEORY_CYCLE")
    if methodology not in TEST_METHODOLOGIES:
        raise ContractViolation(f"Unknown methodology '{methodology}'", violation_code="ERR_THEORY_METHOD")
    if purpose not in TEST_PURPOSES:
        raise ContractViolation(f"Unknown purpose '{purpose}'", violation_code="ERR_THEORY_PURPOSE")

    purpose_match = 0.45 if tpl["purpose"] == purpose else -0.22
    method_adj = 0.25 if methodology in ("CDT_ABLATION", "COUNTERFACTUAL_PARITY") else (-0.45 if methodology == "ADVERSARIAL_STRESS" else 0.10)
    uma_penalty = max(0.0, (uma_utilization - 0.50) * 1.4)

    prob = _sigmoid(tpl["base_pass_logit"] + purpose_match + method_adj - uma_penalty)
    h_val = int(hashlib.sha256(f"{template_id}:{cycle}:{methodology}:{purpose}:{seed}".encode("utf-8")).hexdigest()[:8], 16)
    jitter = ((h_val % 100) / 100.0 - 0.5) * 0.08
    observed_pass = max(0.05, min(0.98, round(prob + jitter, 4)))
    brier = round((1.0 - observed_pass) ** 2, 4)
    outcome_ok = observed_pass >= 0.65

    return {
        "template_id": template_id,
        "cycle": cycle,
        "methodology": methodology,
        "purpose": purpose,
        "proposer_role": "EXPERIMENTAL_TEMPLATE_GENERATOR",
        "evaluator_role": f"INDEPENDENT_{methodology}_AUDITOR",
        "pass_rate": observed_pass,
        "brier_score": brier,
        "passed_gate": outcome_ok,
        "uma_utilization": round(uma_utilization, 4),
        "vital_max_hp": VITAL_MAX_HP,
    }


def aggregate_experimental_theories(
    *,
    uma_utilization: float = 0.34,
    seed: int = 2026,
    custom_trials: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Runs all experimental extension templates across multi-cycle/method/purpose sweeps
    and synthesizes calibrated Theory Nodes & Emergent Patterns while preserving conflicts.
    """
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA={uma_utilization:.3f} breaches ceiling < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_AGG_UMA_BREACH",
        )

    trials: List[Dict[str, Any]] = []
    # Multi-cycle matrix: evaluate each template across 3 distinct (cycle, method, purpose) probes
    for idx, tpl in enumerate(EXPERIMENTAL_EXTENSION_TEMPLATES):
        tid = tpl["template_id"]
        probes = [
            (tpl["default_cycle"], tpl["default_method"], tpl["purpose"]),
            (TEST_CYCLES[(idx + 1) % len(TEST_CYCLES)], "COUNTERFACTUAL_PARITY", tpl["purpose"]),
            (TEST_CYCLES[(idx + 2) % len(TEST_CYCLES)], "ADVERSARIAL_STRESS", TEST_PURPOSES[(idx + 1) % len(TEST_PURPOSES)]),
        ]
        for p_idx, (cyc, meth, purp) in enumerate(probes):
            trials.append(
                evaluate_template_cycle(
                    template_id=tid,
                    cycle=cyc,
                    methodology=meth,
                    purpose=purp,
                    uma_utilization=uma_utilization,
                    seed=seed + p_idx,
                )
            )
    if custom_trials:
        for ct in custom_trials:
            trials.append(
                evaluate_template_cycle(
                    template_id=str(ct["template_id"]),
                    cycle=str(ct.get("cycle", TEST_CYCLES[0])),
                    methodology=str(ct.get("methodology", TEST_METHODOLOGIES[0])),
                    purpose=str(ct.get("purpose", TEST_PURPOSES[0])),
                    uma_utilization=uma_utilization,
                    seed=int(ct.get("seed", seed + 99)),
                )
            )

    by_tpl: Dict[str, List[Dict[str, Any]]] = {}
    for tr in trials:
        by_tpl.setdefault(tr["template_id"], []).append(tr)

    synthesized_theories: List[Dict[str, Any]] = []
    conflict_nodes: List[Dict[str, Any]] = []

    for tpl in EXPERIMENTAL_EXTENSION_TEMPLATES:
        tid = tpl["template_id"]
        group = by_tpl.get(tid, [])
        rates = [g["pass_rate"] for g in group]
        n = len(rates)
        mean_rate = round(sum(rates) / max(1, n), 4)
        spread = round(max(rates) - min(rates), 4) if rates else 0.0
        stdev = round(math.sqrt(sum((r - mean_rate) ** 2 for r in rates) / max(1, n)), 4)
        mean_brier = round(sum(g["brier_score"] for g in group) / max(1, n), 4)
        has_conflict = (max(rates) >= 0.70 and min(rates) < 0.60) if rates else False

        if has_conflict:
            verdict = "CONFLICT"
            conflict_nodes.append(
                {
                    "conflict_id": f"CONFLICT_{tid}",
                    "template_id": tid,
                    "high_rate": max(rates),
                    "low_rate": min(rates),
                    "spread": spread,
                    "residual": "Adversarial/mismatch method contradicts nominal cycle; requires targeted CDT.",
                }
            )
        elif n >= 3 and mean_rate >= 0.72 and stdev <= 0.16:
            verdict = "SUPPORTED_WITH_SCOPE"
        else:
            verdict = "HYPOTHESIS_CANDIDATE"

        synthesized_theories.append(
            {
                "template_id": tid,
                "name": tpl["name"],
                "purpose": tpl["purpose"],
                "n_trials": n,
                "mean_pass_rate": mean_rate,
                "stdev": stdev,
                "mean_brier": mean_brier,
                "verdict": verdict,
                "conflict_detected": has_conflict,
                "hypothesis": tpl["hypothesis"],
                "card_stats": {
                    "cost_mana": tpl["cost_mana"],
                    "atk": tpl["atk"],
                    "def_hp": tpl["def_hp"],
                    "card_type": tpl["card_type"],
                    "rarity": tpl["rarity"],
                    "dmg_delta": tpl["dmg_delta"],
                    "heal_delta": tpl["heal_delta"],
                    "range_hex": tpl["range_hex"],
                },
            }
        )

    theory_map = {t["template_id"]: t for t in synthesized_theories}
    emergent_patterns_eval: List[Dict[str, Any]] = []
    for pat in EMERGENT_PATTERNS:
        src = [theory_map[s] for s in pat["source_templates"] if s in theory_map]
        any_conflict = any(s["conflict_detected"] for s in src)
        all_supported = bool(src) and all(s["verdict"] == "SUPPORTED_WITH_SCOPE" for s in src)
        pat_status = "CONFLICT_PRESERVED" if any_conflict else ("EMERGENT_PROMOTED" if all_supported else "PATTERN_CANDIDATE")
        emergent_patterns_eval.append(
            {
                **pat,
                "epistemic_status": pat_status,
                "avg_brier": round(sum(s["mean_brier"] for s in src) / max(1, len(src)), 4),
            }
        )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "uma_utilization": round(uma_utilization, 4),
        "total_templates": len(EXPERIMENTAL_EXTENSION_TEMPLATES),
        "total_trials": len(trials),
        "templates": EXPERIMENTAL_EXTENSION_TEMPLATES,
        "theories": synthesized_theories,
        "conflicts": conflict_nodes,
        "emergent_patterns": emergent_patterns_eval,
        "cycles": list(TEST_CYCLES),
        "methodologies": list(TEST_METHODOLOGIES),
        "purposes": list(TEST_PURPOSES),
    }
