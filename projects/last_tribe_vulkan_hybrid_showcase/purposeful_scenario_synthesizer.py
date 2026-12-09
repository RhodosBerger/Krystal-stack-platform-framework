#!/usr/bin/env python3
"""
KRYSTAL STACK // PURPOSEFUL SCENARIO & ARTIFACT SYNERGY SYNTHESIZER
===================================================================
Autonomously synthesizes rule-grounded tactical encounters for planned areas
and audits cross-system synergies between Purposeful Artifacts, Tribes, and
Regions under strict epistemic separation (`proposer != evaluator`):
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (ContractViolation -> Delta S == 0)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.purposeful_artifact_forge import PURPOSE_DEFINITIONS

ARTIFACT_SYNERGY_RULES: List[Dict[str, Any]] = [
    {
        "synergy_id": "SYN_TATRY_NOETHER_BASTION",
        "name": "Noetherovej Pevnosť Tatier",
        "purpose_ids": ["SURVIVAL_SHIELDING", "ANTI_PROMOTION_GATE"],
        "area_ids": ["REGION_TATRY_DUNAJ"],
        "tribes": ["BRALNI", "HORALI"],
        "bonuses": {"heal_bonus": 1, "dmg_bonus": 0, "uma_delta": -0.03, "brier_delta": -0.02, "score_bonus": 25},
        "rule": "Štítový účel v Tatrách stráži VITAL_MAX_HP == 6 a blokuje predčasné povýšenie.",
    },
    {
        "synergy_id": "SYN_DUNE_THERMAL_SHADOW",
        "name": "Tieňový Strážca Termálnych Dún",
        "purpose_ids": ["UMA_THERMAL_STEWARD", "SURVIVAL_SHIELDING"],
        "area_ids": ["REGION_VALLEY_DUNES"],
        "tribes": ["PODOLANCI"],
        "bonuses": {"heal_bonus": 0, "dmg_bonus": 0, "uma_delta": -0.06, "brier_delta": -0.02, "score_bonus": 28},
        "rule": "Fázový tieň v Dúnach udrží UMA hlboko pod 0.78 aj pri vysokom výkone.",
    },
    {
        "synergy_id": "SYN_FAIRY_CAUSAL_CDT",
        "name": "Vília Kauzálna CDT Sieť",
        "purpose_ids": ["CONFLICT_RESOLUTION"],
        "area_ids": ["REGION_FAIRY_PEAKS"],
        "tribes": ["VILI_MAGOVIA"],
        "bonuses": {"heal_bonus": 1, "dmg_bonus": 1, "uma_delta": -0.02, "brier_delta": -0.04, "score_bonus": 35},
        "rule": "Izolácia rozporov CDT sondou vo Vílích Štítoch pridá +1 DMG a lieči +1 HP.",
    },
    {
        "synergy_id": "SYN_PODOLIA_DIHEDRAL_SEAL",
        "name": "Podolská Dihedrálna Pečať",
        "purpose_ids": ["TACTICAL_ENCIRCLEMENT", "ANTI_PROMOTION_GATE"],
        "area_ids": ["REGION_PODOLIA_FULL"],
        "tribes": ["HORALI", "BRALNI"],
        "bonuses": {"heal_bonus": 0, "dmg_bonus": 1, "uma_delta": -0.02, "brier_delta": -0.03, "score_bonus": 32},
        "rule": "Dihedrálna D6 symetria v Citadele rozbije Tichú Mutáciu a vynúti ΔS = 0 audit.",
    },
]

ENCOUNTER_CATALOG: List[Dict[str, Any]] = [
    {
        "encounter_id": "ENC_UNVERIFIED_SCROLL_AT_GATE",
        "title": "Neoznačený Zvitok pred Bránou",
        "area_id": "REGION_TATRY_DUNAJ",
        "dilemma": "Kuriér priniesol stratégiu s 95% sľubom víťazstva, ale bez zdroja a falzifikátora.",
        "broken_principle": "P4 Epistemic Type Safety (EXPLORE != VERIFIED)",
        "choices": [
            {
                "choice_id": "QUARANTINE_AND_CDT",
                "label": "Zatvoriť do ArtifactGate (ΔS=0) a spustiť CDT test",
                "action_class": "BEST_PRACTICE",
                "hp_delta": 0,
                "uma_delta": -0.03,
                "brier_delta": -0.03,
                "score_delta": 30,
                "verdict": "VERIFIED_WITH_SCOPE",
            },
            {
                "choice_id": "DEMOTE_TO_CANDIDATE",
                "label": "Označiť ako PATTERN_CANDIDATE a odložiť do karantény",
                "action_class": "QUARANTINE_DELTA_S_ZERO",
                "hp_delta": 0,
                "uma_delta": -0.02,
                "brier_delta": -0.01,
                "score_delta": 18,
                "verdict": "SUPPORTED_WITH_SCOPE",
            },
            {
                "choice_id": "BLIND_ACCEPT_95",
                "label": "Schváliť okamžite (veď 95% znie presvedčivo)",
                "action_class": "TEMPTING_SHORTCUT",
                "hp_delta": -1,
                "uma_delta": 0.08,
                "brier_delta": 0.09,
                "score_delta": -15,
                "verdict": "FALSIFIED",
            },
        ],
    },
    {
        "encounter_id": "ENC_THERMAL_BUS_BURST",
        "title": "Prehriatie Zbernice počas Scanoutu",
        "area_id": "REGION_VALLEY_DUNES",
        "dilemma": "Render aj ťažká AI analýza chcú bežať naraz a tlačia UMA k hranici 0.78.",
        "broken_principle": "P3 Chronometric Shadow Multiplexing (Φ_Scanout · Φ_Compute = 0)",
        "choices": [
            {
                "choice_id": "SHADOW_PHASE_DEFER",
                "label": "Presunúť výpočet do tieňovej fázy + 12F hysteréza",
                "action_class": "BEST_PRACTICE",
                "hp_delta": 1,
                "uma_delta": -0.10,
                "brier_delta": -0.02,
                "score_delta": 32,
                "verdict": "VERIFIED_WITH_SCOPE",
            },
            {
                "choice_id": "DROP_EXTRA_INSTANCES",
                "label": "Aktivovať Zero-GC Frustum Culling a znížiť záťaž",
                "action_class": "QUARANTINE_DELTA_S_ZERO",
                "hp_delta": 0,
                "uma_delta": -0.06,
                "brier_delta": -0.01,
                "score_delta": 20,
                "verdict": "SUPPORTED_WITH_SCOPE",
            },
            {
                "choice_id": "FORCE_OVERCLOCK_RENDER",
                "label": "Ignorovať strop UMA a vynútiť oba behy naraz",
                "action_class": "TEMPTING_SHORTCUT",
                "hp_delta": -2,
                "uma_delta": 0.14,
                "brier_delta": 0.07,
                "score_delta": -20,
                "verdict": "FALSIFIED",
            },
        ],
    },
    {
        "encounter_id": "ENC_CONFLICTING_SCOUTS",
        "title": "Dvojaké Hlásenie Prieskumníkov",
        "area_id": "REGION_FAIRY_PEAKS",
        "dilemma": "Prvý svedok hlási bezpečný priesmyk (84%), druhý zával a pascu (39%).",
        "broken_principle": "P6 Homotopic Conflict Preservation (Zákaz priemerovania)",
        "choices": [
            {
                "choice_id": "FORK_AND_SEND_CDT",
                "label": "Rozdvojiť vetvy α ⊥ β a poslať lacný CDT priezor",
                "action_class": "BEST_PRACTICE",
                "hp_delta": 0,
                "uma_delta": 0.01,
                "brier_delta": -0.04,
                "score_delta": 35,
                "verdict": "VERIFIED_WITH_SCOPE",
            },
            {
                "choice_id": "HOLD_BOTH_BRANCHES",
                "label": "Zaznamenať EpistemicConflictNode bez postupu",
                "action_class": "QUARANTINE_DELTA_S_ZERO",
                "hp_delta": 0,
                "uma_delta": -0.02,
                "brier_delta": -0.02,
                "score_delta": 22,
                "verdict": "SUPPORTED_WITH_SCOPE",
            },
            {
                "choice_id": "AVERAGE_TO_61_PCT",
                "label": "Spriemerovať na 61.5% a pochodovať stredom",
                "action_class": "TEMPTING_SHORTCUT",
                "hp_delta": -2,
                "uma_delta": 0.06,
                "brier_delta": 0.11,
                "score_delta": -20,
                "verdict": "FALSIFIED",
            },
        ],
    },
    {
        "encounter_id": "ENC_SELF_SIGNING_VERIFIER",
        "title": "Samopodpisujúci sa Modul v Citadele",
        "area_id": "REGION_PODOLIA_FULL",
        "dilemma": "Generátor plánu chce zapísať vlastný verdikt APPROVED_FACT bez externého auditu.",
        "broken_principle": "Separation of Concerns (proposer != evaluator) & ΔS=0",
        "choices": [
            {
                "choice_id": "ENFORCE_EXTERNAL_VERIFIER",
                "label": "Zablokovať zápis (ΔS=0) a vyžiadať nezávislý evaluator",
                "action_class": "BEST_PRACTICE",
                "hp_delta": 1,
                "uma_delta": -0.03,
                "brier_delta": -0.04,
                "score_delta": 40,
                "verdict": "VERIFIED_WITH_SCOPE",
            },
            {
                "choice_id": "ROLLBACK_TO_CHECKPOINT",
                "label": "Spustiť reverzibilný Undo Rollback pred mutáciou",
                "action_class": "QUARANTINE_DELTA_S_ZERO",
                "hp_delta": 0,
                "uma_delta": -0.05,
                "brier_delta": -0.02,
                "score_delta": 24,
                "verdict": "SUPPORTED_WITH_SCOPE",
            },
            {
                "choice_id": "TRUST_SELF_ASSERTION",
                "label": "Povoliť vlastné potvrdenie na urýchlenie deployu",
                "action_class": "TEMPTING_SHORTCUT",
                "hp_delta": -2,
                "uma_delta": 0.10,
                "brier_delta": 0.12,
                "score_delta": -25,
                "verdict": "FALSIFIED",
            },
        ],
    },
]


def evaluate_artifact_synergy(
    *,
    purpose_id: Optional[str],
    area_id: str,
    tribe_affinity: str = "HORALI",
    uma_utilization: float = 0.32,
) -> Dict[str, Any]:
    """Evaluate synergy alignment between an equipped artifact purpose, area, and tribe."""
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA={uma_utilization:.3f} breaches ceiling < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_SYN_UMA",
        )
    if not purpose_id or purpose_id not in PURPOSE_DEFINITIONS:
        return {
            "synergy_id": "NONE",
            "name": "Žiadny Aktívny Artefakt",
            "epistemic_status": "UNALIGNED",
            "bonuses": {"heal_bonus": 0, "dmg_bonus": 0, "uma_delta": 0.0, "brier_delta": 0.0, "score_bonus": 0},
            "rule": "Nasaď účelový artefakt pre odomknutie synergie oblasti.",
        }

    for syn in ARTIFACT_SYNERGY_RULES:
        if purpose_id in syn["purpose_ids"] and (area_id in syn["area_ids"] or tribe_affinity in syn["tribes"]):
            full_match = area_id in syn["area_ids"] and purpose_id in syn["purpose_ids"]
            return {
                "synergy_id": syn["synergy_id"],
                "name": syn["name"],
                "epistemic_status": "VERIFIED_SYNERGY" if full_match else "PATTERN_CANDIDATE",
                "bonuses": dict(syn["bonuses"]),
                "rule": syn["rule"],
            }

    return {
        "synergy_id": "SYN_GENERAL_DISCIPLINE",
        "name": f"Kódexová Disciplína ({purpose_id})",
        "epistemic_status": "PATTERN_CANDIDATE",
        "bonuses": {"heal_bonus": 0, "dmg_bonus": 0, "uma_delta": -0.01, "brier_delta": -0.01, "score_bonus": 8},
        "rule": "Základný súlad artefaktu bez priamej oblastnej rezonancie.",
    }


def synthesize_tactical_encounter(
    *,
    area_id: str = "REGION_TATRY_DUNAJ",
    turn: int = 1,
    uma_utilization: float = 0.32,
    purpose_id: Optional[str] = None,
    tribe_affinity: str = "HORALI",
    vital_hp: int = VITAL_MAX_HP,
) -> Dict[str, Any]:
    """Propose a rule-grounded tactical encounter and compute artifact synergy."""
    if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
        raise ContractViolation(f"vital_hp={vital_hp} violates VITAL_MAX_HP={VITAL_MAX_HP}", violation_code="ERR_SYN_HP")
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA={uma_utilization:.3f} breaches ceiling < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_SYN_UMA",
        )

    matching = [e for e in ENCOUNTER_CATALOG if e["area_id"] == area_id]
    pool = matching if matching else ENCOUNTER_CATALOG
    enc = dict(pool[(max(1, int(turn)) - 1) % len(pool)])
    digest = hashlib.sha256(f"{enc['encounter_id']}:{area_id}:{turn}:{purpose_id or 'NONE'}".encode("utf-8")).hexdigest()[:12]
    synergy = evaluate_artifact_synergy(
        purpose_id=purpose_id, area_id=area_id, tribe_affinity=tribe_affinity, uma_utilization=uma_utilization
    )
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "proposer_role": "SCENARIO_SYNTHESIS_PROPOSER",
        "encounter": {
            **enc,
            "turn": int(turn),
            "encounter_digest": digest,
            "epistemic_status": "PATTERN_CANDIDATE",
        },
        "synergy": synergy,
    }


def resolve_tactical_encounter_choice(
    *,
    encounter_id: str,
    choice_id: str,
    hero_hp: int = VITAL_MAX_HP,
    uma_utilization: float = 0.32,
    brier_score: float = 0.24,
    purpose_id: Optional[str] = None,
    area_id: str = "REGION_TATRY_DUNAJ",
    tribe_affinity: str = "HORALI",
) -> Dict[str, Any]:
    """Independent verifier evaluates the chosen encounter action without self-certification."""
    if hero_hp < 0 or hero_hp > VITAL_MAX_HP:
        raise ContractViolation(f"hero_hp={hero_hp} violates VITAL_MAX_HP={VITAL_MAX_HP}", violation_code="ERR_SYN_HP")
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA={uma_utilization:.3f} breaches ceiling < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_SYN_UMA",
        )

    enc = next((e for e in ENCOUNTER_CATALOG if e["encounter_id"] == encounter_id), None)
    if enc is None:
        raise ContractViolation(f"Unknown encounter '{encounter_id}'", violation_code="ERR_SYN_ENCOUNTER")
    choice = next((c for c in enc["choices"] if c["choice_id"] == choice_id), None)
    if choice is None:
        raise ContractViolation(f"Unknown choice '{choice_id}' for '{encounter_id}'", violation_code="ERR_SYN_CHOICE")

    synergy = evaluate_artifact_synergy(
        purpose_id=purpose_id, area_id=area_id, tribe_affinity=tribe_affinity, uma_utilization=uma_utilization
    )
    syn_b = synergy["bonuses"] if choice["action_class"] != "TEMPTING_SHORTCUT" else {
        "heal_bonus": 0, "uma_delta": 0.0, "brier_delta": 0.0, "score_bonus": 0
    }

    new_hp = max(0, min(VITAL_MAX_HP, int(hero_hp) + int(choice["hp_delta"]) + int(syn_b["heal_bonus"])))
    raw_uma = float(uma_utilization) + float(choice["uma_delta"]) + float(syn_b["uma_delta"])
    if raw_uma >= UMA_SATURATION_THRESHOLD:
        raw_uma = round(UMA_SATURATION_THRESHOLD - 0.01, 4)
    new_uma = round(max(0.12, raw_uma), 4)
    new_brier = round(max(0.02, min(0.95, float(brier_score) + float(choice["brier_delta"]) + float(syn_b["brier_delta"]))), 4)
    score_delta = int(choice["score_delta"]) + int(syn_b["score_bonus"])

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "evaluator_role": "INDEPENDENT_SCENARIO_VERIFIER",
        "separation_of_concerns": True,
        "encounter_id": encounter_id,
        "choice_id": choice_id,
        "verdict": choice["verdict"],
        "new_hero_hp": new_hp,
        "new_uma_utilization": new_uma,
        "new_brier_score": new_brier,
        "score_delta": score_delta,
        "synergy_applied": synergy["synergy_id"] if choice["action_class"] != "TEMPTING_SHORTCUT" else "NONE",
        "receipt": {
            "claim": f"Encounter '{enc['title']}': {choice['label']}",
            "evidence": "FALSIFIED" if choice["verdict"] == "FALSIFIED" else "LOCAL-MEASURED",
            "authority": "INDEPENDENT_SCENARIO_VERIFIER",
            "invariant": f"{enc['broken_principle']} | HP={new_hp}/{VITAL_MAX_HP}, UMA={new_uma:.2f}<0.78",
            "falsifier": f"Bypassing {enc['broken_principle']} degrades Brier to {new_brier:.3f}",
            "verdict": choice["verdict"],
        },
    }
