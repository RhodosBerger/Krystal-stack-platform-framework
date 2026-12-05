#!/usr/bin/env python3
"""
KRYSTAL STACK // PURPOSEFUL ARTIFACT FORGE FRAMEWORK
====================================================
Autonomously synthesizes, audits, and persists purposeful game artifacts linking
epistemic theory verification with 3D WebGL2 orbital geometry and Best-Practices
Codex combat modifiers:
  - Strict Separation of Concerns: PROPOSER creates PATTERN_CANDIDATE;
    INDEPENDENT_FORGE_VERIFIER evaluates Brier, UMA headroom & SHA-256 provenance.
  - Constitutional Invariants: VITAL_MAX_HP == 6, UMA < 0.78, Delta S == 0 on veto.
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.experimental_theory_aggregator import (
    TEST_CYCLES,
    TEST_METHODOLOGIES,
    evaluate_template_cycle,
)

SHOWCASE_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_VAULT: Path = SHOWCASE_ROOT / "storage" / "forged_artifacts_vault.jsonl"

PURPOSE_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "SURVIVAL_SHIELDING": {
        "purpose_id": "SURVIVAL_SHIELDING",
        "label": "Symetria Prežitia (Noether VITAL_MAX_HP==6)",
        "codex_bonus": {"heal_on_equip": 1, "shield_turn_one": True, "dmg_bonus": 0, "uma_offset": -0.02, "cdt_bonus": 0},
        "v2_bonus": {"dmg_delta": 0, "heal_delta": 1},
        "mapped_template": "EXT_T1_MANIFOLD_AEGIS",
    },
    "CONFLICT_RESOLUTION": {
        "purpose_id": "CONFLICT_RESOLUTION",
        "label": "Rozlíšenie Rozporov (CDT Izolácia)",
        "codex_bonus": {"heal_on_equip": 0, "shield_turn_one": False, "dmg_bonus": 0, "uma_offset": -0.02, "cdt_bonus": 25},
        "v2_bonus": {"dmg_delta": 1, "heal_delta": 0},
        "mapped_template": "EXT_T3_UMA_SWARM_ARC",
    },
    "UMA_THERMAL_STEWARD": {
        "purpose_id": "UMA_THERMAL_STEWARD",
        "label": "Strážca Zbernice UMA (<0.78 & 12F Tieň)",
        "codex_bonus": {"heal_on_equip": 0, "shield_turn_one": False, "dmg_bonus": 0, "uma_offset": -0.08, "cdt_bonus": 10},
        "v2_bonus": {"dmg_delta": 0, "heal_delta": 1},
        "mapped_template": "EXT_T1_MANIFOLD_AEGIS",
    },
    "TACTICAL_ENCIRCLEMENT": {
        "purpose_id": "TACTICAL_ENCIRCLEMENT",
        "label": "Dihedrálny Taktický Úder (D6 Obkľúčenie)",
        "codex_bonus": {"heal_on_equip": 0, "shield_turn_one": False, "dmg_bonus": 1, "uma_offset": 0.0, "cdt_bonus": 0},
        "v2_bonus": {"dmg_delta": 1, "heal_delta": 0},
        "mapped_template": "EXT_T2_DIHEDRAL_ECHO",
    },
    "ANTI_PROMOTION_GATE": {
        "purpose_id": "ANTI_PROMOTION_GATE",
        "label": "Brána Proti Falošnej Istote (EXPLORE != VERIFY)",
        "codex_bonus": {"heal_on_equip": 1, "shield_turn_one": True, "dmg_bonus": 1, "uma_offset": -0.03, "cdt_bonus": 15},
        "v2_bonus": {"dmg_delta": 1, "heal_delta": 1},
        "mapped_template": "EXT_T4_SLOVAK_COVENANT",
    },
}

GEOMETRY_BLUEPRINTS: Dict[str, Dict[str, Any]] = {
    "OCTAHEDRON_HALO": {"shape": "octahedron", "color_hex": "#38bdf8", "spin_speed": 1.6, "radius": 0.34},
    "BIPYRAMID_PRISM": {"shape": "bipyramid", "color_hex": "#a855f7", "spin_speed": 2.1, "radius": 0.32},
    "DOUBLE_GYRO_TORUS": {"shape": "torus", "color_hex": "#2dd4bf", "spin_speed": 2.5, "radius": 0.38},
    "HEX_STAR_RING": {"shape": "hex_ring", "color_hex": "#fbbf24", "spin_speed": 1.8, "radius": 0.40},
    "DODECAHEDRON_CORE": {"shape": "dodecahedron", "color_hex": "#a3e635", "spin_speed": 1.4, "radius": 0.35},
}

CANONICAL_GAME_ARTIFACTS: List[Dict[str, Any]] = [
    {
        "artifact_id": "ART_NOETHER_SHIELD_SIGIL",
        "name": "Sigil Noetherovej Symetrie",
        "purpose_id": "SURVIVAL_SHIELDING",
        "geometry_id": "OCTAHEDRON_HALO",
        "tribe_affinity": "BRALNI",
        "epistemic_status": "FORGED_WITH_SCOPE",
        "brier_score": 0.142,
        "falsifier": "hero_hp > 6 or unshielded invalid delta",
    },
    {
        "artifact_id": "ART_CAUSAL_CDT_PRISM",
        "name": "Hranol Najlacnejšieho Testu (CDT)",
        "purpose_id": "CONFLICT_RESOLUTION",
        "geometry_id": "BIPYRAMID_PRISM",
        "tribe_affinity": "VILI_MAGOVIA",
        "epistemic_status": "FORGED_WITH_SCOPE",
        "brier_score": 0.158,
        "falsifier": "Averaging conflicting cycle outcomes instead of CDT probe",
    },
    {
        "artifact_id": "ART_CHRONO_SHADOW_GYROSCOPE",
        "name": "Gyroskop Fázového Tieňa 12F",
        "purpose_id": "UMA_THERMAL_STEWARD",
        "geometry_id": "DOUBLE_GYRO_TORUS",
        "tribe_affinity": "PODOLANCI",
        "epistemic_status": "FORGED_WITH_SCOPE",
        "brier_score": 0.135,
        "falsifier": "UMA >= 0.78 or 12-frame upscale oscillation",
    },
    {
        "artifact_id": "ART_DIHEDRAL_FLANK_COMPASS",
        "name": "Dihedrálny Kompas D6",
        "purpose_id": "TACTICAL_ENCIRCLEMENT",
        "geometry_id": "HEX_STAR_RING",
        "tribe_affinity": "HORALI",
        "epistemic_status": "FORGED_WITH_SCOPE",
        "brier_score": 0.149,
        "falsifier": "Mirror-turn rotation collides with blocked hex",
    },
    {
        "artifact_id": "ART_PROVENANCE_SEAL_CORE",
        "name": "Pečať Proveniencie SHA-256",
        "purpose_id": "ANTI_PROMOTION_GATE",
        "geometry_id": "DODECAHEDRON_CORE",
        "tribe_affinity": "BRALNI",
        "epistemic_status": "FORGED_WITH_SCOPE",
        "brier_score": 0.128,
        "falsifier": "Self-certified output promoted without verifier receipt",
    },
]


def _hydrate_artifact(raw: Dict[str, Any]) -> Dict[str, Any]:
    purpose = PURPOSE_DEFINITIONS[raw["purpose_id"]]
    geom = GEOMETRY_BLUEPRINTS[raw["geometry_id"]]
    payload_str = f"{raw['artifact_id']}:{raw['purpose_id']}:{raw['geometry_id']}:{raw.get('tribe_affinity', 'HORALI')}"
    digest = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()[:16]
    return {
        **raw,
        "purpose_label": purpose["label"],
        "codex_bonus": dict(purpose["codex_bonus"]),
        "v2_bonus": dict(purpose["v2_bonus"]),
        "geometry_spec": dict(geom),
        "provenance_digest": raw.get("provenance_digest", digest),
    }


def list_forged_artifacts(vault_file: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return canonical certified artifacts plus persisted custom forged artifacts."""
    items = [_hydrate_artifact(a) for a in CANONICAL_GAME_ARTIFACTS]
    target = vault_file or DEFAULT_ARTIFACT_VAULT
    if target.is_file():
        for line in target.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
                if parsed.get("purpose_id") in PURPOSE_DEFINITIONS and parsed.get("geometry_id") in GEOMETRY_BLUEPRINTS:
                    items.append(_hydrate_artifact(parsed))
            except ValueError:
                continue
    return items


def synthesize_and_audit_artifact(
    *,
    name: str,
    purpose_id: str,
    geometry_id: str,
    tribe_affinity: str = "HORALI",
    cycle: str = "CYCLE_THERMAL_HYSTERESIS_12F",
    methodology: str = "CDT_ABLATION",
    uma_utilization: float = 0.32,
    vital_hp: int = VITAL_MAX_HP,
    persist: bool = True,
    vault_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Two-stage Purposeful Artifact Forge:
      1. PROPOSER constructs unvalidated PATTERN_CANDIDATE.
      2. INDEPENDENT_FORGE_VERIFIER runs deterministic cycle gate & assigns status.
    """
    if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
        raise ContractViolation(f"vital_hp={vital_hp} violates VITAL_MAX_HP={VITAL_MAX_HP}", violation_code="ERR_FORGE_HP")
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA={uma_utilization:.3f} breaches ceiling < {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_FORGE_UMA",
        )
    if purpose_id not in PURPOSE_DEFINITIONS:
        raise ContractViolation(f"Unknown artifact purpose '{purpose_id}'", violation_code="ERR_FORGE_PURPOSE")
    if geometry_id not in GEOMETRY_BLUEPRINTS:
        raise ContractViolation(f"Unknown artifact geometry '{geometry_id}'", violation_code="ERR_FORGE_GEOMETRY")
    if cycle not in TEST_CYCLES or methodology not in TEST_METHODOLOGIES:
        raise ContractViolation("Invalid cycle or methodology for artifact audit", violation_code="ERR_FORGE_PROBE")

    clean_name = str(name).strip()[:48] or f"Artefakt {purpose_id.split('_')[0]}"
    purpose = PURPOSE_DEFINITIONS[purpose_id]
    mapped_tpl = purpose["mapped_template"]

    # Stage 1: Proposer builds candidate
    cand_hash = hashlib.sha256(f"{clean_name}:{purpose_id}:{geometry_id}:{cycle}:{methodology}".encode("utf-8")).hexdigest()[:10]
    candidate = {
        "artifact_id": f"ART_FORGED_{cand_hash.upper()}",
        "name": clean_name,
        "purpose_id": purpose_id,
        "geometry_id": geometry_id,
        "tribe_affinity": str(tribe_affinity or "HORALI"),
        "initial_status": "PATTERN_CANDIDATE",
        "proposer_role": "ARTIFACT_SYNTHESIS_PROPOSER",
    }

    # Stage 2: Separate verifier audits candidate against experimental cycle theory
    agg_purpose = "SURVIVAL_SHIELDING" if purpose_id not in ("CONFLICT_RESOLUTION", "TACTICAL_ENCIRCLEMENT") else (
        "BURST_CALIBRATION" if purpose_id == "CONFLICT_RESOLUTION" else "FLANK_ARMOR_BREAK"
    )
    eval_res = evaluate_template_cycle(
        template_id=mapped_tpl,
        cycle=cycle,
        methodology=methodology,
        purpose=agg_purpose,
        uma_utilization=uma_utilization,
    )

    verdict = "FORGED_WITH_SCOPE" if eval_res["passed_gate"] else "QUARANTINED_CONFLICT"
    forged = _hydrate_artifact(
        {
            "artifact_id": candidate["artifact_id"],
            "name": clean_name,
            "purpose_id": purpose_id,
            "geometry_id": geometry_id,
            "tribe_affinity": candidate["tribe_affinity"],
            "epistemic_status": verdict,
            "brier_score": eval_res["brier_score"],
            "pass_rate": eval_res["pass_rate"],
            "falsifier": f"Brier > 0.30 or UMA >= {UMA_SATURATION_THRESHOLD} under {methodology}",
            "proposer_role": candidate["proposer_role"],
            "evaluator_role": eval_res["evaluator_role"],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )

    if persist and verdict == "FORGED_WITH_SCOPE":
        target = vault_file or DEFAULT_ARTIFACT_VAULT
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(forged, ensure_ascii=False) + "\n")

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "uma_utilization": round(uma_utilization, 4),
        "artifact": forged,
        "separation_of_concerns": forged["proposer_role"] != forged["evaluator_role"],
    }
