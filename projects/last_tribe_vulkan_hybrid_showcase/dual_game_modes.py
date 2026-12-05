#!/usr/bin/env python3
"""
KRYSTAL STACK // DUAL-MEANING GAME MODES & DEFERRED-PRICING TEASER ENGINE
==========================================================================
Implements a Dual-Plane Structured Schema coupling:
  - Plane A (Gameplay / Render(S)): 5 new tactical game modes + Demo Teasers
    for Sets & Skills reserved for the full version (deferred pricing).
  - Plane B (System Kernel / S): Three-Space SMEF mechanics, T5/T7/T12
    transitions, KSL Pass enforcement, and live telemetry probes.

Constitutional Invariants:
  - VITAL_MAX_HP == 6 (Pay-to-break-invariants strictly forbidden)
  - UMA < 0.78
  - Preview != Entitlement (Shadow preview yields campaign delta_s == 0)
  - Unauthorized full-version equip in DEMO raises ContractViolation (Delta S == 0)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.showcase_engine import (
    SovereignScenarioAndDlcHorizonEngine,
)

SCHEMA_PATH: Path = Path(__file__).resolve().parents[2] / "schemas" / "dual_game_modes.schema.json"

DUAL_GAME_MODES_SPEC: Dict[str, Any] = {
    "schema_version": "1.0.0",
    "constitutional_invariants": {
        "vital_max_hp": VITAL_MAX_HP,
        "uma_saturation_threshold": UMA_SATURATION_THRESHOLD,
        "render_ne_state": True,
        "proposer_ne_evaluator": True,
        "pay_to_break_invariants_allowed": False,
    },
    "modes": [
        {
            "mode_id": "SHADOW_PRECOGNITION",
            "plane_a_gameplay": {
                "title": "Tieňová Predtucha (Shadow Precognition)",
                "player_loop": "Pred ťahom sa zobrazia 2–3 ozveny budúcich pozícií; správny odhad spustí okamžitý protiútok.",
                "aggro_radius": 6,
                "win_condition": "Poraziť bossa so zachovaným HP <= 6 a nulovým neovereným zásahom.",
                "hud_badge": "🔮 Predtucha",
            },
            "plane_b_system_kernel": {
                "three_space_focus": "THREE_SPACE_FULL",
                "ksl_passes": [1, 3, 5],
                "transitions": ["T5_TOPOLOGY", "T12_RESIDUAL"],
                "verified_invariant": "ShadowState != AuthoritativeState; mismatch discards with Delta S == 0",
                "telemetry_signal": "speculation_evoi_and_t12_residual",
            },
            "entitlement_teaser": {
                "demo_access": "DEMO_FREE",
                "dlc_pack_ref": "DLC_00_BASE_CANONICAL_WAVE",
                "pricing_policy_ref": "PENDING_PRICING_POLICY",
                "teaser_item_id": "SKILL_CRYSTAL_PRECOGNITION_H6",
                "teaser_kind": "SKILL",
                "teaser_title": "Kryštálová Jasnozrivá Sonda (Horizont H=6)",
                "shadow_preview_allowed": True,
                "campaign_delta_s_on_preview": 0,
            },
        },
        {
            "mode_id": "LOST_HEAVEN_CONVOY",
            "plane_a_gameplay": {
                "title": "Noir Konvoj Štvrťami (Lost Heaven Convoy)",
                "player_loop": "Taktický presun zásob cez 5 štvrtí Lost Heaven s dynamickým prepínaním obchádzok.",
                "aggro_radius": 5,
                "win_condition": "Doručiť konvoj do Harbor Docks bez karanténneho zablokovania.",
                "hud_badge": "🌆 Noir Konvoj",
            },
            "plane_b_system_kernel": {
                "three_space_focus": "FEASIBILITY",
                "ksl_passes": [2, 4, 5],
                "transitions": ["T5_MCP_REROUTE", "T12_CIRCUIT_BREAKER"],
                "verified_invariant": "Quarantined(b, c) => b not in F(t); DecisionDebt prevents backup starvation",
                "telemetry_signal": "mcp_causal_cause_and_decision_debt",
            },
            "entitlement_teaser": {
                "demo_access": "DEMO_TEASER_PREVIEW",
                "dlc_pack_ref": "DLC_01_HORIZON_CROSSING_PACK",
                "pricing_policy_ref": "PENDING_PRICING_POLICY",
                "teaser_item_id": "SET_SALIERI_ARMORED_CONVOY",
                "teaser_kind": "SET",
                "teaser_title": "Set Pancierového Konvoja (Noir Edícia)",
                "shadow_preview_allowed": True,
                "campaign_delta_s_on_preview": 0,
            },
        },
        {
            "mode_id": "CHRONO_BLITZ_SCANOUT",
            "plane_a_gameplay": {
                "title": "Fázový Rytmus Záblesku (Chrono Blitz)",
                "player_loop": "Počas oslňujúcej fázy SCANOUT sú útoky blokované; hráč časuje údery do okna BLANKING.",
                "aggro_radius": 7,
                "win_condition": "Dokončiť 3 čisté údery v BLANKING okne bez prekročenia UMA < 0.78.",
                "hud_badge": "⚡ Fázový Blitz",
            },
            "plane_b_system_kernel": {
                "three_space_focus": "AUTHORITY",
                "ksl_passes": [4, 6],
                "transitions": ["T7_PHASE_MULTIPLEX", "R_PRE_GATE"],
                "verified_invariant": "KSPP-P3: Scanout * Compute == 0 and UMA < 0.78",
                "telemetry_signal": "t7_phase_compliance_and_uma_headroom",
            },
            "entitlement_teaser": {
                "demo_access": "DEMO_FREE",
                "dlc_pack_ref": "DLC_00_BASE_CANONICAL_WAVE",
                "pricing_policy_ref": "PENDING_PRICING_POLICY",
                "teaser_item_id": "SKILL_VBLANK_CHRONO_SHUTTER",
                "teaser_kind": "SKILL",
                "teaser_title": "Skill Chrono-Závierka VBlank",
                "shadow_preview_allowed": True,
                "campaign_delta_s_on_preview": 0,
            },
        },
        {
            "mode_id": "PARETO_LOADOUT_DRAFT",
            "plane_a_gameplay": {
                "title": "Alchýmia Výzbroje pod Tlakom (Pareto Draft)",
                "player_loop": "Draftovanie setov a artefaktov do 3D batohu (Čas, Pamäť, Energia) pred vlnou.",
                "aggro_radius": 4,
                "win_condition": "Zložiť najsilnejšiu kombináciu bez prekročenia jednej z 3 dimenzií rozpočtu.",
                "hud_badge": "⚖️ Pareto Draft",
            },
            "plane_b_system_kernel": {
                "three_space_focus": "PREFERENCE",
                "ksl_passes": [1, 2],
                "transitions": ["VECTOR_FEASIBILITY", "EXACT_KNAPSACK_RANK"],
                "verified_invariant": "VectorBudget = Feasibility (C <= B_phys), ScalarUtility = Preference ranking",
                "telemetry_signal": "knapsack_utility_and_budget_slack",
            },
            "entitlement_teaser": {
                "demo_access": "DEMO_TEASER_PREVIEW",
                "dlc_pack_ref": "DLC_02_SCHISM_ARCHIPELAGO_PACK",
                "pricing_policy_ref": "PENDING_PRICING_POLICY",
                "teaser_item_id": "SET_TATRA_PHALANX_AEGIS",
                "teaser_kind": "SET",
                "teaser_title": "Set Tatranskej Falangy (3D Dihedrálny Štít)",
                "shadow_preview_allowed": True,
                "campaign_delta_s_on_preview": 0,
            },
        },
        {
            "mode_id": "SOVEREIGN_AUDIT_TRIAL",
            "plane_a_gameplay": {
                "title": "Súd Kódexu & Falsifikácie (Audit Trial)",
                "player_loop": "Boss útočí falošnými sľubmi a poškodenými kartami; hráč víťazí odhalením podvodu.",
                "aggro_radius": 8,
                "win_condition": "Zachytiť všetky adversariálne ilúzie bez jediného priechodu neplatnej zmeny stavu.",
                "hud_badge": "🛡️ Súd Kódexu",
            },
            "plane_b_system_kernel": {
                "three_space_focus": "AUTHORITY",
                "ksl_passes": [1, 3, 5, 6],
                "transitions": ["ARTIFACT_GATE", "ACTUATION_PERMIT_NONCE"],
                "verified_invariant": "NaN/Inf/Swap/Replay -> ContractViolation; VITAL_MAX_HP == 6",
                "telemetry_signal": "adversarial_vectors_defeated_count",
            },
            "entitlement_teaser": {
                "demo_access": "FULL_VERSION_LOCKED",
                "dlc_pack_ref": "DLC_03_SOVEREIGN_OMNI_HORIZON",
                "pricing_policy_ref": "PENDING_PRICING_POLICY",
                "teaser_item_id": "GAUNTLET_OMNI_HORIZON_TRIAL",
                "teaser_kind": "GAUNTLET",
                "teaser_title": "Omni-Horizon Gauntlet (Plná verzia · Cena bude stanovená)",
                "shadow_preview_allowed": True,
                "campaign_delta_s_on_preview": 0,
            },
        },
    ],
}

MODE_INDEX: Dict[str, Dict[str, Any]] = {
    m["mode_id"]: m for m in DUAL_GAME_MODES_SPEC["modes"]
}
TEASER_INDEX: Dict[str, Dict[str, Any]] = {
    m["entitlement_teaser"]["teaser_item_id"]: m for m in DUAL_GAME_MODES_SPEC["modes"]
}


def validate_dual_modes_schema(spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Validates the Dual-Meaning Game Modes specification against constitutional invariants,
    schema structure, and trademark sovereignty (no bare `assert`).
    """
    target = spec or DUAL_GAME_MODES_SPEC
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    inv = target.get("constitutional_invariants", {})
    if inv.get("vital_max_hp") != VITAL_MAX_HP:
        raise ContractViolation("Dual-mode schema VITAL_MAX_HP != 6", violation_code="ERR_DM_HP")
    if float(inv.get("uma_saturation_threshold", 0.0)) != UMA_SATURATION_THRESHOLD:
        raise ContractViolation("Dual-mode schema UMA != 0.78", violation_code="ERR_DM_UMA")
    if inv.get("pay_to_break_invariants_allowed") is not False:
        raise ContractViolation(
            "Pay-to-break-invariants is constitutionally forbidden",
            violation_code="ERR_DM_PAY2WIN",
        )

    modes = target.get("modes", [])
    if len(modes) < 5:
        raise ContractViolation("Dual-mode schema requires at least 5 modes", violation_code="ERR_DM_COUNT")

    corpus_parts: List[str] = []
    for mode in modes:
        teaser = mode.get("entitlement_teaser", {})
        if int(teaser.get("campaign_delta_s_on_preview", -1)) != 0:
            raise ContractViolation(
                f"Preview in {mode.get('mode_id')} must keep campaign delta_s == 0",
                violation_code="ERR_DM_PREVIEW_LEAK",
            )
        corpus_parts.append(json.dumps(mode, ensure_ascii=False))

    tm_audit = SovereignScenarioAndDlcHorizonEngine.verify_trademark_sovereignty(" ".join(corpus_parts))
    if not tm_audit.get("sovereign_ip_clean"):
        raise ContractViolation("Trademark cleanliness failed in dual modes", violation_code="ERR_DM_IP")

    return {
        "status": "OK",
        "schema_title": schema["title"],
        "vital_max_hp": VITAL_MAX_HP,
        "mode_count": len(modes),
        "mode_ids": [m["mode_id"] for m in modes],
        "sovereign_ip_clean": True,
    }


def resolve_demo_teaser_action(
    *,
    teaser_item_id: str,
    action: str = "shadow_preview",
    owned_dlc_packs: Optional[List[str]] = None,
    uma_utilization: float = 0.34,
    interest_counter: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Handles demo teaser interaction (`shadow_preview` vs `equip_campaign`):
      - `shadow_preview`: Allowed in ShadowState (`TEASER_PREVIEW_ONLY`, campaign `delta_s == 0`)
        and records passive demand interest for future pricing policy.
      - `equip_campaign`: Blocked with ContractViolation (`Delta S == 0`) unless the required
        `dlc_pack_ref` is present in `owned_dlc_packs` (or tier is `DEMO_FREE`).
    """
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"UMA saturation {uma_utilization:.3f} >= {UMA_SATURATION_THRESHOLD}; Delta S = 0",
            violation_code="ERR_DM_UMA_VETO",
        )
    if teaser_item_id not in TEASER_INDEX:
        raise ContractViolation(f"Unknown teaser item '{teaser_item_id}'", violation_code="ERR_DM_TEASER_ID")

    mode = TEASER_INDEX[teaser_item_id]
    teaser = mode["entitlement_teaser"]
    owned = set(owned_dlc_packs or ["DLC_00_BASE_CANONICAL_WAVE"])
    req_dlc = teaser["dlc_pack_ref"]
    is_entitled = (teaser["demo_access"] == "DEMO_FREE") or (req_dlc in owned)

    if action == "equip_campaign":
        if not is_entitled:
            raise ContractViolation(
                f"Demo guard: '{teaser_item_id}' requires full-version pack '{req_dlc}' (pricing={teaser['pricing_policy_ref']}); Delta S = 0",
                violation_code="ERR_DM_ENTITLEMENT_LOCKED",
            )
        return {
            "status": "OK",
            "disposition": "EQUIPPED_AUTHORITATIVE",
            "mode_id": mode["mode_id"],
            "teaser_item_id": teaser_item_id,
            "vital_max_hp": VITAL_MAX_HP,
            "campaign_delta_s": 1,
        }

    if action != "shadow_preview":
        raise ContractViolation(f"Unsupported teaser action '{action}'", violation_code="ERR_DM_ACTION")

    if not teaser["shadow_preview_allowed"]:
        raise ContractViolation("Shadow preview disabled for item", violation_code="ERR_DM_NO_PREVIEW")

    if interest_counter is not None:
        interest_counter[teaser_item_id] = interest_counter.get(teaser_item_id, 0) + 1

    return {
        "status": "OK",
        "disposition": "TEASER_PREVIEW_ONLY",
        "mode_id": mode["mode_id"],
        "plane_a_title": mode["plane_a_gameplay"]["title"],
        "plane_b_focus": mode["plane_b_system_kernel"]["three_space_focus"],
        "plane_b_invariant": mode["plane_b_system_kernel"]["verified_invariant"],
        "teaser_item_id": teaser_item_id,
        "teaser_title": teaser["teaser_title"],
        "pricing_policy_ref": teaser["pricing_policy_ref"],
        "required_dlc_pack": req_dlc,
        "campaign_delta_s": 0,
        "vital_max_hp": VITAL_MAX_HP,
        "interest_count": interest_counter.get(teaser_item_id, 1) if interest_counter is not None else 1,
    }
