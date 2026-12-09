#!/usr/bin/env python3
"""
CONTENT LIB 1 // AFFILIATE & PARTNER FUNNEL CONTENT LIBRARY
===========================================================
Synthesizes node-aware monetization, SaaS comparison, verified benchmark
proof cards, and UTM-tracked CTA blocks from geometric ring coordinates.
Zero bare `assert` statements.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation

AFFILIATE_OFFER_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "offer_id": "AFF_INDIE_PRO",
        "tier_label": "Indie Pro",
        "price_tag": "EUR 19 / mo",
        "commission_pct": 25,
        "cta_label": "Deploy Indie Telemetry Kit",
        "utm_slug": "indie-pro-uma-shield",
        "proof_metric": "UMA < 0.78 guard + 6-HP invariant lock",
        "evidence_tag": "SUPPORTED_WITH_SCOPE",
        "affiliate_hook": "Zero-reflow HUD kit & Win32 telemetry starter for solo engines",
    },
    {
        "offer_id": "AFF_KATG_CNC",
        "tier_label": "KATG CNC Edge",
        "price_tag": "$249 / mo",
        "commission_pct": 20,
        "cta_label": "Unlock Industrial Motion Pack",
        "utm_slug": "katg-cnc-deterministic",
        "proof_metric": "128B aligned SPSC IPC frame contracts",
        "evidence_tag": "LOCAL-MEASURED",
        "affiliate_hook": "Deterministic hardware-loop scheduler for robotics & CAD nodes",
    },
    {
        "offer_id": "AFF_CRYSTAL_SEC",
        "tier_label": "CrystalSec Audit",
        "price_tag": "$499 / mo",
        "commission_pct": 30,
        "cta_label": "Run Epistemic Security Gate",
        "utm_slug": "crystalsec-z3-audit",
        "proof_metric": "Arrhenius <= 75.0 C veto + Z3 SAT heuristics",
        "evidence_tag": "VERIFIED_WITH_SCOPE",
        "affiliate_hook": "Formal delta-S=0 veto firewall for high-throughput AI clusters",
    },
    {
        "offer_id": "AFF_ENTERPRISE_CORE",
        "tier_label": "Enterprise Studio License",
        "price_tag": "Custom SLA",
        "commission_pct": 15,
        "cta_label": "Request Multi-Plane Cluster Build",
        "utm_slug": "enterprise-multiplane-sla",
        "proof_metric": "Ubuntu VirtOS WSL2 + OpenVINO 2026.4.1 bridge",
        "evidence_tag": "SUPPORTED_WITH_SCOPE",
        "affiliate_hook": "Dedicated Vulkan USM + CPU/GPU thermal throttling federation",
    },
)

FUNNEL_CARD_ANGLES: Tuple[str, ...] = (
    "ROI Comparison Slab",
    "Verified Telemetry Proof Card",
    "Partner RevShare Escalator",
    "Zero-Reflow Conversion CTA",
)


def synthesize_affiliate_funnel_node(
    *,
    index: int,
    context_ring: int,
    context_topic: str,
    hex_q: int,
    hex_r: int,
    phi_ratio: float,
    uma_utilization: float,
    vital_hp: int,
    expansion_hint: str,
) -> Dict[str, Any]:
    """Build an affiliate/funnel UI content block bound to a layout node."""
    if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
        raise ContractViolation(
            f"vital_hp={vital_hp} violates VITAL_MAX_HP == {VITAL_MAX_HP}",
            violation_code="ERR_AFF_LIB_VITAL_HP",
        )
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"uma_utilization={uma_utilization} >= {UMA_SATURATION_THRESHOLD}",
            violation_code="ERR_AFF_LIB_UMA",
        )
    offer = AFFILIATE_OFFER_CATALOG[index % len(AFFILIATE_OFFER_CATALOG)]
    angle = FUNNEL_CARD_ANGLES[index % len(FUNNEL_CARD_ANGLES)]
    est_commission = (
        f"Est. {offer['commission_pct']}% rev-share"
        if offer["tier_label"] != "Enterprise Studio License"
        else "15% Enterprise finder share"
    )
    return {
        "library_id": "affiliate_funnel_lib",
        "content_kind": "affiliate",
        "card_archetype": angle,
        "title": f"{offer['tier_label']} · {angle}",
        "subtitle": f"{offer['price_tag']} · {est_commission} · Ring {context_ring}",
        "body": (
            f"{offer['affiliate_hook']}. Anchored at hex ({hex_q},{hex_r}) "
            f"phi={phi_ratio:.2f} for topic '{context_topic}'."
        ),
        "cta_label": offer["cta_label"],
        "utm_ref": f"?ref=krystal-{offer['utm_slug']}-r{context_ring}-h{hex_q}_{hex_r}",
        "badge": offer["proof_metric"],
        "evidence_status": offer["evidence_tag"],
        "context_expansion_hook": expansion_hint,
        "structured_fields": {
            "offer_id": offer["offer_id"],
            "commission_pct": offer["commission_pct"],
            "funnel_stage": ("AWARENESS", "PROOF", "OFFER", "CLOSE")[index % 4],
        },
    }
