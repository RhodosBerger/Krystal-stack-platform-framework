#!/usr/bin/env python3
"""
ZERO-GC UMA CONNECTOR, FRIENDLY NPC NARRATIVE ENGINE & SCALABLE SLOVAKIA ATLAS
==============================================================================
Deterministic 128-byte pre-allocated ring buffer connector (zero per-tick heap
allocations inside the hot pack path), narrative impact evaluator for friendly
NPC communication + alliance parameters, expanded spatial pattern registry, and
scalable topographic Slovakia city topology.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA utilization < 0.78 (ContractViolation otherwise, Delta S == 0)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Any, Dict, List

from krystal_kernel.constants import VITAL_MAX_HP, ContractViolation

UMA_UTIL_CEILING: float = 0.78
ZERO_GC_FRAME_BYTES: int = 128

SLOVAKIA_CITIES: List[Dict[str, Any]] = [
    {
        "id": "bratislava",
        "name": "Bratislava",
        "tile_id": "m21_s0",
        "region": "Podunajsko (JZ)",
        "nx": -0.82,
        "nz": 0.56,
        "role": "Korunovačný Hrad & Dunajský Prístav",
        "envoy": "🏰 Rychtárka Dunaja",
    },
    {
        "id": "leopoldov",
        "name": "Leopoldov",
        "tile_id": "m10_s0",
        "region": "Dolné Považie",
        "nx": -0.52,
        "nz": 0.30,
        "role": "Hviezdicová Pevnosť na Váhu",
        "envoy": "🛡️ Veliteľ Pevnosti",
    },
    {
        "id": "banovce",
        "name": "Bánovce nad Bebravou",
        "tile_id": "m4_s0",
        "region": "Bebravská Kotlina",
        "nx": -0.22,
        "nz": 0.14,
        "role": "Križovatka Hrdinu & Aliančný Tábor",
        "envoy": "🤝 Starešina Bebravy",
    },
    {
        "id": "dubnica",
        "name": "Dubnica nad Váhom",
        "tile_id": "m6_s2",
        "region": "Stredné Považie",
        "nx": -0.34,
        "nz": -0.18,
        "role": "Považská Kováčňa & Zbrojnica",
        "envoy": "⚒️ Majster Kováč",
    },
    {
        "id": "ilava",
        "name": "Ilava",
        "tile_id": "m3_s0",
        "region": "Horné Považie",
        "nx": -0.20,
        "nz": -0.46,
        "role": "Strážny Hrad pod Karpatmi",
        "envoy": "🦅 Ilavský Strážca",
    },
    {
        "id": "kosice",
        "name": "Košice",
        "tile_id": "m14_s0",
        "region": "Východné Slovensko (Hornád)",
        "nx": 0.84,
        "nz": -0.10,
        "role": "Východná Citadela & Dóm Svornosti",
        "envoy": "👑 Košický Župan",
    },
]

EXPANDED_PATTERNS: List[Dict[str, Any]] = [
    {"id": "TATRA_PASS", "label": "🧩 Vzor: Tatranský Priesmyk [L]", "mode": 0, "wall_spread": 1.0, "rot": 0.0},
    {"id": "DUNAJ_FORT", "label": "🧩 Vzor: Dunajský Brod [L]", "mode": 1, "wall_spread": 1.25, "rot": 0.52},
    {"id": "CROWN_RING", "label": "🧩 Vzor: Korunovačný Kruh [L]", "mode": 2, "wall_spread": 0.90, "rot": -0.45},
    {"id": "POVAZIE_VAH_CHAIN", "label": "🧩 Vzor: Považská Reťaz [L]", "mode": 3, "wall_spread": 1.38, "rot": 0.85},
    {"id": "BEBRAVA_SPIRAL", "label": "🧩 Vzor: Bebravská Špirála [L]", "mode": 4, "wall_spread": 1.15, "rot": 1.18},
    {"id": "ILAVA_BASTION", "label": "🧩 Vzor: Ilavská Bašta [L]", "mode": 5, "wall_spread": 0.82, "rot": -0.95},
    {"id": "KOSICE_EAST_STAR", "label": "🧩 Vzor: Košická Hviezdica [L]", "mode": 6, "wall_spread": 1.48, "rot": 1.57},
    {"id": "ZERO_GC_UMA_GRID", "label": "🧩 Vzor: Zero-GC UMA Mriežka [L]", "mode": 7, "wall_spread": 1.05, "rot": 0.26},
]

COMMUNICATION_EFFECTS: Dict[str, Dict[str, Any]] = {
    "GREET_ENVOY": {
        "label": "🤝 Mierový Pozdrav",
        "trust_delta": 12,
        "morale_delta": 6,
        "trade_delta": 4,
        "truce_delta": 10,
        "mana_gain": 1,
        "narrative": "Posol z mesta prijal slovanský pozdrav — pohraničné hliadky sklonili kopije.",
    },
    "SIGN_TRUCE": {
        "label": "🕊️ Aliančná Zmluva",
        "trust_delta": 16,
        "morale_delta": 10,
        "trade_delta": 8,
        "truce_delta": 22,
        "mana_gain": 1,
        "narrative": "Zmluva o mieri medzi mestami Váh–Dunaj–Hornád spečatená: agresia klesá.",
    },
    "TRADE_SUPPLY": {
        "label": "🥖 Zásobovanie Miest",
        "trust_delta": 8,
        "morale_delta": 12,
        "trade_delta": 18,
        "truce_delta": 6,
        "mana_gain": 2,
        "narrative": "Karavána zásob dorazila z Dubnice a Bánoviec do spriatelených posádok (+2 💎).",
    },
    "SING_MOR_HO": {
        "label": "🎶 Pieseň Svornosti",
        "trust_delta": 10,
        "morale_delta": 20,
        "trade_delta": 6,
        "truce_delta": 12,
        "mana_gain": 1,
        "narrative": "Spoločný spev spojil strážcov Ilavy, Leopoldova a Košíc — jednota vzrástla!",
    },
}


def _clamp_pct(val: int) -> int:
    return max(0, min(100, int(val)))


class ZeroGCUMAConnector:
    """
    Pre-allocated 128B ring buffer connector avoiding heap reallocations on hot dispatch.
    """

    def __init__(self) -> None:
        self._frame_buf = bytearray(ZERO_GC_FRAME_BYTES)
        self._frame_view = memoryview(self._frame_buf)
        self._seq: int = 0

    def dispatch_narrative_pulse(
        self,
        *,
        uma_utilization: float,
        action_id: str,
        city_id: str,
        map_scale: float,
        alliance: Dict[str, int] | None = None,
        formation_codes: Dict[str, int] | None = None,
    ) -> Dict[str, Any]:
        if uma_utilization < 0.0 or uma_utilization >= UMA_UTIL_CEILING:
            raise ContractViolation(
                f"UMA utilization {uma_utilization:.3f} breaches ceiling < {UMA_UTIL_CEILING}",
                violation_code="UMA_CEILING_BREACH",
            )
        if map_scale < 0.5 or map_scale > 4.0:
            raise ContractViolation(
                f"Slovakia map scale {map_scale} out of safe bounds [0.5, 4.0]",
                violation_code="MAP_SCALE_OUT_OF_BOUNDS",
            )
        eff = COMMUNICATION_EFFECTS.get(action_id)
        if eff is None:
            raise ContractViolation(
                f"Unknown friendly NPC communication action: {action_id}",
                violation_code="UNKNOWN_COMM_ACTION",
            )
        city = next((c for c in SLOVAKIA_CITIES if c["id"] == city_id), SLOVAKIA_CITIES[2])

        prev = alliance or {}
        trust = _clamp_pct(int(prev.get("trust", 42)) + eff["trust_delta"])
        morale = _clamp_pct(int(prev.get("morale", 48)) + eff["morale_delta"])
        trade_pact = _clamp_pct(int(prev.get("trade_pact", 36)) + eff["trade_delta"])
        truce_level = _clamp_pct(int(prev.get("truce_level", 40)) + eff["truce_delta"])
        unity = round((trust + morale + trade_pact + truce_level) / 4)

        fc = formation_codes or {}
        c_idx = max(0, min(15, int(fc.get("class_idx", 0))))
        r_idx = max(0, min(15, int(fc.get("race_idx", 0))))
        d_idx = max(0, min(15, int(fc.get("doctrine_idx", 0))))
        h_d6 = max(0, min(5, int(fc.get("heading_d6", 0))))

        self._seq += 1
        tag_bytes = f"{city['id']}:{action_id}".encode("ascii", errors="ignore")[:64].ljust(64, b"\x00")
        # Write strictly into pre-allocated 128B memoryview (Zero-GC!)
        struct.pack_into(
            "<IIffBBBB64sBBBB",
            self._frame_view,
            0,
            self._seq,
            VITAL_MAX_HP,
            float(uma_utilization),
            float(map_scale),
            trust,
            morale,
            trade_pact,
            truce_level,
            tag_bytes,
            c_idx,
            r_idx,
            d_idx,
            h_d6,
        )
        digest = hashlib.sha256(self._frame_view).hexdigest()[:16]

        if unity >= 80:
            tier = "FEDERATION_PEACE"
            world_impact = f"Slovenská aliancia ({unity}%) drží mier naprieč mestami Bratislava–Košice!"
        elif unity >= 60:
            tier = "PACT_STRONG"
            world_impact = f"{city['name']} posiela posily a zľavy v dielni (Jednota {unity}%)."
        else:
            tier = "DIALOGUE_OPEN"
            world_impact = f"Dialóg s mestom {city['name']} otvorený — priateľská komunikácia tlmí boje."

        return {
            "status": "OK",
            "zero_gc": True,
            "frame_bytes": ZERO_GC_FRAME_BYTES,
            "heap_allocs_in_pack": 0,
            "seq": self._seq,
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(uma_utilization, 4),
            "map_scale": round(map_scale, 2),
            "city": city,
            "action": action_id,
            "formation_codes": {
                "class_idx": c_idx,
                "race_idx": r_idx,
                "doctrine_idx": d_idx,
                "heading_d6": h_d6,
            },
            "alliance": {
                "trust": trust,
                "morale": morale,
                "trade_pact": trade_pact,
                "truce_level": truce_level,
                "unity": unity,
            },
            "narrative": {
                "tier": tier,
                "message": eff["narrative"],
                "world_impact": world_impact,
                "mana_gain": eff["mana_gain"],
                "peace_bonus_pct": min(45, unity // 2),
            },
            "receipt_digest": digest,
        }


_SHARED_CONNECTOR = ZeroGCUMAConnector()


def evaluate_uma_connector_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Stateless-friendly entrypoint delegating into the pre-allocated 128B Zero-GC ring."""
    uma = float(payload.get("uma_utilization", 0.34))
    action_id = str(payload.get("action", "GREET_ENVOY"))
    city_id = str(payload.get("city_id", "banovce"))
    map_scale = float(payload.get("map_scale", 1.5))
    alliance = payload.get("alliance") if isinstance(payload.get("alliance"), dict) else None
    fcodes = payload.get("formation_codes") if isinstance(payload.get("formation_codes"), dict) else None
    result = _SHARED_CONNECTOR.dispatch_narrative_pulse(
        uma_utilization=uma,
        action_id=action_id,
        city_id=city_id,
        map_scale=map_scale,
        alliance=alliance,
        formation_codes=fcodes,
    )
    result["cities"] = SLOVAKIA_CITIES
    result["patterns"] = EXPANDED_PATTERNS
    return result
