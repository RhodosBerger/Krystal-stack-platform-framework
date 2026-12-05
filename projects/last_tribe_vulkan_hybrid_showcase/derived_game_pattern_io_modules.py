"""
KRYSTAL-STACK PATH GAME // DERIVED GAME-PATTERN I/O MODULES & ALTERNATIVE GAMEPLAY SYSTEMS
===========================================================================================
Derives four new input/output game-pattern modules directly from existing `krystal_kernel`
subsystems (`cartesian_hex_hsl_grid`, `audiovisual_graph_diagnostics`,
`augmented_spatial_socket_engine`, `adrenalin_design_and_unique_sentence_compiler`)
and defines four intense alternative gameplay & surface mechanics systems inspired by modular
tactical card-arena skirmishes (e.g. reactive interrupt windows, modular arena plates,
asymmetric tribe synergies).

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (delta_s == 0 on veto)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation


HEX_SECTORS_6: List[str] = [
    "0x10_RED_EMBER",
    "0x20_AMBER_GOLD",
    "0x30_EMERALD_BIO",
    "0x40_CYAN_CRYSTAL",
    "0x50_SAPPHIRE_VOID",
    "0x60_AMETHYST_AETHER",
]


ALTERNATIVE_GAMEPLAY_SYSTEMS: Dict[str, Dict[str, Any]] = {
    "ARENA_REACTIVE_SKIRMISH": {
        "system_id": "ARENA_REACTIVE_SKIRMISH",
        "title": "Reakčná Aréna (Obrana & Úhyb na Čas)",
        "inspiration": "Okamžitá reakčná obrana a úhyb nad modulárnou arénou v ťahoch",
        "surface_rule": "Každý protiútok AI spúšťa časové okno pre Perfektné Odrazenie (0 dmg) alebo Úhyb.",
        "intensity_boost": "Adrenalínový parry prstenec + harmonický tón + okamžitý proti-impulz.",
        "min_timing_window_ms": 650,
    },
    "OHM_CONDUIT_SURGE": {
        "system_id": "OHM_CONDUIT_SURGE",
        "title": "Vodivé Plochy & Reťazové Výboje (Ohm Surge)",
        "inspiration": "Ohmov zákon priamo na doske: nízky odpor plochy vedie reťazový blesk medzi hexami",
        "surface_rule": "Útok na hex s R <= 1.0 Ω preskočí reťazovo na susedné vodivé hexy (+1 reťazový zásah).",
        "intensity_boost": "Vysokofrekvenčné oblúkové blesky spájajúce 2–3 susedné plochy.",
        "min_timing_window_ms": 0,
    },
    "SEISMIC_SHIFTING_PLATES": {
        "system_id": "SEISMIC_SHIFTING_PLATES",
        "title": "Seizmické Plošiny & Portálové Prepojenia",
        "inspiration": "Modulárne dieliky arény sa dvíhajú, klesajú a portál m4_s0 prenáša na zrkadlový sektor",
        "surface_rule": "Vyvýšený hex dáva +1 poškodenie z výšky; vstup na portál m4_s0 umožní skok na opačný okraj.",
        "intensity_boost": "Dynamická zmena elevácie pri každom dopade mortáru a otras kamery.",
        "min_timing_window_ms": 0,
    },
    "PORTAL_DOMINION_BLITZ": {
        "system_id": "PORTAL_DOMINION_BLITZ",
        "title": "Dominion Portálu & Combo Overdrive",
        "inspiration": "Kontrola stredového bodu / vlajky kombinovaná s reťazením kariet v jednom ťahu",
        "surface_rule": "Obsadenie centrálneho portálu nabíja Dominion body (0/5) a násobí combo zásahy (1.5×).",
        "intensity_boost": "Plný overdrive bullet-time + rýchle nabíjanie expanzných segmentov mapy.",
        "min_timing_window_ms": 500,
    },
}


class HexHslSpectrumPatternIO:
    """
    Derived from `krystal_kernel/cartesian_hex_hsl_grid.py`.
    Input: axial (q, r), elevation, wave_psi -> Output: quantized 6-sector HSL descriptor + sRGB.
    """

    @staticmethod
    def transform(q: int, r: int, elevation: float = 0.0, wave_psi: float = 0.12) -> Dict[str, Any]:
        angle = (math.atan2(float(r), float(q if q != 0 or r != 0 else 1)) + math.pi) / (2.0 * math.pi)
        hue_deg = (angle * 360.0 + wave_psi * 240.0 + elevation * 45.0) % 360.0
        sector_idx = min(VITAL_MAX_HP - 1, int(hue_deg // 60.0))
        sat = max(0.25, min(0.95, 0.72 - abs(q + r) * 0.04))
        light = max(0.20, min(0.85, 0.48 + elevation * 0.15))

        c = (1.0 - abs(2.0 * light - 1.0)) * sat
        x = c * (1.0 - abs((hue_deg / 60.0) % 2.0 - 1.0))
        m = light - c / 2.0
        h6 = hue_deg / 60.0
        if h6 < 1:
            rp, gp, bp = c, x, 0.0
        elif h6 < 2:
            rp, gp, bp = x, c, 0.0
        elif h6 < 3:
            rp, gp, bp = 0.0, c, x
        elif h6 < 4:
            rp, gp, bp = 0.0, x, c
        elif h6 < 5:
            rp, gp, bp = x, 0.0, c
        else:
            rp, gp, bp = c, 0.0, x

        ri, gi, bi = int((rp + m) * 255), int((gp + m) * 255), int((bp + m) * 255)
        return {
            "source_module": "krystal_kernel.cartesian_hex_hsl_grid",
            "sector_id": HEX_SECTORS_6[sector_idx],
            "hue_deg": round(hue_deg, 2),
            "saturation": round(sat, 3),
            "lightness": round(light, 3),
            "srgb_hex": f"#{ri:02x}{gi:02x}{bi:02x}",
        }


class ReactiveInterruptTimingPatternIO:
    """
    Derived from `krystal_kernel/audiovisual_graph_diagnostics.py` (hysteresis / deadline timing gates).
    Input: reaction_ms, incoming_dmg, uma -> Output: PARRY / DODGE / HIT + audio synth pitch.
    """

    @staticmethod
    def evaluate_interrupt(
        *,
        reaction_ms: float,
        incoming_dmg: int,
        uma_utilization: float = 0.34,
        vital_hp: int = VITAL_MAX_HP,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation(
                f"Interrupt vetoed by UMA={uma_utilization} >= {UMA_SATURATION_THRESHOLD}",
                violation_code="ERR_INTERRUPT_UMA",
            )
        if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
            raise ContractViolation("vital_hp out of contract", violation_code="ERR_INTERRUPT_HP")

        if reaction_ms <= 220.0:
            grade, mult, audio_hz = "PERFECT_PARRY", 0.0, 880
        elif reaction_ms <= 520.0:
            grade, mult, audio_hz = "DEFLECT_DODGE", 0.5, 587
        else:
            grade, mult, audio_hz = "DIRECT_HIT", 1.0, 196

        net_dmg = max(0, int(math.floor(incoming_dmg * mult)))
        if vital_hp > 1:
            net_dmg = min(net_dmg, vital_hp - 1)
        return {
            "source_module": "krystal_kernel.audiovisual_graph_diagnostics",
            "interrupt_grade": grade,
            "reaction_ms": round(reaction_ms, 1),
            "incoming_dmg": incoming_dmg,
            "net_damage": net_dmg,
            "resulting_hp": max(0, vital_hp - net_dmg),
            "harmonic_audio_hz": audio_hz,
            "vital_max_hp": VITAL_MAX_HP,
        }


class SpatialFieldSurfacePatternIO:
    """
    Derived from `krystal_kernel/augmented_spatial_socket_engine.py`.
    Maps tile coordinates and active alternative gameplay system into dynamic tile physics outputs.
    """

    @staticmethod
    def evaluate_surface(
        *,
        system_id: str,
        q: int,
        r: int,
        biome: str,
        turn_index: int = 1,
    ) -> Dict[str, Any]:
        if system_id not in ALTERNATIVE_GAMEPLAY_SYSTEMS:
            raise ContractViolation(f"Unknown gameplay system '{system_id}'", violation_code="ERR_GAMEPLAY_SYS")

        resistance = 1.5 if biome in ("BARRENS", "GLACIER") else 0.5 if (q == 0 and r == 0) else 1.0
        elevation_shift = 0.0
        conductive_chain = False
        portal_hop_target = None

        if system_id == "SEISMIC_SHIFTING_PLATES":
            elevation_shift = round(0.45 * math.sin((q * 1.3 + r * 0.9 + turn_index) * 0.8), 3)
            if q == 0 and r == 0:
                portal_hop_target = "m5_s0"
        elif system_id == "OHM_CONDUIT_SURGE":
            conductive_chain = resistance <= 1.0
        elif system_id == "PORTAL_DOMINION_BLITZ" and q == 0 and r == 0:
            portal_hop_target = "DOMINION_CAPTURE_CORE"

        return {
            "source_module": "krystal_kernel.augmented_spatial_socket_engine",
            "system_id": system_id,
            "resistance_ohms": resistance,
            "elevation_delta": elevation_shift,
            "high_ground_bonus": 1 if elevation_shift >= 0.25 else 0,
            "conductive_chain_active": conductive_chain,
            "portal_socket": portal_hop_target,
        }


class MomentumSurgeTelemetryIO:
    """
    Derived from `krystal_kernel/adrenalin_design_and_unique_sentence_compiler.py`.
    Input: combo_chain, player_hp, frame_time_ms -> Output: surge multiplier, FX gain, Slovak callout.
    """

    @staticmethod
    def compute_surge(
        *,
        combo_chain: int,
        player_hp: int = VITAL_MAX_HP,
        frame_time_ms: float = 16.6,
    ) -> Dict[str, Any]:
        if player_hp < 0 or player_hp > VITAL_MAX_HP:
            raise ContractViolation("Invalid player_hp", violation_code="ERR_SURGE_HP")
        low_hp_adrenaline = 0.35 if player_hp <= 2 else 0.0
        surge = round(min(2.25, 1.0 + combo_chain * 0.25 + low_hp_adrenaline), 2)
        shake_px = round(min(12.0, combo_chain * 2.1 + (4.0 if player_hp <= 2 else 0.0)), 1)
        callout = (
            f"ADRENALÍN ×{surge:.2f}: Reťaz {combo_chain} úkonov pod {frame_time_ms:.1f} ms pri VITAL_MAX_HP={player_hp}/6!"
        )
        return {
            "source_module": "krystal_kernel.adrenalin_design_and_unique_sentence_compiler",
            "surge_multiplier": surge,
            "screen_shake_px": shake_px,
            "adrenaline_border_active": player_hp <= 2 or combo_chain >= 3,
            "sk_combat_callout": callout,
        }


def evaluate_all_derived_pattern_io(
    *,
    system_id: str = "ARENA_REACTIVE_SKIRMISH",
    q: int = 0,
    r: int = 0,
    biome: str = "TOXIC_SWAMP",
    reaction_ms: float = 190.0,
    incoming_dmg: int = 2,
    combo_chain: int = 2,
    player_hp: int = 6,
    wave_psi: float = 0.14,
    uma_utilization: float = 0.34,
) -> Dict[str, Any]:
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "active_gameplay_system": ALTERNATIVE_GAMEPLAY_SYSTEMS.get(system_id)
        or ALTERNATIVE_GAMEPLAY_SYSTEMS["ARENA_REACTIVE_SKIRMISH"],
        "available_gameplay_systems": ALTERNATIVE_GAMEPLAY_SYSTEMS,
        "hsl_chroma_io": HexHslSpectrumPatternIO.transform(q=q, r=r, elevation=0.2, wave_psi=wave_psi),
        "reactive_interrupt_io": ReactiveInterruptTimingPatternIO.evaluate_interrupt(
            reaction_ms=reaction_ms,
            incoming_dmg=incoming_dmg,
            uma_utilization=uma_utilization,
            vital_hp=player_hp,
        ),
        "spatial_surface_io": SpatialFieldSurfacePatternIO.evaluate_surface(
            system_id=system_id, q=q, r=r, biome=biome
        ),
        "momentum_surge_io": MomentumSurgeTelemetryIO.compute_surge(
            combo_chain=combo_chain, player_hp=player_hp
        ),
    }
