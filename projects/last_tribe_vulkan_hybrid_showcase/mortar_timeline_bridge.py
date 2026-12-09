#!/usr/bin/env python3
"""
KRYSTAL STACK // MORTAR RANGE <-> SHORTCUT TIMELINE SYNCHRONIZED BRIDGE
=======================================================================
Connects goniometric mortar ballistics (`HexStepwiseMortarBenchmarkTemplate`
on the 37-hex axial board, `sin(2*theta) = g*R / v^2`, `max_range_m = v^2 / g`,
parabolic `flight_time_s`) directly to the Shortcut Asset Timeline
(`compose_asset_timeline`) and Possibility Autoconfigurator.

Contracts:
  - Enforces 37-hex `AxialHexCoord` bounds (`HEX_GRID_RADIUS == 3`) and ballistic range lock
    (`range_m <= max_theoretical_range_m` -> else `ContractViolation` / `Delta S == 0`).
  - Maps timeline progress [0, 1] onto exact parabolic arc altitude/distance
    samples and marks every keyframe's physical hex coordinate against the mortar envelope.
  - Preserves VITAL_MAX_HP == 6, UMA < 0.78, temp <= 75.0 C; zero bare `assert`s.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.asset_timeline_composer import (
    compose_asset_timeline,
)
from projects.last_tribe_vulkan_hybrid_showcase.godot_mortar_benchmark_template import (
    HEX_GRID_RADIUS,
    AxialHexCoord,
    HexStepwiseMortarBenchmarkTemplate,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


def _clamp_axial_to_board(q: int, r: int, radius: int = HEX_GRID_RADIUS) -> AxialHexCoord:
    """Fold unbounded ring coordinates cleanly onto the 37-hex mortar board via axial wrapping."""
    coord = AxialHexCoord(q, r)
    s = -q - r
    max_axis = max(abs(q), abs(r), abs(s))
    if max_axis <= radius:
        return coord
    scale = radius / float(max_axis)
    cq = int(round(q * scale))
    cr = int(round(r * scale))
    # Fix cube sum cq + cr + cs == 0 constraint after rounding
    cs = -cq - cr
    if max(abs(cq), abs(cr), abs(cs)) > radius:
        if abs(cq) >= abs(cr) and abs(cq) >= abs(cs):
            cq = max(-radius, min(radius, cq))
            cr = max(-radius, min(radius, -cq - cs))
        else:
            cr = max(-radius, min(radius, cr))
    return AxialHexCoord(cq, cr)


def _interpolate_parabola(arc_samples: List[Dict[str, float]], t_frac: float) -> Tuple[float, float]:
    """Piecewise linear interpolation across ballistic arc samples."""
    if not arc_samples:
        return (0.0, 0.0)
    clamped = max(0.0, min(1.0, t_frac))
    for i in range(len(arc_samples) - 1):
        a = arc_samples[i]
        b = arc_samples[i + 1]
        if a["t_frac"] <= clamped <= b["t_frac"]:
            span = max(1e-6, b["t_frac"] - a["t_frac"])
            alpha = (clamped - a["t_frac"]) / span
            dist = a["ground_dist_m"] + alpha * (b["ground_dist_m"] - a["ground_dist_m"])
            alt = a["altitude_m"] + alpha * (b["altitude_m"] - a["altitude_m"])
            return (round(dist, 2), round(alt, 2))
    last = arc_samples[-1]
    return (round(last["ground_dist_m"], 2), round(last["altitude_m"], 2))


def synchronize_mortar_range_with_timeline(
    *,
    origin_q: int = -2,
    origin_r: int = 1,
    target_q: int = 2,
    target_r: int = -1,
    muzzle_velocity_mps: float = 36.0,
    shortcut_sequence: Union[str, Sequence[str]] = "1 -> 2 -> 3 -> 5",
    loop_id: str = "LOOP_HEX_RADIAL_DOCK",
    context_topic: str = "Mortar Ballistic & Asset Timeline Sync",
    sync_duration_to_flight: bool = True,
    uma_utilization: float = 0.44,
    ambient_temp_c: float = 64.0,
    measured_fps: float = 58.0,
    reject_out_of_range: bool = True,
    emit_telemetry_log: bool = False,
) -> Dict[str, Any]:
    """
    Bind mortar ballistic range, high-arc flight duration, and parabolic altitude
    directly to Shortcut Asset Timeline keyframes and geometric coordinates.
    """
    if not math.isfinite(muzzle_velocity_mps) or muzzle_velocity_mps < 10.0 or muzzle_velocity_mps > 120.0:
        raise ContractViolation(
            f"muzzle_velocity_mps={muzzle_velocity_mps} out of safe mortar bounds [10.0, 120.0]",
            violation_code="ERR_MORTAR_VELOCITY",
        )
    if uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"uma_utilization={uma_utilization} violates < {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
            violation_code="ERR_MORTAR_UMA_CEILING",
        )
    if ambient_temp_c > ARRHENIUS_MAX_TEMP_C:
        raise ContractViolation(
            f"ambient_temp_c={ambient_temp_c} exceeds {ARRHENIUS_MAX_TEMP_C} C (Delta S = 0)",
            violation_code="ERR_MORTAR_TEMP_CEILING",
        )

    origin = AxialHexCoord(origin_q, origin_r)
    target = AxialHexCoord(target_q, target_r)
    origin.validate(HEX_GRID_RADIUS)
    target.validate(HEX_GRID_RADIUS)

    mortar_sol = HexStepwiseMortarBenchmarkTemplate.compute_mortar_targeting_solution(
        origin=origin,
        target=target,
        muzzle_velocity_mps=muzzle_velocity_mps,
    )
    if reject_out_of_range and not mortar_sol["in_range"]:
        raise ContractViolation(
            f"Target ({target_q},{target_r}) at {mortar_sol['range_m']} m exceeds max mortar range {mortar_sol['max_theoretical_range_m']} m (Delta S = 0)",
            violation_code="ERR_MORTAR_OUT_OF_RANGE",
        )

    high_arc = mortar_sol["ballistic_solution"].get("high_arc_mortar", {})
    flight_time_s = float(high_arc.get("flight_time_s", 4.0))

    # First pass at 1.0x to obtain unscaled duration, then optionally sync cadence into ballistic flight envelope
    base_tl = compose_asset_timeline(
        shortcut_sequence=shortcut_sequence,
        loop_id=loop_id,
        context_topic=context_topic,
        speed_scale=1.0,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        measured_fps=measured_fps,
        emit_telemetry_log=False,
    )
    if sync_duration_to_flight and flight_time_s > 0.2:
        raw_speed = base_tl["total_duration_s"] / flight_time_s
        synced_speed = round(max(0.25, min(4.0, raw_speed)), 3)
    else:
        synced_speed = 1.0

    timeline = compose_asset_timeline(
        shortcut_sequence=shortcut_sequence,
        loop_id=loop_id,
        context_topic=context_topic,
        speed_scale=synced_speed,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
        measured_fps=measured_fps,
        emit_telemetry_log=False,
    )

    ox, oz = origin.to_world_xz()
    max_range_m = float(mortar_sol["max_theoretical_range_m"])
    total_dur_s = max(1e-6, float(timeline["total_duration_s"]))
    arc_samples = mortar_sol["parabolic_arc_samples"]

    synchronized_keyframes: List[Dict[str, Any]] = []
    in_envelope_count = 0
    for kf in timeline["keyframes"]:
        t_mid = 0.5 * (kf["t_start_s"] + kf["t_end_s"])
        progress_frac = round(t_mid / total_dur_s, 4)
        arc_ground_m, arc_alt_m = _interpolate_parabola(arc_samples, progress_frac)

        # Map keyframe geometric hex coordinate onto the 37-hex mortar board
        raw_q = int(kf["geometry"]["hex_q"])
        raw_r = int(kf["geometry"]["hex_r"])
        board_hex = _clamp_axial_to_board(raw_q, raw_r)
        kx, kz = board_hex.to_world_xz()
        dist_from_origin_m = round(math.hypot(kx - ox, kz - oz), 2)
        within_envelope = dist_from_origin_m <= max_range_m
        if within_envelope:
            in_envelope_count += 1

        synchronized_keyframes.append(
            {
                **kf,
                "ballistic_sync": {
                    "progress_frac": progress_frac,
                    "flight_time_offset_s": round(progress_frac * flight_time_s, 3),
                    "arc_ground_dist_m": arc_ground_m,
                    "arc_altitude_m": arc_alt_m,
                    "board_hex": {"q": board_hex.q, "r": board_hex.r},
                    "distance_from_origin_m": dist_from_origin_m,
                    "within_mortar_envelope": within_envelope,
                    "range_utilization_ratio": round(dist_from_origin_m / max(1.0, max_range_m), 4),
                },
            }
        )

    coverage_ratio = round(in_envelope_count / max(1, len(synchronized_keyframes)), 4)
    if emit_telemetry_log:
        emit_purposeful_taxonomy_log(
            purpose_id="PURPOSE_CLOCK_ACTUATION",
            taxonomy_kernel="fp32_poly",
            source_domain="Mortar.BallisticEnvelope",
            target_domain=f"Timeline.{loop_id}",
            grid_coord=(target.q, target.r),
            uma_utilization=uma_utilization,
            temp_celsius=ambient_temp_c,
            evidence_class="DERIVED",
            payload_summary={
                "range_m": mortar_sol["range_m"],
                "max_range_m": max_range_m,
                "flight_time_s": flight_time_s,
                "coverage_ratio": coverage_ratio,
                "synced_speed": synced_speed,
            },
        )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "projection_invariant": "Render(S) != S",
        "origin_hex": origin.to_dict(),
        "target_hex": target.to_dict(),
        "mortar_ballistics": {
            "in_range": mortar_sol["in_range"],
            "range_m": mortar_sol["range_m"],
            "max_theoretical_range_m": max_range_m,
            "azimuth_deg": mortar_sol["azimuth_deg"],
            "elevation_deg": high_arc.get("elevation_deg"),
            "flight_time_s": flight_time_s,
            "in_range_hexes_on_37_board": mortar_sol["in_range_hexes_on_37_board"],
            "parabolic_arc_samples": arc_samples,
        },
        "timeline_coupling": {
            "loop_id": loop_id,
            "sync_duration_to_flight": sync_duration_to_flight,
            "derived_speed_scale": synced_speed,
            "synced_timeline_duration_s": timeline["total_duration_s"],
            "keyframes_within_mortar_envelope": in_envelope_count,
            "total_keyframes": len(synchronized_keyframes),
            "envelope_coverage_ratio": coverage_ratio,
            "edl_cutlist": timeline["edl_cutlist"],
        },
        "synchronized_keyframes": synchronized_keyframes,
    }
