#!/usr/bin/env python3
"""
KRYSTAL STACK // LOGISTICS ASSETS & OS FEATURE DISCOVERY LANGUAGE PACK
=======================================================================
Wraps existing repository logistics engines (`LostHeavenConvoySession`, `CONVOY_ROUTES`,
128B cargo waybills, OpenVINO USM dispatchers, Win32/WSL2 OS probes) and treats newly
discovered Operating System capabilities as a formal dual-language (`en`/`sk`) **Language Pack**
paired with **Skeuomorphic Logistics Metaphors** (brass pressure gauges, railyard track
switches, heavy freight 2 MiB flatcars, ceramic 75 C thermal circuit breakers, foundry presses).

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78, TEMP < 75.0 C
  - Zero bare `assert` statements.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import openvino as ov
import psutil

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    FRAME_SIZE_BYTES,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.lost_heaven_scenarios import (
    CONVOY_ROUTES,
    LostHeavenConvoySession,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    fetch_per_clock_mhz_telemetry,
    fetch_thermal_zone_telemetry,
    fetch_win32_process_tuning_probe,
    emit_purposeful_taxonomy_log,
    inspect_multi_window_and_thread_pool,
    probe_and_compile_wsl_c11_abi,
)


if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )


@dataclass(frozen=True)
class LogisticsLanguageLexeme:
    """Formal language-pack token binding a real OS capability to a logistics asset and skeuomorphic dial."""

    token_id: str
    grammar_class: str  # NOUN_CARGO | VERB_SWITCH | GAUGE_BOUND | BREAKER_SAFETY
    logistics_asset: str
    os_feature_probe: str
    availability: str  # LIVE_AVAILABLE | GATED_PRIVILEGE | DEFERRED_PROBE | UNAVAILABLE
    phrase_en: str
    phrase_sk: str
    skeuomorphic_metaphor: Dict[str, Any]
    measured_value: Any

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def translate_logistics_sentence(lexemes: List[LogisticsLanguageLexeme], locale: str = "sk") -> str:
    """Compile discovered OS features into a human-readable logistics dispatch manifest sentence."""
    if locale not in ("en", "sk"):
        raise ContractViolation(f"Unsupported language pack locale: {locale}", violation_code="ERR_LOCALE")
    clauses = [lx.phrase_sk if locale == "sk" else lx.phrase_en for lx in lexemes]
    return " | ".join(clauses)


def discover_os_features_as_language_pack(
    worker_threads: int = 4,
    probe_wsl: bool = False,
    probe_wmi_thermal: bool = False,
) -> Dict[str, Any]:
    """Discover OS primitives and emit a formal Logistics Language Pack with skeuomorphic states."""
    mem = psutil.virtual_memory()
    uma_ratio = round(mem.used / max(mem.total, 1), 4)
    clocks = fetch_per_clock_mhz_telemetry()
    win32 = fetch_win32_process_tuning_probe()
    thermal = fetch_thermal_zone_telemetry(probe_wmi=probe_wmi_thermal)
    threading_pool = inspect_multi_window_and_thread_pool(worker_threads=worker_threads)
    ov_devices = list(ov.Core().available_devices)
    wsl_state = (
        probe_and_compile_wsl_c11_abi(run_compile=False)
        if probe_wsl
        else {"available": None, "gcc_version": "deferred (probe_wsl=True to verify)"}
    )

    session = LostHeavenConvoySession()
    max_temp_c = max((z["temp_celsius"] for z in thermal.get("zones", [])), default=None)
    temp_ratio = round((max_temp_c / ARRHENIUS_MAX_TEMP_C) * 100.0, 1) if max_temp_c is not None else 0.0
    uma_gauge_pct = round(min(100.0, (uma_ratio / UMA_SATURATION_THRESHOLD) * 100.0), 1)

    detour_needed = uma_ratio >= (UMA_SATURATION_THRESHOLD - 0.05) or (
        max_temp_c is not None and max_temp_c >= (ARRHENIUS_MAX_TEMP_C - 3.0)
    )
    active_corridor_key = "BACKUP_FOUNDRY_BYPASS" if detour_needed else "PRIMARY_CENTRAL_CORRIDOR"
    active_corridor = CONVOY_ROUTES[active_corridor_key]

    emit_purposeful_taxonomy_log(
        purpose_id="PURPOSE_LOGISTICS_DISPATCH",
        taxonomy_kernel="mem_stream" if not detour_needed else "branch_heavy",
        source_domain="OS.DiscoveryPack",
        target_domain=f"Convoy.{active_corridor_key}",
        grid_coord=(len(active_corridor), session.n_trip),
        uma_utilization=uma_ratio,
        temp_celsius=max_temp_c,
        evidence_class="LOCAL-MEASURED",
        payload_summary={"corridor": list(active_corridor), "detour_needed": detour_needed},
        reject_on_breach=False,
    )

    lexemes: List[LogisticsLanguageLexeme] = [
        LogisticsLanguageLexeme(
            token_id="CARGO.SEAL.128B",
            grammar_class="NOUN_CARGO",
            logistics_asset="LostHeavenConvoySession.ticket / ZeroCopyContractFrame",
            os_feature_probe="64-bit little-endian shared-memory binary layout (128 B)",
            availability="LIVE_AVAILABLE",
            phrase_en=f"Pack stamped 128B crate across corridor {active_corridor_key}",
            phrase_sk=f"Zapombuj 128B nákladný list na trase {active_corridor_key}",
            skeuomorphic_metaphor={
                "instrument": "Stamped Brass Cargo Seal & Riveted 128B Manifest",
                "dial_pct": 100.0,
                "lamp": "EMERALD",
                "physical_cue": f"{FRAME_SIZE_BYTES}B bolted steel container",
            },
            measured_value={"frame_bytes": FRAME_SIZE_BYTES, "corridor": list(active_corridor)},
        ),
        LogisticsLanguageLexeme(
            token_id="GAUGE.UMA.PRESSURE",
            grammar_class="GAUGE_BOUND",
            logistics_asset="LostHeavenConvoySession.profile_id=RENDER_BALANCED_UMA",
            os_feature_probe=f"Host RAM/UMA occupancy ({uma_ratio} vs < {UMA_SATURATION_THRESHOLD})",
            availability="LIVE_AVAILABLE",
            phrase_en=f"Brass pressure gauge reads {uma_ratio} / {UMA_SATURATION_THRESHOLD} ceiling",
            phrase_sk=f"Mosadzný tlakomer zbernice ukazuje {uma_ratio} pod stropom {UMA_SATURATION_THRESHOLD}",
            skeuomorphic_metaphor={
                "instrument": "Steam-Era Analog Brass Pressure Manometer",
                "dial_pct": uma_gauge_pct,
                "lamp": "AMBER" if detour_needed else "EMERALD",
                "physical_cue": "Redline begins at 78% pipeline pressure",
            },
            measured_value={"used_ratio": uma_ratio, "ceiling": UMA_SATURATION_THRESHOLD},
        ),
        LogisticsLanguageLexeme(
            token_id="SWITCHYARD.CORE.CLOCKS",
            grammar_class="VERB_SWITCH",
            logistics_asset="AuthoritySpaceCoordinator -> 8 Worker Rail Sidings",
            os_feature_probe="win32.powrprof.CallNtPowerInformation(ProcessorInformation=11)",
            availability="LIVE_AVAILABLE" if clocks["available"] else "UNAVAILABLE",
            phrase_en=f"Throw railyard switch to {threading_pool['requested_worker_threads']} cores @ {clocks['avg_current_mhz']} MHz",
            phrase_sk=f"Prehoď výhybku koľajiska na {threading_pool['requested_worker_threads']} jadrá pri {clocks['avg_current_mhz']} MHz",
            skeuomorphic_metaphor={
                "instrument": "Mechanical Railyard Lever & Signal Gantry",
                "dial_pct": round(min(100.0, (clocks["avg_current_mhz"] / 4000.0) * 100.0), 1),
                "lamp": "EMERALD" if clocks["available"] else "CRIMSON",
                "physical_cue": f"{clocks['logical_cores']} tracks wired via bitmasks 0x1..0x80",
            },
            measured_value={"avg_mhz": clocks["avg_current_mhz"], "lanes": len(threading_pool["lane_assignments"])},
        ),
        LogisticsLanguageLexeme(
            token_id="FLATCAR.LARGE_PAGE.2MB",
            grammar_class="NOUN_CARGO",
            logistics_asset="Heavy-Freight Bulk Slab Container",
            os_feature_probe="kernel32.GetLargePageMinimum (2 MiB MEM_LARGE_PAGES)",
            availability="GATED_PRIVILEGE" if win32.get("available") else "UNAVAILABLE",
            phrase_en="2 MiB heavy freight flatcar ready (requires SeLockMemoryPrivilege for lock-in)",
            phrase_sk="2 MiB ťažký vagón pripravený (zamknutie v RAM vyžaduje SeLockMemoryPrivilege)",
            skeuomorphic_metaphor={
                "instrument": "2-Megabyte Heavy Freight Flatcar vs 4 KiB Handcart",
                "dial_pct": 50.0,
                "lamp": "AMBER",
                "physical_cue": "512x fewer TLB customs checkpoints per convoy",
            },
            measured_value={"large_page_bytes": win32.get("large_page_min_bytes", 0)},
        ),
        LogisticsLanguageLexeme(
            token_id="BREAKER.THERMAL.75C",
            grammar_class="BREAKER_SAFETY",
            logistics_asset="LostHeavenConvoySession.n_trip=3 Thermal Fuse",
            os_feature_probe="CIM Win32_PerfFormattedData_Counters_ThermalZoneInformation",
            availability="LIVE_AVAILABLE" if thermal.get("available") else "DEFERRED_PROBE",
            phrase_en=f"Ceramic thermal fuse at {max_temp_c if max_temp_c is not None else 'deferred'} C (trip at {ARRHENIUS_MAX_TEMP_C} C)",
            phrase_sk=f"Keramická tepelná poistka na {max_temp_c if max_temp_c is not None else 'odložená'} °C (vypína pri {ARRHENIUS_MAX_TEMP_C} °C)",
            skeuomorphic_metaphor={
                "instrument": "Knife-Switch Ceramic Thermal Circuit Breaker",
                "dial_pct": temp_ratio,
                "lamp": "CRIMSON" if (max_temp_c or 0.0) >= ARRHENIUS_MAX_TEMP_C else "EMERALD",
                "physical_cue": f"Trips N_trip={session.n_trip} detour at {ARRHENIUS_MAX_TEMP_C} C",
            },
            measured_value={"temp_c": max_temp_c, "max_temp_c": ARRHENIUS_MAX_TEMP_C},
        ),
        LogisticsLanguageLexeme(
            token_id="MANIFOLD.OPENVINO.USM",
            grammar_class="VERB_SWITCH",
            logistics_asset="Twin-Spindle Harbor Crane (CPU + Iris Xe GPU_USM)",
            os_feature_probe=f"OpenVINO {getattr(ov, '__version__', '')} devices={ov_devices}",
            availability="LIVE_AVAILABLE" if "GPU" in ov_devices else "DEFERRED_PROBE",
            phrase_en=f"Engage zero-copy harbor crane across OpenVINO devices {ov_devices}",
            phrase_sk=f"Spusti bezkopírovací prístavný žeriav na OpenVINO zariadeniach {ov_devices}",
            skeuomorphic_metaphor={
                "instrument": "Zero-Copy Twin-Valve Freight Gantry Crane",
                "dial_pct": 100.0 if "GPU" in ov_devices else 60.0,
                "lamp": "EMERALD" if "GPU" in ov_devices else "AMBER",
                "physical_cue": "Shared host/iGPU crane removes 28 GB/s dock transfer",
            },
            measured_value={"openvino_devices": ov_devices, "npu_present": "NPU" in ov_devices},
        ),
        LogisticsLanguageLexeme(
            token_id="PRESS.WSL2.ELF_DIE",
            grammar_class="VERB_SWITCH",
            logistics_asset="Foundry Tunnel Bypass (`BACKUP_FOUNDRY_BYPASS`)",
            os_feature_probe=f"WSL2 Ubuntu native C11 forge ({wsl_state.get('gcc_version', 'deferred')})",
            availability=(
                "LIVE_AVAILABLE"
                if wsl_state.get("available") is True
                else ("DEFERRED_PROBE" if not probe_wsl else "UNAVAILABLE")
            ),
            phrase_en="Stamp C11 128B steel die in WSL2 Foundry Tunnel",
            phrase_sk="Vyraz oceľový C11 128B odliatok v zlievarenskom tuneli WSL2",
            skeuomorphic_metaphor={
                "instrument": "Hydraulic Foundry Stamping Press (128B Die)",
                "dial_pct": 100.0 if wsl_state.get("available") else 45.0,
                "lamp": "EMERALD" if wsl_state.get("available") else "AMBER",
                "physical_cue": "Forges native Linux ELF when Win32 MSVC forge is absent",
            },
            measured_value=wsl_state,
        ),
    ]

    return {
        "status": "OK",
        "framework_name": "Krystal Logistics-OS Language Pack (KLLP v1)",
        "vital_max_hp": VITAL_MAX_HP,
        "convoy_session": {
            "profile_id": session.profile_id,
            "n_trip": session.n_trip,
            "active_corridor_key": active_corridor_key,
            "active_corridor_stops": list(active_corridor),
            "all_routes": {k: list(v) for k, v in CONVOY_ROUTES.items()},
        },
        "language_pack": {
            "sentence_sk": translate_logistics_sentence(lexemes, locale="sk"),
            "sentence_en": translate_logistics_sentence(lexemes, locale="en"),
            "lexeme_count": len(lexemes),
            "lexemes": [lx.to_dict() for lx in lexemes],
        },
    }
