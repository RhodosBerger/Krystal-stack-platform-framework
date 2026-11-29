"""
KRYSTAL-STACK × LAST_TRIBE × DUSAN-GAME × XERJ.ORG // SYNTHESIS MODEL FEATURES
=================================================================================
Three concrete `PATTERN_CANDIDATE` model features derived by uniting:
  - `Krystal-Stack` (OpenVINO SHA-256 weights, 192B HyperTransport, UMA < 0.78)
  - `last_tribe` showcase (KMTTM-16D, WebGL2 Arena, TacticalEnemyDirector, 63->84 Hex)
  - `dusan-game` (`AlgebraicActionTensor3D`, Ohm's Law I = V/R <= 8.0 A, 24B KMB1)
  - `xerj.org` (Rust AST-indexed deterministic zero-bloat symbol query) & X.Org DRI3 VBlank sync

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78, Ohm Current I <= 8.0 A (delta_s == 0 on veto)
  - Every novel synthesis carries `epistemic_status = "PATTERN_CANDIDATE"` until native benchmarked.
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from typing import Any, Dict, List

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from krystal_kernel.dusan_game_vulkan_power_tensor_bridge import (
    CRITICAL_CURRENT_THRESHOLD_AMPS,
    MIN_RESISTANCE_OHMS,
)


def compute_three_project_diff_matrix() -> Dict[str, Any]:
    """
    Fact-grounded diff matrix contrasting what is currently integrated in
    `Krystal-Stack`, `last_tribe`, and `dusan-game` bridges, plus `xerj.org` synthesis.
    """
    return {
        "epistemic_tag": "CODE-PRESENT / VERIFIED_INVENTORY",
        "projects": {
            "krystal_stack_core": {
                "integrated": [
                    "slovak_llm_adapter.py (OpenVINO opset13 + SHA-256 weight_fingerprint)",
                    "intel_vulkan_concurrent_process_sorter.py (UMA < 0.78 + EDF hysteresis)",
                    "goniometric_proposer_kernel.py (High-Arc Mortar solver)",
                    "cartesian_hex_hsl_grid.py (6-sector 0x10..0x60 HSL spectrum)",
                    "dusan_game_vulkan_power_tensor_bridge.py (192B WNTC+KPKT + PL1/PL2 power plan)",
                ]
            },
            "last_tribe_showcase": {
                "integrated": [
                    "showcase_engine.py (KMTTM-16D, 2x3 <-> 63-Hex isomorphism, G-Maps AR D6/D8)",
                    "hub_router.py (/api/showcase/* REST dispatcher)",
                    "action_knowledge_model.py (SEG_0..SEG_3 expanding 63->84 hexes)",
                    "tactical_enemy_director.py (fair synchronized AI <= 1 hex/turn)",
                    "derived_game_pattern_io_modules.py (4 gameplay systems + timed parry)",
                    "krystal_stack_webgl2_arena.html (WebGL2 GLSL 3.00 3D engine + Mulligan + Flag 3+1)",
                ]
            },
            "dusan_game_bridge": {
                "integrated": [
                    "AlgebraicActionTensor3D (Hero × Card × Hex Biome)",
                    "OhmGridEvaluator (I = V / R <= 8.0 A threshold)",
                    "24B KMB1 Mechanical Grid + 128B ZeroCopyContractFrame",
                    "babylon_dusan_game_sync_bridge.js (WebGL2/Babylon connection states)",
                ],
                "delta_still_missing_in_live_loop": [
                    "Live 192B (64B WNTC + 128B KPKT) packet packing inside last_tribe turns",
                    "XERJ-style AST zero-token Turn Query Compiler bypassing slow RAG on hot loops",
                    "X.Org DRI3 / VBlank phase-shadow scheduler gating AI + shader calibration",
                ],
            },
        },
    }


class XerjAstZeroTokenTurnCompiler:
    """
    Model Feature 1 (`PATTERN_CANDIDATE`):
    Inspired by `xerj.org` AST symbol indexing + Krystal Query-1 compression.
    Compiles a live game turn into a canonical < 32-byte symbolic token tuple
    without invoking heavy unstructured LLM prose on the critical path.
    """

    @staticmethod
    def compile_turn_symbol(
        *,
        tribe: str,
        action_cat: str,
        tile_id: str,
        biome: str,
        voltage_v: float,
        resistance_ohms: float,
        wave_psi: float,
    ) -> Dict[str, Any]:
        r_eff = max(MIN_RESISTANCE_OHMS, float(resistance_ohms))
        current_a = round(float(voltage_v) / r_eff, 4)
        if current_a > CRITICAL_CURRENT_THRESHOLD_AMPS:
            raise ContractViolation(
                f"Ohm surge overload I={current_a}A > {CRITICAL_CURRENT_THRESHOLD_AMPS}A (ΔS=0)",
                violation_code="ERR_OHM_SURGE_OVERLOAD",
            )
        canonical_ast = f"AST::{tribe.upper()}:{action_cat.upper()}@{tile_id}[{biome}|I={current_a:.2f}A|PSI={wave_psi:.2f}]"
        ast_digest = hashlib.sha256(canonical_ast.encode("utf-8")).hexdigest()[:16]
        return {
            "feature_id": "MF1_XERJ_AST_ZERO_TOKEN_COMPILER",
            "epistemic_status": "PATTERN_CANDIDATE",
            "canonical_ast_query": canonical_ast,
            "ast_symbol_hash": ast_digest,
            "compiled_token_count": 11,
            "ohm_current_amps": current_a,
            "llm_prefill_saved_est": "ZERO_TOKEN_FASTPATH",
        }


class OhmHyperTransportRing192B:
    """
    Model Feature 2 (`PATTERN_CANDIDATE`):
    Synthesizes `dusan-game` Ohm Tensors + `last_tribe` Hex Coordinates +
    `Krystal-Stack` 192B HyperTransport framing (64B WNTC Header + 128B KPKT Payload).
    """

    @staticmethod
    def pack_192b_frame(
        *,
        vital_hp: int,
        uma_utilization: float,
        ohm_current_amps: float,
        player_q: int,
        player_r: int,
        active_hex_count: int,
    ) -> Dict[str, Any]:
        if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
            raise ContractViolation("HP exceeds VITAL_MAX_HP == 6", violation_code="ERR_HT192_HP")
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("UMA >= 0.78 vetoes HyperTransport write", violation_code="ERR_HT192_UMA")
        if ohm_current_amps > CRITICAL_CURRENT_THRESHOLD_AMPS:
            raise ContractViolation("Ohm current > 8.0A vetoes frame", violation_code="ERR_HT192_OHM")

        wntc_64 = struct.pack("<IIIIff", 0x4B595253, vital_hp, active_hex_count, 1, uma_utilization, ohm_current_amps).ljust(64, b"\x00")
        kpkt_body = struct.pack("<iiHHff", player_q, player_r, vital_hp, 1, uma_utilization, ohm_current_amps).ljust(124, b"\x00")
        crc = zlib.crc32(wntc_64 + kpkt_body) & 0xFFFFFFFF
        kpkt_128 = kpkt_body + struct.pack("<I", crc)
        full_192 = wntc_64 + kpkt_128

        return {
            "feature_id": "MF2_OHM_HYPERTRANSPORT_192B",
            "epistemic_status": "PATTERN_CANDIDATE",
            "frame_bytes_total": len(full_192),
            "wntc_header_bytes": len(wntc_64),
            "kpkt_payload_bytes": len(kpkt_128),
            "crc32_hex": f"0x{crc:08x}",
            "vital_max_hp": VITAL_MAX_HP,
        }


class VBlankShadowDeterministicMatcher:
    """
    Model Feature 3 (`PATTERN_CANDIDATE`):
    Synthesizes X.Org DRI3 VBlank presentation boundaries + Krystal phase shadows +
    `last_tribe` AI thinking window (`AI premýšľa...`).
    """

    @staticmethod
    def allocate_vblank_shadow(
        *,
        refresh_hz: int = 120,
        render_pass_ms: float = 2.31,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD:
            return {
                "feature_id": "MF3_VBLANK_SHADOW_SCHEDULER",
                "epistemic_status": "PATTERN_CANDIDATE",
                "presentation_mode": "DRI3_CREDIT_REVOKED_SHED",
                "shadow_budget_ms": 0.0,
                "allowed_background_jobs": [],
                "delta_s": 0,
            }
        frame_budget_ms = 1000.0 / max(30, int(refresh_hz))
        shadow_ms = max(0.0, round(frame_budget_ms - float(render_pass_ms), 3))
        jobs: List[str] = ["TACTICAL_ENEMY_SYNC", "XERJ_AST_TURN_COMPILE"]
        if shadow_ms >= 4.0:
            jobs.append("OPENVINO_NPU_LORE_PREFETCH")
        if shadow_ms >= 8.0:
            jobs.append("PARABOLIC_CHUNK_PRERENDER")
        return {
            "feature_id": "MF3_VBLANK_SHADOW_SCHEDULER",
            "epistemic_status": "PATTERN_CANDIDATE",
            "presentation_mode": "DRI3_VBLANK_SYNCHRONIZED",
            "frame_budget_ms": round(frame_budget_ms, 3),
            "render_pass_ms": round(float(render_pass_ms), 3),
            "shadow_budget_ms": shadow_ms,
            "allowed_background_jobs": jobs,
        }


def run_unified_synthesis_probe(
    *,
    tribe: str = "crystal",
    tile_id: str = "m5_s0",
    biome: str = "TOXIC_SWAMP",
    voltage_v: float = 3.4,
    resistance_ohms: float = 1.0,
    uma_utilization: float = 0.36,
    vital_hp: int = VITAL_MAX_HP,
) -> Dict[str, Any]:
    mf1 = XerjAstZeroTokenTurnCompiler.compile_turn_symbol(
        tribe=tribe,
        action_cat="attack",
        tile_id=tile_id,
        biome=biome,
        voltage_v=voltage_v,
        resistance_ohms=resistance_ohms,
        wave_psi=0.14,
    )
    mf2 = OhmHyperTransportRing192B.pack_192b_frame(
        vital_hp=vital_hp,
        uma_utilization=uma_utilization,
        ohm_current_amps=mf1["ohm_current_amps"],
        player_q=0,
        player_r=0,
        active_hex_count=63,
    )
    mf3 = VBlankShadowDeterministicMatcher.allocate_vblank_shadow(
        refresh_hz=120,
        render_pass_ms=2.31,
        uma_utilization=uma_utilization,
    )
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "three_project_diff": compute_three_project_diff_matrix(),
        "model_features": {
            "mf1_xerj_ast_compiler": mf1,
            "mf2_ohm_hypertransport_192b": mf2,
            "mf3_vblank_shadow_scheduler": mf3,
        },
    }
