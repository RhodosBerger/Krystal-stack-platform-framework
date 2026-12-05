#!/usr/bin/env python3
"""
LAST TRIBE × KRYSTAL STACK // GODOT 4 BENCHMARK GAME TEMPLATE & MORTAR-HEX ENGINE
===================================================================================
Tuned showcase benchmark engine combining:
  1. Mathematical Stepwise Hex Movement Planner over axial `(q, r)` 37-hex topology
     (`stepwise_path`, reachability envelope, engaging tactile step-click cadence).
  2. Goniometric Mortar Targeting System reusing `GoniometricProposerKernel`
     (`sin(2*theta) = g*R / v^2`, high-arc mortar elevation >= 45 deg, parabolic arc,
     and concentric dispersion reticle metrics).
  3. LLM Lore-Quest Showcase Samples reusing `SeniorPromptLoreQuestEngine`,
     `SlovakLLMAdapter` weight fingerprinting, and `PredictiveCampaignQuestMatrix`.
  4. Godot 4 Game-Benchmark Template exporter & contract validator.

Constitutional Invariants:
  - VITAL_MAX_HP == 6 (ContractViolation -> Delta S == 0)
  - UMA_SATURATION_THRESHOLD == 0.78
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from krystal_kernel.goniometric_proposer_kernel import GoniometricComputingBackend
from krystal_kernel.senior_prompt_lore_quest_engine import SeniorPromptLoreQuestEngine
from krystal_kernel.slovak_llm_adapter import InferenceRequest, ModelSpec, SlovakLLMAdapter
from projects.last_tribe_vulkan_hybrid_showcase.showcase_engine import (
    PredictiveCampaignQuestMatrix,
    SUBPROJECT_ROOT,
)

HEX_GRID_RADIUS: int = 3
HEX_WORLD_SPACING_M: float = 12.5
AXIAL_DIRECTIONS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
)
GODOT_TEMPLATE_DIR: Path = SUBPROJECT_ROOT / "godot_addons" / "templates"


@dataclass(frozen=True)
class AxialHexCoord:
    q: int
    r: int

    def validate(self, max_radius: int = HEX_GRID_RADIUS) -> None:
        s = -self.q - self.r
        if max(abs(self.q), abs(self.r), abs(s)) > max_radius:
            raise ContractViolation(
                f"Hex ({self.q}, {self.r}) exceeds grid radius {max_radius} -> Delta S = 0",
                violation_code="ERR_HEX_BOUNDS",
            )

    def distance_to(self, other: "AxialHexCoord") -> int:
        dq = self.q - other.q
        dr = self.r - other.r
        return (abs(dq) + abs(dq + dr) + abs(dr)) // 2

    def to_world_xz(self, spacing_m: float = HEX_WORLD_SPACING_M) -> Tuple[float, float]:
        x = spacing_m * math.sqrt(3.0) * (float(self.q) + float(self.r) * 0.5)
        z = spacing_m * 1.5 * float(self.r)
        return round(x, 3), round(z, 3)

    def to_dict(self) -> Dict[str, Any]:
        wx, wz = self.to_world_xz()
        return {"q": self.q, "r": self.r, "s": -self.q - self.r, "world_x_m": wx, "world_z_m": wz}


class HexStepwiseMortarBenchmarkTemplate:
    """
    Reuses Krystal Stack's ballistic kernel (`GoniometricProposerKernel`), Lore-Quest compiler
    (`SeniorPromptLoreQuestEngine`), and tensor fingerprint runtime (`SlovakLLMAdapter`)
    to drive an engaging, step-by-step hexagonal benchmark & Godot 4 game template.
    """

    _cached_adapter: Optional[SlovakLLMAdapter] = None

    @classmethod
    def _get_lightweight_lore_adapter(cls) -> SlovakLLMAdapter:
        if cls._cached_adapter is None:
            cls._cached_adapter = SlovakLLMAdapter(
                model_spec=ModelSpec(
                    model_id="krystal/lore-quest-2b-benchmark",
                    parameter_count_b=2.0,
                    quantization="Q4_K_M",
                    target_device="CPU",
                ),
                target_device="CPU",
            )
        return cls._cached_adapter

    @staticmethod
    def build_37_hex_board(radius: int = HEX_GRID_RADIUS) -> List[AxialHexCoord]:
        cells: List[AxialHexCoord] = []
        for q in range(-radius, radius + 1):
            r1 = max(-radius, -q - radius)
            r2 = min(radius, -q + radius)
            for r in range(r1, r2 + 1):
                cells.append(AxialHexCoord(q, r))
        return cells

    @classmethod
    def plan_stepwise_hex_path(
        cls,
        start: AxialHexCoord,
        target: AxialHexCoord,
        max_steps_per_turn: int = 4,
    ) -> Dict[str, Any]:
        start.validate()
        target.validate()
        if max_steps_per_turn < 1 or max_steps_per_turn > 8:
            raise ContractViolation("max_steps_per_turn must be in [1, 8]", violation_code="ERR_HEX_STEPS")

        path: List[AxialHexCoord] = [start]
        curr = start
        while (curr.q, curr.r) != (target.q, target.r) and len(path) < 16:
            best_next: Optional[AxialHexCoord] = None
            best_dist = 10**9
            for dq, dr in AXIAL_DIRECTIONS:
                cand = AxialHexCoord(curr.q + dq, curr.r + dr)
                try:
                    cand.validate()
                except ContractViolation:
                    continue
                d = cand.distance_to(target)
                if d < best_dist:
                    best_dist = d
                    best_next = cand
            if best_next is None:
                break
            curr = best_next
            path.append(curr)

        total_hex_dist = start.distance_to(target)
        reachable_this_turn = total_hex_dist <= max_steps_per_turn
        clickable_steps = [
            {
                "step_index": idx,
                **node.to_dict(),
                "click_feedback": "STEP_ORIGIN" if idx == 0 else ("MORTAR_LOCK_READY" if idx == len(path) - 1 else "HEX_STEP_ADVANCE"),
                "within_turn_budget": idx <= max_steps_per_turn,
            }
            for idx, node in enumerate(path)
        ]

        return {
            "total_hex_distance": total_hex_dist,
            "step_count": max(0, len(path) - 1),
            "max_steps_per_turn": max_steps_per_turn,
            "reachable_this_turn": reachable_this_turn,
            "stepwise_path": clickable_steps,
        }

    @classmethod
    def compute_mortar_targeting_solution(
        cls,
        origin: AxialHexCoord,
        target: AxialHexCoord,
        muzzle_velocity_mps: float = 36.0,
        gravity_mps2: float = 9.80665,
    ) -> Dict[str, Any]:
        ox, oz = origin.to_world_xz()
        tx, tz = target.to_world_xz()
        dx = tx - ox
        dz = tz - oz
        horiz_range_m = max(12.0, round(math.hypot(dx, dz), 3))
        azimuth_rad = math.atan2(dz, dx)

        ballistic = GoniometricComputingBackend.solve_ballistic_firing_angles(
            range_m=horiz_range_m,
            muzzle_velocity_mps=muzzle_velocity_mps,
            gravity_mps2=gravity_mps2,
        )

        board = cls.build_37_hex_board()
        v2 = muzzle_velocity_mps * muzzle_velocity_mps
        max_range_m = v2 / gravity_mps2
        in_range_hexes = 0
        for cell in board:
            cx, cz = cell.to_world_xz()
            d_m = math.hypot(cx - ox, cz - oz)
            if 0.1 < d_m <= max_range_m:
                in_range_hexes += 1

        arc_samples: List[Dict[str, float]] = []
        if ballistic.get("in_range"):
            high = ballistic["high_arc_mortar"]
            theta = float(high["elevation_rad"])
            t_total = float(high["flight_time_s"])
            vx = muzzle_velocity_mps * math.cos(theta)
            vy = muzzle_velocity_mps * math.sin(theta)
            for s in range(13):
                frac = s / 12.0
                t = t_total * frac
                d = vx * t
                y = max(0.0, vy * t - 0.5 * gravity_mps2 * t * t)
                arc_samples.append({"t_frac": round(frac, 3), "ground_dist_m": round(d, 2), "altitude_m": round(y, 2)})

        return {
            "in_range": bool(ballistic.get("in_range", False)),
            "range_m": horiz_range_m,
            "max_theoretical_range_m": round(max_range_m, 2),
            "azimuth_deg": round(math.degrees(azimuth_rad), 2),
            "in_range_hexes_on_37_board": in_range_hexes,
            "reticle_design": {
                "inner_direct_hit_radius_m": 4.2,
                "outer_splash_radius_m": 12.5,
                "concentric_rings": 3,
                "ui_aim_rule": "sin(2*theta) = g * R / v^2 (High-Arc Mortar >= 45 deg)",
            },
            "ballistic_solution": ballistic,
            "parabolic_arc_samples": arc_samples,
        }

    @classmethod
    def build_llm_lore_quest_showcase(
        cls,
        biome: str = "GLACIER",
        tribe: str = "crystal",
        step_index: int = 3,
        player_level: int = 18,
        run_live_llm_probe: bool = True,
    ) -> Dict[str, Any]:
        senior_engine = SeniorPromptLoreQuestEngine(vital_max_hp=VITAL_MAX_HP)
        quest_slug = f"{tribe}-{biome.lower()}-mortar-step-{step_index}"
        compiled_script = senior_engine.build_senior_lore_quest_prompt_script(
            quest_slug=quest_slug,
            biome=biome,
            perception_lens="SOLAR_TRUTH" if biome == "GLACIER" else "CAUSTIC_SUSPICION",
            effective_voltage_v=12.2,
            effective_current_a=4.88,
        )
        markov_branch = PredictiveCampaignQuestMatrix().predict_next_quest_branch(
            current_idx=step_index,
            player_level=player_level,
            tribe=tribe,
            step=step_index,
        )

        llm_probe: Dict[str, Any] = {"executed": False}
        if run_live_llm_probe:
            adapter = cls._get_lightweight_lore_adapter()
            resp = adapter.execute_inference(
                InferenceRequest(
                    prompt=f"Lore-Quest {quest_slug} v bióme {biome} s mortár zameriavaním",
                    max_new_tokens=16,
                    target_device="CPU",
                )
            )
            llm_probe = {
                "executed": True,
                "model_id": resp.model_id,
                "weight_fingerprint": resp.weight_fingerprint,
                "actual_device": resp.actual_device,
                "ttft_us": resp.ttft_us,
                "tpot_us": resp.tpot_us,
                "generated_tokens_preview": resp.generated_text,
            }

        return {
            "vital_max_hp": VITAL_MAX_HP,
            "quest_slug": quest_slug,
            "biome": biome,
            "colloquial_narrative_sk": (
                f"Z ľadovej vyhliadky {biome} uzamkneš súradnice mortáru. "
                "Každý hexový krok znižuje rozptyl a chráni všetkých 6 životov kmeňa."
            ),
            "formal_invariant_proof": (
                f"VITAL_MAX_HP == {VITAL_MAX_HP} | sin(2θ) = gR/v² | "
                f"Archetyp={markov_branch['predicted_archetype_id']} | ΔS=0 pri vetovaní."
            ),
            "compiled_prompt_preview": compiled_script["system_prompt_template"][:520],
            "markov_quest_branch": markov_branch,
            "llm_runtime_probe": llm_probe,
        }

    @classmethod
    def resolve_universal_hardware_preset(cls, preset_id: str = "PRESET_INTEL_UMA_24GB_120HZ") -> Dict[str, Any]:
        cfg_path = SUBPROJECT_ROOT / "configs" / "universal_hardware_presets.json"
        if not cfg_path.is_file():
            raise ContractViolation("Missing universal_hardware_presets.json", violation_code="ERR_PRESET_FILE")
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        presets = data.get("presets", {})
        if preset_id not in presets:
            raise ContractViolation(f"Unknown hardware preset '{preset_id}'", violation_code="ERR_PRESET_UNKNOWN")
        return {"preset_id": preset_id, "config_path": str(cfg_path), **presets[preset_id]}

    @classmethod
    def evaluate_benchmark_turn(
        cls,
        origin_q: int = -2,
        origin_r: int = 1,
        target_q: int = 2,
        target_r: int = -1,
        biome: str = "GLACIER",
        tribe: str = "crystal",
        preset_id: str = "PRESET_INTEL_UMA_24GB_120HZ",
        muzzle_velocity_mps: float = 36.0,
        uma_utilization: float = 0.34,
        vital_hp: int = VITAL_MAX_HP,
        run_live_llm_probe: bool = True,
    ) -> Dict[str, Any]:
        if vital_hp != VITAL_MAX_HP:
            raise ContractViolation(
                f"Benchmark turn blocked: vital_hp={vital_hp} != {VITAL_MAX_HP} (Delta S = 0)",
                violation_code="ERR_BENCH_HP",
            )
        if not (0.0 <= uma_utilization < UMA_SATURATION_THRESHOLD):
            raise ContractViolation(
                f"Benchmark turn blocked: uma_utilization={uma_utilization} >= {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
                violation_code="ERR_BENCH_UMA",
            )

        active_preset = cls.resolve_universal_hardware_preset(preset_id)
        effective_llm_probe = bool(run_live_llm_probe and active_preset.get("run_live_llm_probe", True))
        origin = AxialHexCoord(origin_q, origin_r)
        target = AxialHexCoord(target_q, target_r)
        hex_plan = cls.plan_stepwise_hex_path(origin, target, max_steps_per_turn=4)
        mortar = cls.compute_mortar_targeting_solution(origin, target, muzzle_velocity_mps=muzzle_velocity_mps)
        lore_quest = cls.build_llm_lore_quest_showcase(
            biome=biome,
            tribe=tribe,
            step_index=hex_plan["step_count"] + 1,
            run_live_llm_probe=effective_llm_probe,
        )

        gd_path = GODOT_TEMPLATE_DIR / "KrystalMortarHexBenchmarkTemplate.gd"
        tscn_path = GODOT_TEMPLATE_DIR / "MortarHexBenchmarkTemplate.tscn"
        turn_digest = hashlib.sha256(
            f"{origin.q}:{origin.r}->{target.q}:{target.r}:{mortar['range_m']}:{biome}".encode("utf-8")
        ).hexdigest()[:16]

        return {
            "template_id": "KRYSTAL_GODOT4_MORTAR_HEX_BENCHMARK_V1",
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": uma_utilization,
            "active_preset": active_preset,
            "turn_digest": turn_digest,
            "hex_stepwise_plan": hex_plan,
            "mortar_targeting_design": mortar,
            "llm_lore_quest_sample": lore_quest,
            "godot_template_contract": {
                "script_path": str(gd_path),
                "scene_path": str(tscn_path),
                "script_present": gd_path.is_file(),
                "scene_present": tscn_path.is_file(),
                "recommended_endpoint": "/api/showcase/mortar_hex_benchmark",
                "render_invariant": "Render(S) != S (Client proposes step clicks, Kernel validates invariants)",
            },
        }

    @classmethod
    def answer_showcase_chatbot(
        cls,
        query: str,
        biome: str = "GLACIER",
        tribe: str = "crystal",
        uma_utilization: float = 0.34,
        vital_hp: int = VITAL_MAX_HP,
    ) -> Dict[str, Any]:
        """
        Deterministic Krystal Stack Showcase & Benchmark Chatbot combining
        SeniorPromptLoreQuestEngine, OpenVINO weight fingerprinting (SlovakLLMAdapter),
        and live mortar/UMA invariants into one unified application response.
        """
        if vital_hp != VITAL_MAX_HP:
            raise ContractViolation(
                f"Chatbot query vetoed: vital_hp={vital_hp} != {VITAL_MAX_HP} (Delta S = 0)",
                violation_code="ERR_CHATBOT_HP",
            )
        if not (0.0 <= uma_utilization < UMA_SATURATION_THRESHOLD):
            raise ContractViolation(
                f"Chatbot query vetoed: UMA {uma_utilization} >= {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
                violation_code="ERR_CHATBOT_UMA",
            )
        clean_q = query.strip()
        if not clean_q:
            raise ContractViolation("Chatbot query cannot be empty", violation_code="ERR_CHATBOT_EMPTY")

        bench = cls.evaluate_benchmark_turn(
            biome=biome,
            tribe=tribe,
            uma_utilization=uma_utilization,
            vital_hp=vital_hp,
            run_live_llm_probe=True,
        )
        low = clean_q.lower()
        mortar = bench["mortar_targeting_design"]["ballistic_solution"].get("high_arc_mortar", {})
        llm_probe = bench["llm_lore_quest_sample"]["llm_runtime_probe"]

        if "mortar" in low or "mortár" in low or "oblúk" in low:
            reply = (
                f"Mortár zameriavač drží vysoký oblúk {round(float(mortar.get('elevation_deg', 68.0)), 1)}° "
                f"(let {round(float(mortar.get('flight_time_s', 6.1)), 2)} s, vrchol {round(float(mortar.get('apex_height_m', 50.0)), 1)} m) "
                f"po osi hexov; zostáva {bench['hex_stepwise_plan']['step_count']} krokov."
            )
        elif "uma" in low or "výkon" in low or "tenzor" in low or "xerj" in low:
            reply = (
                f"Krystal jadro: OpenVINO odtlačok váh `{llm_probe.get('weight_fingerprint')}`, "
                f"TTFT {llm_probe.get('ttft_us')} µs, UMA={uma_utilization:.2f} (< 0.78 limit), "
                f"KMTTM-16D sedí v 38.4 KB L1d cache."
            )
        else:
            reply = (
                f"{bench['llm_lore_quest_sample']['colloquial_narrative_sk']} "
                f"[{bench['llm_lore_quest_sample']['formal_invariant_proof']}]"
            )

        return {
            "vital_max_hp": VITAL_MAX_HP,
            "query": clean_q,
            "reply": reply,
            "active_capabilities": [
                "SLOVAK_LLM_ADAPTER_SHA256",
                "GONIOMETRIC_HIGH_ARC_MORTAR",
                "HEX_STEPWISE_PLANNER",
                "VITAL_MAX_HP_6_GUARD",
            ],
            "telemetry": {
                "weight_fingerprint": llm_probe.get("weight_fingerprint"),
                "ttft_us": llm_probe.get("ttft_us"),
                "uma_utilization": uma_utilization,
                "turn_digest": bench["turn_digest"],
            },
        }
