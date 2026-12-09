"""
KRYSTAL-STACK × LAST TRIBE // SPATIAL MOVEMENT BOUNDS, RICH ADVENTURE VECTORS,
PARALLEL AI STORY MICROSERVICE & PROJECT GENIE KEYFRAME BUNDLER
===========================================================================
Defines hard spatial play-field movement boundaries ("mantinely pohybu"),
a 6-vector adventure traversal spectrum, exploration event triggers, a parallel
non-blocking AI story query microservice, and Project Genie frame export contracts.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (delta_s == 0 on boundary/saturation veto)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import concurrent.futures
import threading
from typing import Any, Dict, List, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation


HEX_DIRECTIONS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
)

MOVEMENT_VECTOR_MODES: Dict[str, Dict[str, Any]] = {
    "STEP_ADJACENT": {"range_hex": 1, "ignores_obstacles": False, "uma_cost": 0.01},
    "CRYO_GLIDE_CHAIN": {"range_hex": 2, "ignores_obstacles": False, "uma_cost": 0.02},
    "BLINK_LEAP": {"range_hex": 3, "ignores_obstacles": True, "uma_cost": 0.04},
    "PORTAL_PHASE_WARP": {"range_hex": 6, "ignores_obstacles": True, "uma_cost": 0.05},
    "HOOK_GRAPPLE_SWING": {"range_hex": 4, "ignores_obstacles": False, "uma_cost": 0.03},
    "FLANK_ARC_DASH": {"range_hex": 2, "ignores_obstacles": True, "uma_cost": 0.03},
}

ADVENTURE_DISCOVERY_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "trigger_id": "ADV_ANCIENT_RELIC_CACHE",
        "title": "Skrýša Starovekého Reliktu",
        "reward": "+1 Zdroj Kryštál / +1 Artefakt build",
        "lore_seed": "Pod prasknutým čadičom žiari rezonančné jadro z éry Prvého Kruhu.",
    },
    {
        "trigger_id": "ADV_WHISPERING_OBELISK",
        "title": "Šepkajúci Obelisk Znalostí",
        "reward": "Odomknutá prediktívna trasa NPC na 3 ťahy",
        "lore_seed": "Runy na povrchu odhaľujú tajný presun hliadok skôr než vyrazia.",
    },
    {
        "trigger_id": "ADV_GROVE_SPRING_BLESSING",
        "title": "Požehnanie Lesného Prameňa",
        "reward": "+1 HP (max 6) + +18 Sims Social/Comfort",
        "lore_seed": "Bioluminiscentná voda obnovuje kryštálovú schránku aj morálku družiny.",
    },
    {
        "trigger_id": "ADV_VOID_BREACH_ENCOUNTER",
        "title": "Prerazenie Prázdnoty",
        "reward": "Príliv posíl + nový Minecraft biomový chunk",
        "lore_seed": "Hranica sveta sa chveje a prepúšťa neznáme sily z vedľajšieho sektora.",
    },
)


class SpatialMovementBoundsSolver:
    """Enforces playfield boundaries (mantinely) & generates multi-vector adventure movement options."""

    def __init__(self, *, max_axial_radius: int = 8, world_bound_m: float = 42.0) -> None:
        if max_axial_radius < 2 or max_axial_radius > 24:
            raise ContractViolation("max_axial_radius must be in [2, 24]", violation_code="ERR_BND_RAD")
        if world_bound_m < 8.0:
            raise ContractViolation("world_bound_m too small (< 8.0m)", violation_code="ERR_BND_WORLD")
        self.max_axial_radius = max_axial_radius
        self.world_bound_m = world_bound_m

    def is_within_bounds(self, q: int, r: int, *, blocked_coords: set[Tuple[int, int]] | None = None) -> bool:
        axial_dist = (abs(q) + abs(r) + abs(q + r)) // 2
        if axial_dist > self.max_axial_radius:
            return False
        if blocked_coords and (q, r) in blocked_coords:
            return False
        return True

    def compute_movement_spectrum(
        self,
        *,
        origin_q: int,
        origin_r: int,
        blocked_coords: List[Tuple[int, int]] | None = None,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("Movement spectrum vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_MOV_UMA")

        blocked = set(blocked_coords or ())
        if not self.is_within_bounds(origin_q, origin_r, blocked_coords=None):
            raise ContractViolation(
                f"Origin ({origin_q}, {origin_r}) outside arena bounds R={self.max_axial_radius} (ΔS=0)",
                violation_code="ERR_MOV_OUT_OF_BOUNDS",
            )

        spectrum: Dict[str, List[Dict[str, int]]] = {}
        total_reachable = 0
        for mode_name, cfg in MOVEMENT_VECTOR_MODES.items():
            rng = int(cfg["range_hex"])
            opts: List[Dict[str, int]] = []
            for dq in range(-rng, rng + 1):
                for dr in range(-rng, rng + 1):
                    step_dist = (abs(dq) + abs(dr) + abs(dq + dr)) // 2
                    if step_dist == 0 or step_dist > rng:
                        continue
                    tq, tr = origin_q + dq, origin_r + dr
                    if not self.is_within_bounds(tq, tr, blocked_coords=None if cfg["ignores_obstacles"] else blocked):
                        continue
                    opts.append({"q": tq, "r": tr, "dist": step_dist})
            opts.sort(key=lambda c: (c["dist"], c["q"], c["r"]))
            capped = opts[:12]
            spectrum[mode_name] = capped
            total_reachable += len(capped)

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "bounds": {"max_axial_radius": self.max_axial_radius, "world_bound_m": self.world_bound_m},
            "origin": {"q": origin_q, "r": origin_r},
            "movement_modes_count": len(spectrum),
            "total_vector_candidates": total_reachable,
            "spectrum": spectrum,
        }


class AdventureParallelAIMicroservice:
    """Runs procedural adventure discovery selection & parallel AI narrative synthesis."""

    @classmethod
    def dispatch_parallel_story_query(
        cls,
        *,
        q: int,
        r: int,
        biome: str = "LUSH_FOREST",
        movement_mode: str = "BLINK_LEAP",
        allow_live_llm: bool = False,
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("Parallel story microservice vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_ADV_UMA")

        idx = abs(q * 7 + r * 13 + len(biome)) % len(ADVENTURE_DISCOVERY_CATALOG)
        trigger = ADVENTURE_DISCOVERY_CATALOG[idx]

        def _query_ai() -> Tuple[str, str]:
            if allow_live_llm:
                try:
                    from krystal_bot.llm_gateway import KrystalLLMGateway

                    res = KrystalLLMGateway().complete(
                        prompt=f"1-sentence Slovak adventure narration for {trigger['title']} in {biome} after {movement_mode}.",
                        max_tokens=64,
                        timeout=2.0,
                    )
                    if isinstance(res, str) and res.strip():
                        return res.strip(), "LIVE_AI_PIPELINE"
                except Exception:
                    pass
            return (
                f"[{movement_mode} @ ({q},{r}) · {biome}] {trigger['title']}: {trigger['lore_seed']} Odmena: {trigger['reward']}.",
                "PARALLEL_DETERMINISTIC_STORY_FALLBACK",
            )

        def _build_genie_frame_spec() -> Dict[str, Any]:
            return {
                "project_genie_ready": True,
                "camera_preset": "DOTA2_BIRDS_EYE_FOV_0.56",
                "world_bounds_radius": 42.0,
                "anchor_coord": [q, r],
                "biome": biome,
                "recommended_screenshots_dir": "browser_evidence/",
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_story = pool.submit(_query_ai)
            f_genie = pool.submit(_build_genie_frame_spec)
            narration, ai_source = f_story.result()
            genie_spec = f_genie.result()

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "adventure_trigger": trigger,
            "movement_mode": movement_mode,
            "ai_story_source": ai_source,
            "ai_narration": narration,
            "project_genie_export": genie_spec,
        }


class UMABandwidthAdaptiveScaler:
    """Dedicated adaptive UMA bus scaler independent of zero-copy 128B transport.

    Partitions UMA headroom safely across Scene-1 light scanout, Scene-2 shadow prefetch,
    and AI/inference passes while enforcing UMA < 0.78 (Delta S == 0 on veto).
    """

    @classmethod
    def allocate_budget(
        cls,
        *,
        uma_utilization: float = 0.36,
        total_host_uma_mb: float = 16384.0,
        historical_runs_mb: List[float] | None = None,
        scene_1_duty_pct: float = 0.24,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("UMA Scaler vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_UMA_SCALER_VETO")
        hist = [float(x) for x in (historical_runs_mb or [420.0, 480.0, 512.0])]
        ema_mb = hist[0]
        for v in hist[1:]:
            ema_mb = ema_mb * 0.60 + v * 0.40
        headroom_ratio = max(0.05, UMA_SATURATION_THRESHOLD - uma_utilization)
        safe_pool_mb = round(total_host_uma_mb * headroom_ratio * 0.55, 2)
        predicted_scene2_mb = round(min(safe_pool_mb, ema_mb * 1.12), 2)
        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "uma_utilization": round(uma_utilization, 4),
            "headroom_to_cap": round(headroom_ratio, 4),
            "scene_1_duty_pct": round(scene_1_duty_pct, 3),
            "ema_historical_mb": round(ema_mb, 2),
            "predicted_scene2_allocation_mb": predicted_scene2_mb,
            "zero_copy_ring_reserved_mb": 64.0,
            "scaling_tier": "SHADOW_PREFETCH_ENABLED" if scene_1_duty_pct <= 0.35 else "RASTER_PRIORITY_THROTTLED",
        }


class HardwareSemaphoreScenePipeline:
    """Hardware-accelerated semaphore orchestrator running Scene #2 speculative compute
    in parallel once Scene #1 settles into light residual UI/entity display duties.
    """

    _scene2_semaphore = threading.Semaphore(1)

    @classmethod
    def orchestrate_dual_scene(
        cls,
        *,
        scene_1_phase: str = "LIGHT_DISPLAY_ONLY",
        scene_1_duty_pct: float = 0.22,
        historical_runs_mb: List[float] | None = None,
        scene_2_prompt: str = "AAA Dota birds-eye glacier nexus 3 NPCs",
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        budget = UMABandwidthAdaptiveScaler.allocate_budget(
            uma_utilization=uma_utilization,
            historical_runs_mb=historical_runs_mb,
            scene_1_duty_pct=scene_1_duty_pct,
        )
        can_prefetch = scene_1_phase == "LIGHT_DISPLAY_ONLY" and scene_1_duty_pct <= 0.35
        scene_2_result: Dict[str, Any] | None = None
        sem_state = "SCENE_1_HEAVY_COMPUTE_LOCKED"

        if can_prefetch and cls._scene2_semaphore.acquire(blocking=False):
            try:
                sem_state = "SCENE_2_PREFETCHING_PARALLEL"
                from projects.last_tribe_vulkan_hybrid_showcase.procedural_scene_compositor import (
                    PromptCompositionSolver,
                )

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(
                        PromptCompositionSolver.compile_from_prompt,
                        prompt_text=scene_2_prompt,
                        uma_utilization=uma_utilization,
                    )
                    scene_2_result = fut.result()
            finally:
                cls._scene2_semaphore.release()

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "semaphore_state": sem_state,
            "scene_1_phase": scene_1_phase,
            "uma_scaler": budget,
            "scene_2_prefetched": scene_2_result is not None,
            "scene_2_bundle_receipt": scene_2_result["composition_receipt"] if scene_2_result else None,
            "scene_2_heuristic_score": (
                scene_2_result["heuristic_combinations"]["mean_heuristic_score"] if scene_2_result else None
            ),
        }
