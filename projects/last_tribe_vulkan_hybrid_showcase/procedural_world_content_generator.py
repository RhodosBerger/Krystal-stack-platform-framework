#!/usr/bin/env python3
"""
KRYSTAL STACK // STANDALONE PROCEDURAL WORLD & MEANINGFUL CONTENT GENERATOR
===========================================================================
Standalone generator synthesizing cohesive multi-biome worlds, meaningful quest
nodes, sacred zone bindings, guarded crop fields, and passive hologram renders
from composed event/action pipelines and ML decision tensors.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (ContractViolation -> Delta S == 0)
  - Render(S) != S
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
from itertools import islice
from typing import Any, Dict, List, Optional, Sequence

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.event_action_composer import (
    ActionSpec,
    EventActionComposer,
    FourBranchHeterogeneousExecutor,
)
from projects.last_tribe_vulkan_hybrid_showcase.ml_decision_tensor_director import (
    BIOME_CATALOG,
    BiomeSacredZoneEngine,
    HeuristicDecisionTensorModel,
    InfiniteStoryHologramGenerator,
    WorldAspectMLInferenceEngine,
    WorldSimulationParameters,
    validate_heuristic_combination,
)


class ProceduralWorldContentGenerator:
    """Synthesizes complete procedural world instances enriched with composed ethical
    events, sacred biome sites, and ML-projected narrative content.
    """

    def __init__(
        self,
        decision_model: Optional[HeuristicDecisionTensorModel] = None,
        aspect_engine: Optional[WorldAspectMLInferenceEngine] = None,
    ) -> None:
        self._decision_model = decision_model or HeuristicDecisionTensorModel(seed=2026)
        self._aspect_engine = aspect_engine or WorldAspectMLInferenceEngine(seed=2029)
        self._executor = FourBranchHeterogeneousExecutor(
            decision_model=self._decision_model,
            aspect_engine=self._aspect_engine,
        )
        self._hologram_stream = InfiniteStoryHologramGenerator(self._aspect_engine)

    def generate_meaningful_world(
        self,
        world_seed: int,
        params: WorldSimulationParameters,
        story_branch: str = "BRANCH_PEACEFUL_RESTORATION",
        focus_aspect: str = "frontier_exploration",
        event_horizon: int = 3,
    ) -> Dict[str, Any]:
        """Procedurally generate a cohesive world bundle combining 4 parallel compute branches,
        composed ethical events/actions per sector, sacred biome totems, and holographic projections.
        """
        if isinstance(world_seed, bool) or not isinstance(world_seed, int) or world_seed < 0:
            raise ContractViolation("world_seed must be a non-negative integer.")
        if isinstance(event_horizon, bool) or not isinstance(event_horizon, int) or not (1 <= event_horizon <= 12):
            raise ContractViolation("event_horizon must be an integer in [1, 12].")

        validated_heuristics = validate_heuristic_combination(params.heuristic_codes)

        # 1. Execute the 4 contention-free parallel compute branches
        parallel_bundle = self._executor.execute_four_parallel_branches(
            params=params,
            focus_aspect=focus_aspect,
        )

        # 2. Generate sacred biome zones & totems for all cataloged biomes
        sacred_biomes = BiomeSacredZoneEngine.generate_all_biomes(validated_heuristics)

        # 3. Pull deterministic story events + hologram simulations
        holo_events = list(
            islice(
                self._hologram_stream.iter_infinite_story_holograms(
                    params=params,
                    story_branch=story_branch,
                    focus_aspect=focus_aspect,
                ),
                event_horizon,
            )
        )

        # 4. Compose meaningful quest/action content grounded in each selected biome
        meaningful_content: List[Dict[str, Any]] = []
        for idx, holo_ev in enumerate(holo_events):
            biome = BIOME_CATALOG[(world_seed + idx) % len(BIOME_CATALOG)]
            action_a = ActionSpec(
                action_id=f"ACT_{world_seed}_{idx}_SURVEY",
                verb="ATTUNE_RELAY_NODE",
                ethical_frame="TRUTH_PROVENANCE",
                uma_cost=0.14,
                is_violent=False,
                score_delta=20,
            )
            action_b = ActionSpec(
                action_id=f"ACT_{world_seed}_{idx}_SANCTUARY",
                verb="EXCHANGE_SYNTHETIC_SAMPLE",
                ethical_frame="COMMONS_RESTORATION",
                uma_cost=0.16,
                is_violent=False,
                score_delta=25,
            )
            composed = EventActionComposer.compose_meaningful_event(
                event_title=f"{holo_ev['systematic_pattern']} v sektore {biome['lexicon_title']}",
                biome_id=biome["biome_id"],
                actions=[action_a, action_b],
                unique_ethical_contribution=f"Obnova rovnováhy uzla #{idx + 1} v {biome['biome_id']}",
                heuristic_codes=validated_heuristics,
            )
            composed["linked_hologram_event_id"] = holo_ev["event_id"]
            meaningful_content.append(composed)

        world_hash = hashlib.sha256(
            f"world:{world_seed}:{validated_heuristics}:{story_branch}".encode("utf-8")
        ).hexdigest()[:16]

        return {
            "world_instance_id": f"WLD_{world_hash.upper()}",
            "world_seed": world_seed,
            "story_branch": story_branch,
            "focus_aspect": focus_aspect,
            "parallel_execution_summary": {
                "branches": parallel_bundle["parallel_branches_executed"],
                "elapsed_ms": parallel_bundle["elapsed_ms"],
                "render_preset": parallel_bundle["branch_1_render_prepass"]["preset_id"],
                "hardware_devices": parallel_bundle["branch_4_telemetry_audit"]["hardware"]["available_devices"],
            },
            "unified_world_map": parallel_bundle["branch_2_ml_inference"]["unified_map"],
            "sacred_biome_zones": sacred_biomes,
            "meaningful_composed_events": meaningful_content,
            "uma_ceiling": UMA_SATURATION_THRESHOLD,
            "vital_max_hp_invariant": VITAL_MAX_HP,
            "render_projection_only": True,
        }


PURPOSEFUL_PREMODEL_PHASES: Tuple[Dict[str, str], ...] = (
    {
        "step_id": "SEQ_01_TOPOLOGY_SKELETON",
        "purpose": "Establish low-memory spatial connectivity scaffold between sectors",
        "interaction_trigger": "ATTUNE_TOTEM",
    },
    {
        "step_id": "SEQ_02_ETHICAL_COMMONS_FRAME",
        "purpose": "Anchor peaceful-first commons ownership and unique ethical contribution",
        "interaction_trigger": "COOPERATIVE_BRIDGE_TREATY",
    },
    {
        "step_id": "SEQ_03_PUZZLE_SEAL_OUTLINE",
        "purpose": "Place unresolved cipher lock placeholders awaiting player deduction",
        "interaction_trigger": "SOLVE_CIPHER_LOCK",
    },
    {
        "step_id": "SEQ_04_SYNTHETIC_ECONOMY_SLOT",
        "purpose": "Reserve research synthesis & Lumen-8 offer sockets pre-harvest",
        "interaction_trigger": "HARVEST_SYNTHETIC_BATCH",
    },
)


class PurposefulWorldPremodelEngine:
    """Builds purposeful pre-model sequences sketching an incomplete world scaffold
    that progressively completes ('ink-in') deterministically via player interaction.
    """

    @staticmethod
    def build_purposeful_premodel_sequences(
        world_seed: int,
        biome_id: str,
    ) -> Dict[str, Any]:
        if isinstance(world_seed, bool) or not isinstance(world_seed, int) or world_seed < 0:
            raise ContractViolation("world_seed must be a non-negative integer.")
        known_biomes = {b["biome_id"] for b in BIOME_CATALOG}
        if biome_id not in known_biomes:
            raise ContractViolation(f"Unknown biome_id '{biome_id}'.")

        sequences = []
        for idx, spec in enumerate(PURPOSEFUL_PREMODEL_PHASES, start=1):
            node_hash = hashlib.sha256(f"{world_seed}:{biome_id}:{spec['step_id']}".encode("utf-8")).hexdigest()[:10]
            sequences.append(
                {
                    "order": idx,
                    "step_id": spec["step_id"],
                    "purpose": spec["purpose"],
                    "required_interaction": spec["interaction_trigger"],
                    "scaffold_node_id": f"SCF_{node_hash.upper()}",
                    "state": "PREMODEL_SCAFFOLD",
                    "inpainted_detail": None,
                }
            )

        return {
            "world_seed": world_seed,
            "biome_id": biome_id,
            "completion_ratio": 0.0,
            "sequences": sequences,
            "render_projection_only": True,
            "vital_max_hp_invariant": VITAL_MAX_HP,
        }

    @staticmethod
    def refine_world_via_interaction(
        premodel: Dict[str, Any],
        interaction_type: str,
        player_note: str = "",
    ) -> Dict[str, Any]:
        """Fill in matching scaffold segments of the pre-modeled world through valid interaction."""
        allowed_triggers = {p["interaction_trigger"] for p in PURPOSEFUL_PREMODEL_PHASES}
        if interaction_type not in allowed_triggers:
            raise ContractViolation(
                f"Invalid world refinement interaction '{interaction_type}' (Delta S = 0)."
            )

        updated_sequences = []
        matched = False
        completed_count = 0
        for node in premodel["sequences"]:
            node_copy = dict(node)
            if node_copy["required_interaction"] == interaction_type and node_copy["state"] == "PREMODEL_SCAFFOLD":
                node_copy["state"] = "INTERACTION_COMPLETED"
                detail_suffix = f" ({player_note.strip()})" if player_note.strip() else ""
                node_copy["inpainted_detail"] = (
                    f"Resolved {node_copy['step_id']} via {interaction_type}{detail_suffix}"
                )
                matched = True
            if node_copy["state"] == "INTERACTION_COMPLETED":
                completed_count += 1
            updated_sequences.append(node_copy)

        if not matched:
            raise ContractViolation(
                f"No remaining unresolved scaffold awaits interaction '{interaction_type}' (Delta S = 0)."
            )

        ratio = round(completed_count / len(updated_sequences), 4)
        return {
            **premodel,
            "completion_ratio": ratio,
            "sequences": updated_sequences,
        }
