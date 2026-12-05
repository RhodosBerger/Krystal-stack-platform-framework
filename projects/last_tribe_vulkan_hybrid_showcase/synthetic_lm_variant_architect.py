#!/usr/bin/env python3
"""
KRYSTAL STACK // SYNTHETIC SIMULATION LANGUAGE MODEL & RIGOROUS COMBINATORIAL ARCHITECT
========================================================================================
1. `SyntheticSimulationLanguageModel`: Extracts structured synthetic knowledge strictly labeled
   `SIMULATION_OUTPUT` from tensor/hologram/schedule simulations and produces versioned,
   reversible candidate variant modifications without promoting simulation claims to facts.
2. `CombinatorialExecutionModel`: Rigorous combinatorial synthesis model computing concrete
   executable components (weapon pairs, biome links, visual engine narrative render specs,
   and Techno-Mythic Noir tokens) from allowed numeric heuristics and superglobal coordinates.
3. Exports validated comprehensive JSON artifacts (`combinatorial_variations_matrix.json`,
   `visual_engine_narrative_protocols.json`) for Krystal V2 WebGL2, Godot 4 Vulkan, and BabylonJS.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (ContractViolation -> Delta S == 0)
  - Render(S) != S
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.combinatorial_matrix_content_forge import (
    GLOBAL_RUNTIME_VARS,
    SUPERGLOBAL_SYSTEM_COORDS,
    generate_purposeful_content_corpus,
    render_paired_synthesis_matrix_layer,
)
from projects.last_tribe_vulkan_hybrid_showcase.ml_decision_tensor_director import (
    ALLOWED_HEURISTIC_NUMERICS,
    BIOME_CATALOG,
    CRAFTABLE_RESOURCE_POOL,
    HeuristicDecisionTensorModel,
    LowMemMLTensorSimulationEngine,
    WorldAspectMLInferenceEngine,
    WorldSimulationParameters,
    validate_heuristic_combination,
)


CONFIG_OUTPUT_DIR: Path = Path(__file__).resolve().parent / "configs"


@dataclass(frozen=True)
class SyntheticInsight:
    """Epistemically tagged insight extracted solely from simulation telemetry."""

    insight_id: str
    source_simulation_id: str
    evidence_classification: str
    recommended_heuristic_shift: Tuple[int, ...]
    dominant_aspect: str
    rationale_lexicon: str
    projected_uma_budget: float


class SyntheticSimulationLanguageModel:
    """Domain language model extracting synthetic patterns from simulations to propose
    reversible candidate modifications of existing world/quest variants (`PATTERN_CANDIDATE`).
    """

    @staticmethod
    def extract_synthetic_knowledge(
        simulation_bundle: Dict[str, Any],
    ) -> SyntheticInsight:
        """Read passive simulation output (`SIMULATION_OUTPUT`) and synthesize a structured insight."""
        aspect_vec = simulation_bundle.get("inferred_aspect_vector")
        if not isinstance(aspect_vec, dict) or not aspect_vec:
            raise ContractViolation("simulation_bundle must include non-empty 'inferred_aspect_vector'.")

        uma_val = float(simulation_bundle.get("uma_budget", 0.42))
        if uma_val <= 0.0 or uma_val >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"Extracted simulation UMA {uma_val} violates constitutional cap < {UMA_SATURATION_THRESHOLD}."
            )

        dominant_aspect = max(aspect_vec.items(), key=lambda kv: float(kv[1]))[0]
        aspect_to_heuristics: Dict[str, Tuple[int, ...]] = {
            "economy_scarcity": (101, 103, 104),
            "peaceful_diplomacy": (101, 102, 105),
            "sacred_zone_sanctuary": (101, 105, 107),
            "frontier_exploration": (102, 105, 108),
            "synthetic_research": (102, 103, 104),
        }
        shift = aspect_to_heuristics.get(dominant_aspect, (101, 105, 108))
        validate_heuristic_combination(shift)

        sim_id = str(
            simulation_bundle.get("rendered_scenario", {}).get("scenario_code")
            or simulation_bundle.get("preset_id")
            or "SIM_BUNDLE"
        )
        insight_hash = hashlib.sha256(f"{sim_id}:{dominant_aspect}:{shift}".encode("utf-8")).hexdigest()[:10]
        rationale = (
            f"Fázové zosúladenie pre aspekt '{dominant_aspect}': preferovať relé kódy {list(shift)} "
            f"pod rozpočtom tepelnej dane UMA={round(uma_val, 3)}."
        )

        return SyntheticInsight(
            insight_id=f"INS_{insight_hash.upper()}",
            source_simulation_id=sim_id,
            evidence_classification="SIMULATION_EXTRACTED_PATTERN_CANDIDATE",
            recommended_heuristic_shift=shift,
            dominant_aspect=dominant_aspect,
            rationale_lexicon=rationale,
            projected_uma_budget=round(uma_val, 4),
        )

    @classmethod
    def modify_existing_variant(
        cls,
        baseline_variant: Dict[str, Any],
        insight: SyntheticInsight,
    ) -> Dict[str, Any]:
        """Produce a versioned candidate variant without mutating the baseline variant in-place."""
        if not isinstance(baseline_variant, dict) or "variant_id" not in baseline_variant:
            raise ContractViolation("baseline_variant must be a dictionary with 'variant_id'.")

        validated_heuristics = validate_heuristic_combination(insight.recommended_heuristic_shift)
        base_ver = int(baseline_variant.get("version", 1))
        next_ver = base_ver + 1

        # Preserve immutable copy and generate additive candidate modification
        candidate = dict(baseline_variant)
        candidate["parent_variant_id"] = baseline_variant["variant_id"]
        candidate["variant_id"] = f"{baseline_variant['variant_id']}_V{next_ver}_CANDIDATE"
        candidate["version"] = next_ver
        candidate["promotion_status"] = "PATTERN_CANDIDATE_AWAITING_VERIFY"
        candidate["heuristics"] = list(validated_heuristics)
        candidate["modified_by_insight"] = asdict(insight)
        candidate["vital_max_hp_invariant"] = VITAL_MAX_HP
        candidate["render_projection_only"] = True
        return candidate


class CombinatorialExecutionModel:
    """Rigorous execution & synthesis model translating combinatorial matrices into concrete
    playable components (biome sectors, weapon pairs, Lumen-8 cycles, visual engine specs).
    """

    VISUAL_ENGINE_PROTOCOLS: Tuple[Dict[str, Any], ...] = (
        {
            "engine_id": "KrystalEngineV2_WebGL2",
            "pipeline_mode": "TRIPLANAR_INSTANCED_SHADER",
            "frame_contract": "128B_SPSC_ZERO_COPY",
            "npu_shadow_offload": True,
            "narrative_projection_rule": "Render(S) != S via HUD SVG/CSS telemetry overlay",
            "memory_preset": "LOW_MEM_UMA_SHADOW_BALANCED",
        },
        {
            "engine_id": "Godot4_Vulkan_MultiMesh",
            "pipeline_mode": "FORWARD_PLUS_HEX_TERRAIN",
            "frame_contract": "MORTAR_HEX_TEMPLATE_V4",
            "npu_shadow_offload": True,
            "narrative_projection_rule": "Deterministic GDScript Quest Ledger signal stream",
            "memory_preset": "LOW_MEM_NPU_QUANT_INT8",
        },
        {
            "engine_id": "BabylonJS_XR_Canvas",
            "pipeline_mode": "PBR_LIGHTMAP_HOLOGRAM_OVERLAY",
            "frame_contract": "ASYNC_WASM_TENSOR_BRIDGE",
            "npu_shadow_offload": False,
            "narrative_projection_rule": "Spatial hologram placard bound to sanctuary totem nodes",
            "memory_preset": "LOW_MEM_STREAMING_CONSERVE",
        },
    )

    def __init__(self) -> None:
        self._decision_model = HeuristicDecisionTensorModel(seed=2026)
        self._aspect_engine = WorldAspectMLInferenceEngine(seed=2029)

    def synthesize_concrete_components(
        self,
        sample_count: int = 24,
        params: Optional[WorldSimulationParameters] = None,
    ) -> Dict[str, Any]:
        """Generate a concrete, validated package of combinatorial game components and visual protocols."""
        if isinstance(sample_count, bool) or not isinstance(sample_count, int) or not (4 <= sample_count <= 240):
            raise ContractViolation("sample_count must be an integer in [4, 240].")

        active_params = params or WorldSimulationParameters(
            heuristic_codes=[101, 103, 105, 108],
            cooperation_index=0.84,
            player_decision_bias=0.58,
            uma_budget_ratio=0.40,
            map_exploration_ratio=0.65,
            completed_main_quests=8,
            lumen8_cycle_step=5,
            synthetic_research_score=3400.0,
            fate_ratio_signal=480.0,
            active_psychological_profiles=["STOIC_MEDIATOR", "ANALYTICAL_CRYPTOGRAPHER"],
        )

        corpus_slice = generate_purposeful_content_corpus(limit=sample_count)
        inference_bundle = self._aspect_engine.infer_and_render_scenario(
            active_params,
            focus_aspect="frontier_exploration",
        )
        preset_sim = LowMemMLTensorSimulationEngine.simulate_tensor_and_render_preset(
            preset_id="LOW_MEM_NPU_QUANT_INT8",
            tensor_model=self._decision_model,
        )
        insight = SyntheticSimulationLanguageModel.extract_synthetic_knowledge(
            {**inference_bundle, "uma_budget": preset_sim["uma_budget"]}
        )

        # Concrete components synthesized directly from combinations
        concrete_components: List[Dict[str, Any]] = []
        coords: List[Tuple[int, int, int]] = []
        for idx, item in enumerate(corpus_slice):
            q = (idx % 6) - 2
            r = (idx // 6) - 1
            z = idx % 3
            coords.append((q, r, z))

            modified_variant = SyntheticSimulationLanguageModel.modify_existing_variant(
                {
                    "variant_id": item["content_id"],
                    "version": 1,
                    "biome_id": item["biome_id"],
                    "purpose_statement": item["purpose_statement"],
                    "material_pair": item["material_pair"],
                },
                insight=insight,
            )
            concrete_components.append(
                {
                    "component_index": idx + 1,
                    "component_id": f"COMP_{item['content_id']}",
                    "axial_coordinate": {"q": q, "r": r, "layer_z": z},
                    "quadrant": item["quadrant_label"],
                    "lumen8_cycle_slot": (idx % 8) + 1,
                    "synthetic_variant_candidate": modified_variant,
                }
            )

        matrix_layers = render_paired_synthesis_matrix_layer(
            matrix_a_rows=[[1.0, 0.4, 0.2], [0.3, 1.2, 0.5]],
            matrix_b_rows=[[0.8, 0.1], [0.5, 1.1], [0.2, 0.9]],
            coords=coords,
            layer_count=4,
        )

        return {
            "model_name": "CombinatorialExecutionModel_v1",
            "superglobals": dict(SUPERGLOBAL_SYSTEM_COORDS),
            "global_runtime_anchor": dict(GLOBAL_RUNTIME_VARS),
            "allowed_heuristics_catalog": {
                str(k): {"code": v["code"], "dimension": v["dimension"], "uma_cost": v["uma_cost"]}
                for k, v in ALLOWED_HEURISTIC_NUMERICS.items()
            },
            "concrete_component_count": len(concrete_components),
            "concrete_components": concrete_components,
            "paired_matrix_layer_synthesis": matrix_layers,
            "visual_engine_narrative_protocols": [
                {
                    **proto,
                    "bound_narrative_seed": insight.rationale_lexicon,
                    "bound_aspect_scores": inference_bundle["inferred_aspect_vector"],
                    "vital_max_hp_invariant": VITAL_MAX_HP,
                }
                for proto in self.VISUAL_ENGINE_PROTOCOLS
            ],
        }

    def export_comprehensive_json_artifacts(
        self,
        output_dir: Optional[Path] = None,
        sample_count: int = 24,
    ) -> Tuple[Path, Path]:
        """Write combinatorial variations JSON and visual-engine narrative protocols JSON."""
        target_dir = output_dir or CONFIG_OUTPUT_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        bundle = self.synthesize_concrete_components(sample_count=sample_count)

        variations_path = target_dir / "combinatorial_variations_matrix.json"
        protocols_path = target_dir / "visual_engine_narrative_protocols.json"

        variations_payload = {
            "schema_version": "1.0.0",
            "superglobals": bundle["superglobals"],
            "global_runtime_anchor": bundle["global_runtime_anchor"],
            "allowed_heuristics_catalog": bundle["allowed_heuristics_catalog"],
            "concrete_component_count": bundle["concrete_component_count"],
            "concrete_components": bundle["concrete_components"],
            "paired_matrix_layer_synthesis": bundle["paired_matrix_layer_synthesis"],
        }
        protocols_payload = {
            "schema_version": "1.0.0",
            "vital_max_hp_invariant": VITAL_MAX_HP,
            "uma_ceiling": UMA_SATURATION_THRESHOLD,
            "visual_engines": bundle["visual_engine_narrative_protocols"],
            "lexicon_style": "Techno-Mythic Noir",
            "render_projection_only": True,
        }

        variations_path.write_text(json.dumps(variations_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        protocols_path.write_text(json.dumps(protocols_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return variations_path, protocols_path


if __name__ == "__main__":
    v_path, p_path = CombinatorialExecutionModel().export_comprehensive_json_artifacts(sample_count=24)
    print(f"Exported: {v_path} & {p_path}")
