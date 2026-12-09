#!/usr/bin/env python3
"""Tests for SyntheticSimulationLanguageModel, CombinatorialExecutionModel, and JSON exports."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.synthetic_lm_variant_architect import (
    CombinatorialExecutionModel,
    SyntheticSimulationLanguageModel,
)


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "projects"
    / "last_tribe_vulkan_hybrid_showcase"
    / "synthetic_lm_variant_architect.py"
)


def test_zero_bare_asserts_in_synthetic_lm_architect() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0


def test_synthetic_lm_extracts_knowledge_and_proposes_safe_candidate_variant() -> None:
    sim_bundle = {
        "preset_id": "LOW_MEM_NPU_QUANT_INT8",
        "uma_budget": 0.34,
        "inferred_aspect_vector": {
            "economy_scarcity": 0.42,
            "peaceful_diplomacy": 0.89,
            "frontier_exploration": 0.61,
        },
        "rendered_scenario": {"scenario_code": "SCN_FRONTIER_CITADEL"},
    }
    insight = SyntheticSimulationLanguageModel.extract_synthetic_knowledge(sim_bundle)
    assert insight.dominant_aspect == "peaceful_diplomacy"
    assert insight.evidence_classification == "SIMULATION_EXTRACTED_PATTERN_CANDIDATE"

    baseline = {"variant_id": "VAR_001", "version": 1, "heuristics": [101]}
    candidate = SyntheticSimulationLanguageModel.modify_existing_variant(baseline, insight)
    assert baseline["version"] == 1  # Original baseline untouched
    assert candidate["version"] == 2
    assert candidate["promotion_status"] == "PATTERN_CANDIDATE_AWAITING_VERIFY"
    assert candidate["vital_max_hp_invariant"] == 6

    with pytest.raises(ContractViolation):
        SyntheticSimulationLanguageModel.extract_synthetic_knowledge(
            {**sim_bundle, "uma_budget": 0.85}
        )


def test_combinatorial_execution_model_and_exported_json_artifacts(tmp_path: Path) -> None:
    model = CombinatorialExecutionModel()
    var_path, proto_path = model.export_comprehensive_json_artifacts(
        output_dir=tmp_path,
        sample_count=24,
    )
    assert var_path.exists() and proto_path.exists()

    var_data = json.loads(var_path.read_text(encoding="utf-8"))
    proto_data = json.loads(proto_path.read_text(encoding="utf-8"))

    assert var_data["concrete_component_count"] == 24
    assert len(var_data["concrete_components"]) == 24
    assert len(var_data["paired_matrix_layer_synthesis"]["rendered_layers"]) == 4
    assert var_data["superglobals"]["VITAL_MAX_HP"] == 6
    assert var_data["superglobals"]["UMA_CEILING"] == UMA_SATURATION_THRESHOLD

    assert proto_data["render_projection_only"] is True
    assert len(proto_data["visual_engines"]) == 3
    engine_ids = {e["engine_id"] for e in proto_data["visual_engines"]}
    assert "KrystalEngineV2_WebGL2" in engine_ids
    assert "Godot4_Vulkan_MultiMesh" in engine_ids
    assert "BabylonJS_XR_Canvas" in engine_ids
