#!/usr/bin/env python3
"""
KRYSTAL STACK // COMBINATORIAL PURPOSEFUL CONTENT FORGE & LAYERED MATRIX SYNTHESIS
===================================================================================
Provides:
  1. Massive Purposeful Content Corpus (1,200+ distinct purpose-bound world blueprints
     synthesized orthogonally from Biomes x Ethical Purposes x Material Pairs x Quadrants).
  2. Superglobal & Global Coordinate State Anchors (`SUPERGLOBAL_SYSTEM_COORDS`, `GLOBAL_RUNTIME_VARS`)
     protecting constitutional invariants (`VITAL_MAX_HP == 6`, `UMA < 0.78`).
  3. Callable Projection Functions (`render_paired_synthesis_matrix_layer`,
     `partition_system_coordinates`) computing multi-layer paired matrix syntheses via
     `TensorMatrix` and partitioning world coordinates meaningfully (`Render(S) != S`).

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (ContractViolation -> Delta S == 0)
  - Render(S) != S
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from krystal_kernel.keras_tensor_math_engine import TensorMatrix
from projects.last_tribe_vulkan_hybrid_showcase.ml_decision_tensor_director import (
    BIOME_CATALOG,
    CRAFTABLE_RESOURCE_POOL,
)


# ---------------------------------------------------------------------------
# 1. Immutable Superglobal & Controlled Global Coordinate Variables
# ---------------------------------------------------------------------------

SUPERGLOBAL_SYSTEM_COORDS: Mapping[str, Any] = MappingProxyType(
    {
        "VITAL_MAX_HP": VITAL_MAX_HP,
        "UMA_CEILING": UMA_SATURATION_THRESHOLD,
        "LUMEN8_CYCLES": 8,
        "BIWEEKLY_SCHEDULE_DAYS": 14,
        "TWELVE_STEP_WIDTH": 12,
        "MATRIX_DIM": 12,
        "COORDINATE_AXES": ("q_axial", "r_axial", "layer_z", "phase_t"),
    }
)

GLOBAL_RUNTIME_VARS: Dict[str, Any] = {
    "origin_qr": (0, 0),
    "active_layer_depth": 4,
    "coord_quadrant_labels": (
        "NORTH_ZENITH_SANCTUARY",
        "EAST_AMBER_CONDUIT",
        "SOUTH_BASALT_TRENCH",
        "WEST_NOIR_ARCHIVE",
    ),
}


def update_global_runtime_coord_origin(new_q: int, new_r: int, active_layers: int) -> Dict[str, Any]:
    """Controlled mutator for runtime global coordinate origin (superglobals remain immutable)."""
    if isinstance(new_q, bool) or not isinstance(new_q, int) or isinstance(new_r, bool) or not isinstance(new_r, int):
        raise ContractViolation("Coordinate origin (new_q, new_r) must use integer axial coordinates.")
    if isinstance(active_layers, bool) or not isinstance(active_layers, int) or not (1 <= active_layers <= 12):
        raise ContractViolation("active_layers must be an integer in [1, 12].")

    GLOBAL_RUNTIME_VARS["origin_qr"] = (new_q, new_r)
    GLOBAL_RUNTIME_VARS["active_layer_depth"] = active_layers
    return dict(GLOBAL_RUNTIME_VARS)


# ---------------------------------------------------------------------------
# 2. Orthogonal Axes Yielding 1,200+ Purposeful World-Content Templates
# ---------------------------------------------------------------------------

PURPOSEFUL_MISSION_ARCHETYPES: Tuple[Dict[str, str], ...] = (
    {"code": "ARCH_RESTORE_RELAY", "purpose": "Restore damaged optical-mythic relay alignment", "ethics": "COMMONS_RESTORATION"},
    {"code": "ARCH_CIPHER_SANCTUARY", "purpose": "Unlock sealed rune-circuit without bloodshed", "ethics": "PEACEFUL_STEWARDSHIP"},
    {"code": "ARCH_SYNTHETIC_CURE", "purpose": "Synthesize amber-glass reagent for settlement", "ethics": "FAIR_RECIPROCITY"},
    {"code": "ARCH_TROOP_FORECAST", "purpose": "Calibrate horizon sensor to warn neighbors", "ethics": "SANCTUARY_DEFENSE"},
    {"code": "ARCH_LEDGER_AUDIT", "purpose": "Verify provenance of missing caravan manifest", "ethics": "TRUTH_PROVENANCE"},
    {"code": "ARCH_CROP_PERIMETER", "purpose": "Shield biweekly crop plots and configure alerts", "ethics": "COMMONS_RESTORATION"},
    {"code": "ARCH_TOTEM_RESONANCE", "purpose": "Stabilize sacred biome totem to curb aggression", "ethics": "PEACEFUL_STEWARDSHIP"},
    {"code": "ARCH_PARALLEL_TREATY", "purpose": "Negotiate duo/squad resource-sharing pact", "ethics": "FAIR_RECIPROCITY"},
    {"code": "ARCH_HOLOGRAM_CALIBRATE", "purpose": "Reconstruct archive hologram from manual specs", "ethics": "TRUTH_PROVENANCE"},
    {"code": "ARCH_COOP_BRIDGE", "purpose": "Anchor unified inter-biome world crossing", "ethics": "COMMONS_RESTORATION"},
)


def generate_purposeful_content_corpus(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Generate a massive orthogonal corpus (6 biomes x 10 purposes x 5 pairs x 4 quadrants = 1,200)
    of functional, ethically tagged content blueprints so generators always have rich source material.
    """
    if limit is not None and limit <= 0:
        raise ContractViolation("limit must be positive when provided.")

    quadrants = GLOBAL_RUNTIME_VARS["coord_quadrant_labels"]
    resource_pairs: List[Tuple[str, str]] = [
        (CRAFTABLE_RESOURCE_POOL[i], CRAFTABLE_RESOURCE_POOL[(i + 1) % len(CRAFTABLE_RESOURCE_POOL)])
        for i in range(5)
    ]

    corpus: List[Dict[str, Any]] = []
    for biome in BIOME_CATALOG:
        for arch in PURPOSEFUL_MISSION_ARCHETYPES:
            for mat_a, mat_b in resource_pairs:
                for q_idx, quadrant in enumerate(quadrants):
                    uid = hashlib.sha256(
                        f"{biome['biome_id']}:{arch['code']}:{mat_a}:{mat_b}:{quadrant}".encode("utf-8")
                    ).hexdigest()[:12]
                    corpus.append(
                        {
                            "content_id": f"CNT_{uid.upper()}",
                            "biome_id": biome["biome_id"],
                            "archetype": arch["code"],
                            "purpose_statement": f"{arch['purpose']} in {biome['lexicon_title']} [{quadrant}]",
                            "ethical_frame": arch["ethics"],
                            "material_pair": [mat_a, mat_b],
                            "quadrant_index": q_idx,
                            "quadrant_label": quadrant,
                            "vital_max_hp_invariant": SUPERGLOBAL_SYSTEM_COORDS["VITAL_MAX_HP"],
                        }
                    )
                    if limit is not None and len(corpus) >= limit:
                        return corpus
    return corpus


# ---------------------------------------------------------------------------
# 3. Coordinate Partitioning & Multi-Layer Paired Synthesis Matrix Rendering
# ---------------------------------------------------------------------------

def partition_system_coordinates(
    coords: Sequence[Tuple[int, int, int]],
) -> Dict[str, List[Dict[str, int]]]:
    """Partition 3D system axial coordinates `(q, r, layer_z)` relative to GLOBAL_RUNTIME_VARS
    origin into meaningful spatial quadrants without mutating authority state.
    """
    if len(coords) == 0:
        raise ContractViolation("coords must contain at least one (q, r, layer_z) tuple.")

    oq, or_ = GLOBAL_RUNTIME_VARS["origin_qr"]
    labels = GLOBAL_RUNTIME_VARS["coord_quadrant_labels"]
    buckets: Dict[str, List[Dict[str, int]]] = {lbl: [] for lbl in labels}

    for item in coords:
        if len(item) != 3:
            raise ContractViolation("Each coordinate entry must be a 3-tuple (q, r, layer_z).")
        q, r, z = item
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (q, r, z)):
            raise ContractViolation("Coordinate components (q, r, layer_z) must be integers.")

        dq = q - oq
        dr = r - or_
        if dq >= 0 and dr >= 0:
            target = labels[0]
        elif dq >= 0 and dr < 0:
            target = labels[1]
        elif dq < 0 and dr < 0:
            target = labels[2]
        else:
            target = labels[3]

        buckets[target].append({"q": q, "r": r, "layer_z": z, "rel_q": dq, "rel_r": dr})

    return buckets


def render_paired_synthesis_matrix_layer(
    matrix_a_rows: Sequence[Sequence[float]],
    matrix_b_rows: Sequence[Sequence[float]],
    coords: Sequence[Tuple[int, int, int]],
    layer_count: int = 3,
) -> Dict[str, Any]:
    """Callable layer-drawing synthesis computing paired matrix product `M_synth = M_A @ M_B`,
    deriving combinatorial layer signatures, and projecting coordinate partitions (`Render(S) != S`).
    """
    if isinstance(layer_count, bool) or not isinstance(layer_count, int) or not (1 <= layer_count <= 8):
        raise ContractViolation("layer_count must be an integer in [1, 8].")

    mat_a = TensorMatrix([list(r) for r in matrix_a_rows], name="synth_pair_A")
    mat_b = TensorMatrix([list(r) for r in matrix_b_rows], name="synth_pair_B")
    if mat_a.cols != mat_b.rows:
        raise ContractViolation(
            f"Incompatible paired matrix dimensions for synthesis: {mat_a.shape} vs {mat_b.shape}."
        )

    mat_synth = mat_a.matmul(mat_b)
    partitions = partition_system_coordinates(coords)

    rendered_layers: List[Dict[str, Any]] = []
    for layer_idx in range(layer_count):
        scale = round(1.0 + 0.15 * layer_idx, 3)
        scaled_rows = [[round(val * scale, 4) for val in row] for row in mat_synth.data]
        layer_energy = round(sum(abs(v) for row in scaled_rows for v in row), 4)
        rendered_layers.append(
            {
                "layer_index": layer_idx,
                "layer_scale": scale,
                "matrix_shape": list(mat_synth.shape),
                "synthesized_matrix": scaled_rows,
                "combinatorial_energy": layer_energy,
                "coordinate_partition_counts": {k: len(v) for k, v in partitions.items()},
            }
        )

    return {
        "render_projection_only": True,
        "superglobals": dict(SUPERGLOBAL_SYSTEM_COORDS),
        "global_origin_qr": GLOBAL_RUNTIME_VARS["origin_qr"],
        "paired_synthesis_shape": list(mat_synth.shape),
        "rendered_layers": rendered_layers,
        "partitioned_coordinates": partitions,
    }
