#!/usr/bin/env python3
"""
KRYSTAL STACK // PROCEDURAL RENDER ALGORITHMIC VARIATIONS & RUBIK'S CUBE ORIENTATION RULESETS
==============================================================================================
Exact group-theoretic 3x3x3 Rubik's Cube engine (54-facelet projection + cubie parity &
corner/edge twist invariants + full 24-element SO(3) chiral octahedral orientation group)
paired with procedural rendering variation analysis (`27 cubies x 64B = 1728B` zero-copy slabs,
Shannon facelet transition entropy, algorithm comparison matrix) and dynamic Ruleset Template
insertion directly into `shuffle_mod_ruleset_engine.SHUFFLE_RULESETS`.

Constitutional & Mathematical Invariants:
  - Sum of corner orientations == 0 (mod 3)
  - Sum of edge orientations == 0 (mod 2)
  - Corner permutation parity == Edge permutation parity
  - VITAL_MAX_HP == 6, UMA < 0.78, TEMP <= 75.0 C (`ContractViolation -> Delta S == 0`)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)
from projects.last_tribe_vulkan_hybrid_showcase.pattern_algorithm_abstractions import (
    KrystalConstitutionalZ3Gate,
)
from projects.last_tribe_vulkan_hybrid_showcase.shuffle_mod_ruleset_engine import (
    SHUFFLE_RULESETS,
    ShuffleRulesetSpec,
    run_ruleset_shuffle_mod,
)
from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine import (
    PreciseGeometricLayoutSolver,
    LAYOUT_LOOP_LIBRARY,
    verify_layout_non_overlapping,
)

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )

FACES: Tuple[str, ...] = ("U", "R", "F", "D", "L", "B")
FACE_HEX_COLORS: Dict[str, str] = {
    "U": "#f8fafc",  # White
    "R": "#ef4444",  # Red
    "F": "#22c55e",  # Green
    "D": "#eab308",  # Yellow
    "L": "#f97316",  # Orange
    "B": "#3b82f6",  # Blue
}

_VALID_MOVE_RE = re.compile(r"^([URFDLBxyz])([2']?)$")


@dataclass(frozen=True)
class RubikPatternTemplate:
    template_id: str
    title_sk: str
    title_en: str
    moves: str
    group_order: int
    symmetry_class: str
    inserted_ruleset_id: str
    preferred_type_cycle: Tuple[str, ...]
    render_mode: str
    description: str


RUBIK_PATTERN_TEMPLATES: Dict[str, RubikPatternTemplate] = {
    "RUBIK_SOLVED_IDENTITY": RubikPatternTemplate(
        template_id="RUBIK_SOLVED_IDENTITY",
        title_sk="Riešená Kryštálová Identita (Order 1)",
        title_en="Solved Crystal Identity Anchor",
        moves="",
        group_order=1,
        symmetry_class="O_h_FULL_CUBE",
        inserted_ruleset_id="RULESET_RUBIK_IDENTITY_MONOTONIC",
        preferred_type_cycle=("TYPE_AFFILIATE_OFFER", "TYPE_TELEMETRY_GUARD", "TYPE_EDITORIAL_KSPP"),
        render_mode="WEBGL2_VOXEL_27",
        description="Zero-entropy baseline cube state anchoring face normals & shader axes.",
    ),
    "RUBIK_SUPERFLIP": RubikPatternTemplate(
        template_id="RUBIK_SUPERFLIP",
        title_sk="Superflip Symetria Všetkých 12 Hrán (Order 2)",
        title_en="Superflip All-Edge Flip Symmetry",
        moves="U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2",
        group_order=2,
        symmetry_class="CENTRAL_ANTIPODAL_HIGH_ENTROPY",
        inserted_ruleset_id="RULESET_RUBIK_SUPERFLIP_SYMMETRY",
        preferred_type_cycle=(
            "TYPE_MORTAR_ORDNANCE",
            "TYPE_TELEMETRY_GUARD",
            "TYPE_BIOME_ARENA",
            "TYPE_ROBOTICS_MLOPS",
        ),
        render_mode="HEX_PROJECTION_LATTICE",
        description="Maximally symmetric distance-20 element flipping all 12 edges while holding corners solved.",
    ),
    "RUBIK_CHECKERBOARD_P2": RubikPatternTemplate(
        template_id="RUBIK_CHECKERBOARD_P2",
        title_sk="Šachovnicová Parita P2 (U2 D2 L2 R2 F2 B2)",
        title_en="Antipodal Checkerboard Parity Lattice",
        moves="U2 D2 L2 R2 F2 B2",
        group_order=2,
        symmetry_class="BIPARTITE_CHECKERBOARD_Z2",
        inserted_ruleset_id="RULESET_RUBIK_CHECKERBOARD_PARITY",
        preferred_type_cycle=(
            "TYPE_AFFILIATE_OFFER",
            "TYPE_CC0_UNIT_MESH",
            "TYPE_EDITORIAL_KSPP",
            "TYPE_MORTAR_ORDNANCE",
        ),
        render_mode="GOLDEN_BENTO_FACES",
        description="Bipartite alternating facelet parity mapping 1:1 onto Golden Bento alternating slots.",
    ),
    "RUBIK_CUBE_IN_A_CUBE": RubikPatternTemplate(
        template_id="RUBIK_CUBE_IN_A_CUBE",
        title_sk="Rekurzívna Kocka v Kocke (Vnorené Okno)",
        title_en="Recursive Cube-in-a-Cube Nest",
        moves="F L F U' R U F2 L2 U' L' B D' B' L2 U",
        group_order=3,
        symmetry_class="DIAGONAL_C3_VORTEX",
        inserted_ruleset_id="RULESET_RUBIK_CUBE_IN_CUBE_NEST",
        preferred_type_cycle=(
            "TYPE_BIOME_ARENA",
            "TYPE_ROBOTICS_MLOPS",
            "TYPE_AFFILIATE_OFFER",
            "TYPE_TELEMETRY_GUARD",
        ),
        render_mode="SVG_UNFOLDED_NET",
        description="C3 diagonal corner-vortex twist generating nested UI frame hierarchies.",
    ),
    "RUBIK_ANACONDA_HELIX": RubikPatternTemplate(
        template_id="RUBIK_ANACONDA_HELIX",
        title_sk="Anakonda Helikálna Cesta (Spojitý Had)",
        title_en="Anaconda Continuous Helical Corridor",
        moves="L U B' U' R L' B R' F B' D R D' F'",
        group_order=2,
        symmetry_class="SERPENTINE_BAND_LOOP",
        inserted_ruleset_id="RULESET_RUBIK_ANACONDA_SERPENTINE",
        preferred_type_cycle=(
            "TYPE_CC0_UNIT_MESH",
            "TYPE_ROBOTICS_MLOPS",
            "TYPE_MORTAR_ORDNANCE",
            "TYPE_EDITORIAL_KSPP",
        ),
        render_mode="WEBGL2_VOXEL_27",
        description="Single continuous 6-face meandering spline ideal for procedural terrain & timeline paths.",
    ),
    "RUBIK_FOUR_SPOTS_QUAD": RubikPatternTemplate(
        template_id="RUBIK_FOUR_SPOTS_QUAD",
        title_sk="Štvorsmerový Kvadrant Stredov (4-Hub)",
        title_en="Four-Spots Quad Center Permutation",
        moves="F2 B2 U D' R2 L2 U D'",
        group_order=2,
        symmetry_class="D4_RING_COMMUTATOR",
        inserted_ruleset_id="RULESET_RUBIK_QUAD_CENTERS",
        preferred_type_cycle=(
            "TYPE_TELEMETRY_GUARD",
            "TYPE_AFFILIATE_OFFER",
            "TYPE_CC0_UNIT_MESH",
            "TYPE_ROBOTICS_MLOPS",
        ),
        render_mode="GOLDEN_BENTO_FACES",
        description="Cycles 4 ring centers symmetrically while holding top/bottom Z-poles locked.",
    ),
}

# Canonical generator list producing all 24 elements of chiral octahedral SO(3) group
_SO3_24_PATHS: Tuple[str, ...] = (
    "", "y", "y2", "y'",
    "x", "x y", "x y2", "x y'",
    "x2", "x2 y", "x2 y2", "x2 y'",
    "x'", "x' y", "x' y2", "x' y'",
    "z", "z y", "z y2", "z y'",
    "z'", "z' y", "z' y2", "z' y'",
)


def _rot_face_cw(f: List[str]) -> List[str]:
    return [f[6], f[3], f[0], f[7], f[4], f[1], f[8], f[5], f[2]]


def _rot_face_ccw(f: List[str]) -> List[str]:
    return [f[2], f[5], f[8], f[1], f[4], f[7], f[0], f[3], f[6]]


def _rot_face_180(f: List[str]) -> List[str]:
    return list(reversed(f))


class RubiksCubeGroupSimulator:
    """Exact 54-facelet + 20-cubie parity/orientation state machine for 3x3x3 cube."""

    # Corner cubie definitions: each corner is a tuple of 3 (face, idx) tuples starting from U/D facelet
    CORNER_FACELETS: Tuple[Tuple[Tuple[str, int], Tuple[str, int], Tuple[str, int]], ...] = (
        (("U", 8), ("R", 0), ("F", 2)),  # URF
        (("U", 6), ("F", 0), ("L", 2)),  # UFL
        (("U", 0), ("L", 0), ("B", 2)),  # ULB
        (("U", 2), ("B", 0), ("R", 2)),  # UBR
        (("D", 2), ("F", 8), ("R", 6)),  # DFR
        (("D", 0), ("L", 8), ("F", 6)),  # DLF
        (("D", 6), ("B", 8), ("L", 6)),  # DBL
        (("D", 8), ("R", 8), ("B", 6)),  # DRB
    )
    EDGE_FACELETS: Tuple[Tuple[Tuple[str, int], Tuple[str, int]], ...] = (
        (("U", 5), ("R", 1)), (("U", 7), ("F", 1)), (("U", 3), ("L", 1)), (("U", 1), ("B", 1)),
        (("D", 5), ("R", 7)), (("D", 1), ("F", 7)), (("D", 3), ("L", 7)), (("D", 7), ("B", 7)),
        (("F", 5), ("R", 3)), (("F", 3), ("L", 5)), (("B", 5), ("L", 3)), (("B", 3), ("R", 5)),
    )

    def __init__(self) -> None:
        self.faces: Dict[str, List[str]] = {face: [face] * 9 for face in FACES}

    def copy(self) -> "RubiksCubeGroupSimulator":
        clone = RubiksCubeGroupSimulator()
        clone.faces = {k: list(v) for k, v in self.faces.items()}
        return clone

    def _apply_quarter(self, axis: str) -> None:
        f = self.faces
        if axis == "U":
            f["U"] = _rot_face_cw(f["U"])
            f["F"][0:3], f["R"][0:3], f["B"][0:3], f["L"][0:3] = (
                f["R"][0:3], f["B"][0:3], f["L"][0:3], f["F"][0:3]
            )
        elif axis == "D":
            f["D"] = _rot_face_cw(f["D"])
            f["F"][6:9], f["L"][6:9], f["B"][6:9], f["R"][6:9] = (
                f["L"][6:9], f["B"][6:9], f["R"][6:9], f["F"][6:9]
            )
        elif axis == "R":
            f["R"] = _rot_face_cw(f["R"])
            u_col = [f["U"][2], f["U"][5], f["U"][8]]
            f_col = [f["F"][2], f["F"][5], f["F"][8]]
            d_col = [f["D"][2], f["D"][5], f["D"][8]]
            b_col = [f["B"][6], f["B"][3], f["B"][0]]
            for pos, val in zip((2, 5, 8), f_col):
                f["U"][pos] = val
            for pos, val in zip((2, 5, 8), d_col):
                f["F"][pos] = val
            for pos, val in zip((2, 5, 8), b_col):
                f["D"][pos] = val
            for pos, val in zip((6, 3, 0), u_col):
                f["B"][pos] = val
        elif axis == "L":
            f["L"] = _rot_face_cw(f["L"])
            u_col = [f["U"][0], f["U"][3], f["U"][6]]
            b_col = [f["B"][8], f["B"][5], f["B"][2]]
            d_col = [f["D"][0], f["D"][3], f["D"][6]]
            f_col = [f["F"][0], f["F"][3], f["F"][6]]
            for pos, val in zip((0, 3, 6), b_col):
                f["U"][pos] = val
            for pos, val in zip((8, 5, 2), d_col):
                f["B"][pos] = val
            for pos, val in zip((0, 3, 6), f_col):
                f["D"][pos] = val
            for pos, val in zip((0, 3, 6), u_col):
                f["F"][pos] = val
        elif axis == "F":
            f["F"] = _rot_face_cw(f["F"])
            u_row = [f["U"][6], f["U"][7], f["U"][8]]
            l_col = [f["L"][8], f["L"][5], f["L"][2]]
            d_row = [f["D"][2], f["D"][1], f["D"][0]]
            r_col = [f["R"][0], f["R"][3], f["R"][6]]
            for pos, val in zip((6, 7, 8), l_col):
                f["U"][pos] = val
            for pos, val in zip((8, 5, 2), d_row):
                f["L"][pos] = val
            for pos, val in zip((2, 1, 0), r_col):
                f["D"][pos] = val
            for pos, val in zip((0, 3, 6), u_row):
                f["R"][pos] = val
        elif axis == "B":
            f["B"] = _rot_face_cw(f["B"])
            u_row = [f["U"][2], f["U"][1], f["U"][0]]
            r_col = [f["R"][8], f["R"][5], f["R"][2]]
            d_row = [f["D"][6], f["D"][7], f["D"][8]]
            l_col = [f["L"][0], f["L"][3], f["L"][6]]
            for pos, val in zip((2, 1, 0), r_col):
                f["U"][pos] = val
            for pos, val in zip((8, 5, 2), d_row):
                f["R"][pos] = val
            for pos, val in zip((6, 7, 8), l_col):
                f["D"][pos] = val
            for pos, val in zip((0, 3, 6), u_row):
                f["L"][pos] = val
        elif axis == "y":
            f["U"] = _rot_face_cw(f["U"])
            f["D"] = _rot_face_ccw(f["D"])
            f["F"], f["R"], f["B"], f["L"] = f["R"], f["B"], f["L"], f["F"]
        elif axis == "x":
            f["R"] = _rot_face_cw(f["R"])
            f["L"] = _rot_face_ccw(f["L"])
            u_old, f_old, d_old, b_old = f["U"], f["F"], f["D"], f["B"]
            f["U"] = f_old
            f["F"] = d_old
            f["D"] = _rot_face_180(b_old)
            f["B"] = _rot_face_180(u_old)
        elif axis == "z":
            f["F"] = _rot_face_cw(f["F"])
            f["B"] = _rot_face_ccw(f["B"])
            u_old, r_old, d_old, l_old = f["U"], f["R"], f["D"], f["L"]
            f["U"] = _rot_face_cw(l_old)
            f["R"] = _rot_face_cw(u_old)
            f["D"] = _rot_face_cw(r_old)
            f["L"] = _rot_face_cw(d_old)

    def apply_moves(self, move_string: str) -> int:
        tokens = [t.strip() for t in move_string.split() if t.strip()]
        for tok in tokens:
            m = _VALID_MOVE_RE.match(tok)
            if not m:
                raise ContractViolation(
                    f"Invalid Rubik move token '{tok}'; expected U/R/F/D/L/B/x/y/z with optional ' or 2",
                    violation_code="ERR_RUBIK_MOVE_SYNTAX",
                )
            axis, suffix = m.group(1), m.group(2)
            reps = 1 if suffix == "" else (2 if suffix == "2" else 3)
            for _ in range(reps):
                self._apply_quarter(axis)
        return len(tokens)

    def verify_group_invariants(self) -> Dict[str, Any]:
        """
        Verify exact Rubik group conservation laws relative to center axes:
          - 9 occurrences of each of the 6 center colors
          - Corner orientation sum == 0 (mod 3)
          - Edge orientation sum == 0 (mod 2)
          - Corner permutation parity == Edge permutation parity
        """
        center_colors = {face: self.faces[face][4] for face in FACES}
        if len(set(center_colors.values())) != 6:
            raise ContractViolation("Cube center colors corrupted", violation_code="ERR_RUBIK_CENTERS")

        flat = [c for face in FACES for c in self.faces[face]]
        for face in FACES:
            if flat.count(face) != 9:
                raise ContractViolation(
                    f"Face color count mismatch for {face}: expected 9",
                    violation_code="ERR_RUBIK_FACELET_COUNT",
                )

        color_to_ref = {col: ref for ref, col in center_colors.items()}
        ref_corners = tuple(tuple(pos[0] for pos in c) for c in self.CORNER_FACELETS)
        corner_perm: List[int] = []
        corner_orient_sum = 0
        for c in self.CORNER_FACELETS:
            cols = tuple(color_to_ref[self.faces[fc][idx]] for fc, idx in c)
            # U/D sticker appears at offset 0, 1, or 2
            ori = next((i for i, col in enumerate(cols) if col in ("U", "D")), -1)
            if ori < 0:
                raise ContractViolation("Invalid corner missing U/D axis", violation_code="ERR_RUBIK_PARITY_INVARIANT")
            corner_orient_sum += ori
            norm = cols[ori:] + cols[:ori]
            if norm not in ref_corners:
                raise ContractViolation(f"Impossible corner sticker permutation {cols}", violation_code="ERR_RUBIK_PARITY_INVARIANT")
            corner_perm.append(ref_corners.index(norm))

        if (corner_orient_sum % 3) != 0:
            raise ContractViolation(
                f"Corner twist conservation violated: sum={corner_orient_sum} != 0 (mod 3)",
                violation_code="ERR_RUBIK_PARITY_INVARIANT",
            )

        ref_edges = tuple(tuple(pos[0] for pos in e) for e in self.EDGE_FACELETS)
        edge_perm: List[int] = []
        edge_orient_sum = 0
        for e in self.EDGE_FACELETS:
            c0 = color_to_ref[self.faces[e[0][0]][e[0][1]]]
            c1 = color_to_ref[self.faces[e[1][0]][e[1][1]]]
            if (c0, c1) in ref_edges:
                edge_perm.append(ref_edges.index((c0, c1)))
                edge_orient_sum += 0
            elif (c1, c0) in ref_edges:
                edge_perm.append(ref_edges.index((c1, c0)))
                edge_orient_sum += 1
            else:
                raise ContractViolation(f"Impossible edge sticker pair {(c0, c1)}", violation_code="ERR_RUBIK_PARITY_INVARIANT")

        if (edge_orient_sum % 2) != 0:
            raise ContractViolation(
                f"Edge flip conservation violated: sum={edge_orient_sum} != 0 (mod 2)",
                violation_code="ERR_RUBIK_PARITY_INVARIANT",
            )

        def _inv_parity(perm: List[int]) -> int:
            inv = 0
            for i in range(len(perm)):
                for j in range(i + 1, len(perm)):
                    if perm[i] > perm[j]:
                        inv += 1
            return inv % 2

        c_par = _inv_parity(corner_perm)
        e_par = _inv_parity(edge_perm)
        if c_par != e_par:
            raise ContractViolation(
                f"Permutation parity mismatch: corners={c_par} != edges={e_par}",
                violation_code="ERR_RUBIK_PARITY_INVARIANT",
            )

        return {
            "valid_cube_invariants": True,
            "corner_orient_sum_mod3": corner_orient_sum % 3,
            "edge_orient_sum_mod2": edge_orient_sum % 2,
            "permutation_parity": c_par,
            "total_flipped_edges": sum(
                1 for e in self.EDGE_FACELETS if (color_to_ref[self.faces[e[0][0]][e[0][1]]], color_to_ref[self.faces[e[1][0]][e[1][1]]]) not in ref_edges
            ),
        }

    def facelet_entropy_and_transitions(self) -> Dict[str, Any]:
        """Compute adjacent heterogeneous color transitions + Shannon entropy across the 54 facelets."""
        transitions = 0
        total_pairs = 0
        for face in FACES:
            grid = self.faces[face]
            for r in range(3):
                for c in range(3):
                    idx = r * 3 + c
                    if c + 1 < 3:
                        total_pairs += 1
                        if grid[idx] != grid[idx + 1]:
                            transitions += 1
                    if r + 1 < 3:
                        total_pairs += 1
                        if grid[idx] != grid[idx + 3]:
                            transitions += 1
        p = transitions / max(1, total_pairs)
        entropy_bits = 0.0
        if 0.0 < p < 1.0:
            entropy_bits = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
        solved_match = sum(
            1 for face in FACES for tile in self.faces[face] if tile == self.faces[face][4]
        )
        return {
            "heterogeneous_transitions": transitions,
            "total_facelet_adjacencies": total_pairs,
            "transition_ratio": round(p, 4),
            "binary_transition_entropy_bits": round(entropy_bits, 4),
            "center_matching_facelets": solved_match,
        }


def insert_rubik_templates_into_shuffle_ruleset() -> List[str]:
    """Dynamically register Rubik orientation pattern rulesets into `SHUFFLE_RULESETS`."""
    inserted_ids: List[str] = []
    for tpl in RUBIK_PATTERN_TEMPLATES.values():
        rid = tpl.inserted_ruleset_id
        SHUFFLE_RULESETS[rid] = ShuffleRulesetSpec(
            ruleset_id=rid,
            title_sk=f"Rubik Ruleset: {tpl.title_sk}",
            title_en=f"Rubik Orientation Ruleset: {tpl.title_en}",
            no_consecutive_same_type=True,
            no_consecutive_same_object=True,
            require_guard_after_heavy=(tpl.group_order >= 2),
            preferred_type_cycle=tpl.preferred_type_cycle,
            max_same_type_per_draw=3,
            description_sk=f"{tpl.description} (Symmetry={tpl.symmetry_class}, Order={tpl.group_order})",
        )
        inserted_ids.append(rid)
    return inserted_ids


# Auto-register Rubik orientation rulesets on import so Shuffle Mod recognizes them cleanly
INSERTED_RUBIK_RULESET_IDS: Tuple[str, ...] = tuple(insert_rubik_templates_into_shuffle_ruleset())


def list_rubik_pattern_templates() -> Dict[str, Any]:
    """List all canonical Rubik pattern templates, SO(3) orientation count, and inserted rulesets."""
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "template_count": len(RUBIK_PATTERN_TEMPLATES),
        "so3_orientation_count": len(_SO3_24_PATHS),
        "inserted_ruleset_ids": list(INSERTED_RUBIK_RULESET_IDS),
        "templates": [asdict(t) for t in RUBIK_PATTERN_TEMPLATES.values()],
    }


def analyze_rubik_procedural_variations(
    *,
    template_id: str = "RUBIK_SUPERFLIP",
    orientation_index: int = 0,
    custom_moves: str = "",
    variation_count: int = 4,
    uma_utilization: float = 0.44,
    ambient_temp_c: float = 64.0,
    emit_telemetry_log: bool = False,
) -> Dict[str, Any]:
    """
    Simulate a Rubik's Cube pattern under SO(3) 24-orientation transforms, validate group
    conservation laws, analyze procedural rendering algorithms across variations, and
    compile both zero-overlap UI cards and an active Shuffle Mod ruleset pass.
    """
    if template_id not in RUBIK_PATTERN_TEMPLATES:
        raise ContractViolation(f"Unknown template_id='{template_id}'", violation_code="ERR_RUBIK_TEMPLATE_UNKNOWN")
    if not (0 <= orientation_index < len(_SO3_24_PATHS)):
        raise ContractViolation(
            f"orientation_index={orientation_index} outside [0, 23] SO(3) group",
            violation_code="ERR_RUBIK_ORIENTATION_BOUNDS",
        )
    if not (1 <= variation_count <= 8):
        raise ContractViolation(
            f"variation_count={variation_count} outside safe [1, 8]",
            violation_code="ERR_RUBIK_VARIATION_COUNT",
        )

    gate = KrystalConstitutionalZ3Gate()
    gate.check_invariants(
        {
            "vital_max_hp": VITAL_MAX_HP,
            "vital_hp": VITAL_MAX_HP,
            "uma_utilization": uma_utilization,
            "temp_celsius": ambient_temp_c,
        }
    )

    tpl = RUBIK_PATTERN_TEMPLATES[template_id]
    cube = RubiksCubeGroupSimulator()
    applied_moves = custom_moves.strip() or tpl.moves
    move_len = cube.apply_moves(applied_moves)
    rot_moves = _SO3_24_PATHS[orientation_index]
    if rot_moves:
        cube.apply_moves(rot_moves)

    invariants = cube.verify_group_invariants()
    metrics = cube.facelet_entropy_and_transitions()

    # Algorithmic Variation Simulation across SO(3) orbits & Krystal procedural renderers
    render_modes = ("WEBGL2_VOXEL_27", "SVG_UNFOLDED_NET", "GOLDEN_BENTO_FACES", "HEX_PROJECTION_LATTICE")
    loop_spec = LAYOUT_LOOP_LIBRARY["LOOP_GOLDEN_BENTO_GRID"]
    solver = PreciseGeometricLayoutSolver()
    rects = [solver.compute_rect(loop_spec, idx, canvas_width=960.0, min_gap_px=loop_spec.min_gap_px) for idx in range(variation_count)]
    geo_audit = verify_layout_non_overlapping(rects, min_gap_px=loop_spec.min_gap_px)

    variations: List[Dict[str, Any]] = []
    for v_idx in range(variation_count):
        var_ori = (orientation_index + v_idx * 5) % len(_SO3_24_PATHS)
        var_cube = cube.copy()
        extra_rot = _SO3_24_PATHS[var_ori]
        if extra_rot:
            var_cube.apply_moves(extra_rot)
        v_metrics = var_cube.facelet_entropy_and_transitions()
        mode_id = render_modes[v_idx % len(render_modes)]
        rect = rects[v_idx]
        var_hash = hashlib.sha256(f"{template_id}|{var_ori}|{mode_id}|{applied_moves}".encode("utf-8")).hexdigest()[:10]
        variations.append(
            {
                "node_id": f"rubik_var_{v_idx}_{var_hash}",
                "variation_index": v_idx,
                "orientation_so3_index": var_ori,
                "so3_rotation_moves": extra_rot or "identity",
                "procedural_render_mode": mode_id,
                "cubies_instanced": 27,
                "f32_slab_bytes": 27 * 64,
                "z_fighting_epsilon_m": 0.014,
                "metrics": v_metrics,
                "title": f"{tpl.title_en} · Orbit #{var_ori} ({mode_id})",
                "subtitle": f"Entropy {v_metrics['binary_transition_entropy_bits']}b · Transitions {v_metrics['heterogeneous_transitions']} · 27 cubies (1728B)",
                "body": f"SO(3) `{extra_rot or 'id'}` preserving sum(co)=0 mod 3, sum(eo)=0 mod 2, parity={invariants['permutation_parity']}.",
                "content_kind": "game" if (v_idx % 2 == 0) else "affiliate",
                "badge": f"ORDER {tpl.group_order} · {mode_id}",
                "evidence_status": "DERIVED",
                "cta_label": "Apply Ruleset & Shuffle",
                "geometry": {
                    "x": rect.x,
                    "y": rect.y,
                    "w": rect.w,
                    "h": rect.h,
                    "z_layer": rect.z_layer,
                    "zone_id": rect.zone_id,
                    "hex_q": rect.hex_q,
                    "hex_r": rect.hex_r,
                    "phi_ratio": rect.phi_ratio,
                },
            }
        )

    algorithm_analysis = [
        {
            "algorithm": "Cubie Parity & Twist Conservation Verifier",
            "complexity": "O(20) constant time",
            "result": f"Verified sum(co)={invariants['corner_orient_sum_mod3']} mod 3, sum(eo)={invariants['edge_orient_sum_mod2']} mod 2, flipped={invariants['total_flipped_edges']}",
        },
        {
            "algorithm": "SO(3) 24-Orientation Canonicalizer",
            "complexity": "O(|G|) = 24 orbits",
            "result": f"Active orientation #{orientation_index} ({rot_moves or 'id'}), Top center={cube.faces['U'][4]}, Front center={cube.faces['F'][4]}",
        },
        {
            "algorithm": "Zero-Copy Procedural 27-Cubie Instancer",
            "complexity": "1728 B contiguous slab (27 x 64B)",
            "result": f"Entropy={metrics['binary_transition_entropy_bits']} bits/adj -> mapped onto {tpl.inserted_ruleset_id}",
        },
    ]

    # Run a preview Shuffle Mod pass using the template's dynamically inserted Rubik ruleset!
    inserted_ids = insert_rubik_templates_into_shuffle_ruleset()
    shuffle_preview = run_ruleset_shuffle_mod(
        ruleset_id=tpl.inserted_ruleset_id,
        seed=f"rubik-{template_id}-{orientation_index}",
        draw_count=4,
        uma_utilization=uma_utilization,
        ambient_temp_c=ambient_temp_c,
    )

    if emit_telemetry_log:
        emit_purposeful_taxonomy_log(
            purpose_id="PURPOSE_TRANSMUTE_IPC",
            taxonomy_kernel="fp32_poly",
            source_domain=f"RubikSim.{template_id}",
            target_domain=f"Ruleset.{tpl.inserted_ruleset_id}",
            grid_coord=(orientation_index, move_len),
            uma_utilization=uma_utilization,
            temp_celsius=ambient_temp_c,
            evidence_class="DERIVED",
            payload_summary={
                "entropy_bits": metrics["binary_transition_entropy_bits"],
                "flipped_edges": invariants["total_flipped_edges"],
                "variation_count": len(variations),
            },
        )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "projection_invariant": "Render(S) != S",
        "evidence_status": "DERIVED",
        "template": asdict(tpl),
        "applied_moves": applied_moves,
        "move_count": move_len,
        "orientation_index": orientation_index,
        "so3_rotation_moves": rot_moves or "identity",
        "cube_invariants": invariants,
        "cube_metrics": metrics,
        "cube_faces": cube.faces,
        "face_hex_palette": FACE_HEX_COLORS,
        "inserted_ruleset_ids": inserted_ids,
        "linked_shuffle_preview": {
            "ruleset_id": tpl.inserted_ruleset_id,
            "generated_shortcut_sequence": shuffle_preview["generated_shortcut_sequence"],
            "rules_verified": shuffle_preview["rule_audit"]["rules_verified"],
        },
        "algorithmic_analysis": algorithm_analysis,
        "geometry_audit": geo_audit,
        "variations": variations,
    }
