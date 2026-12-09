#!/usr/bin/env python3
"""
KRYSTAL STACK // ML DECISION TENSOR DIRECTOR, SYNERGY CONTROLLER & BIOME SACRED ZONES
====================================================================================
Implements the numeric-heuristic ML modeling & world-stitching subsystem:
  1. Strict Numeric Heuristic Allowlist: accepts ONLY valid numeric combinations of
     approved heuristic IDs (101..108); ungrounded or forbidden numeric codes raise
     `ContractViolation` with Delta S == 0.
  2. ML Decision Tensor Model (`HeuristicTensorModel`): compares ridge-linear vs.
     nonlinear quadratic-interaction tensor regression on deterministic train/val splits,
     predicting world-bridge affinities, unified map connectivity, cooperation divergence,
     and fun potential while reusing `krystal_kernel.keras_tensor_math_engine.TensorMatrix`.
  3. Non-Invasive Synergy & Fun Controller (`HeuristicSynergyGovernor`): passively observes
     system telemetry (Observer != Authority, Render(S) != S) and ranks heuristic pairs by
     pairwise compatibility and marginal contribution to gameplay fun.
  4. Biome Sacred Zones (`BiomeSacredZoneEngine`): generates heuristic-driven totems and
     energy/resource gathering sites per biome where peaceful gathering preserves harmony,
     whereas initiating combat triggers extreme difficulty escalation while enforcing
     VITAL_MAX_HP == 6 and UMA < 0.78.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (ContractViolation -> Delta S == 0)
  - Render(S) != S
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from krystal_kernel.keras_tensor_math_engine import TensorMatrix
from projects.last_tribe_vulkan_hybrid_showcase.render_pipeline_algorithms import (
    RENDER_PROFILES,
    compute_hysteretic_lod_step,
)


# ---------------------------------------------------------------------------
# 1. Numeric Heuristic Registry & Strict Combination Allowlist
# ---------------------------------------------------------------------------

ALLOWED_HEURISTIC_NUMERICS: Dict[int, Dict[str, Any]] = {
    101: {
        "code": "PEACEFUL_STEWARDSHIP",
        "dimension": "ethics_peace",
        "uma_cost": 0.08,
        "base_fun_weight": 0.86,
        "resource_affinity": "lumen_resonance",
        "compatible_with": (102, 103, 105, 107, 108),
    },
    102: {
        "code": "PUZZLE_CIPHER_FLOW",
        "dimension": "puzzle_mastery",
        "uma_cost": 0.09,
        "base_fun_weight": 0.91,
        "resource_affinity": "chrono_shard",
        "compatible_with": (101, 103, 104, 106, 108),
    },
    103: {
        "code": "SYNTHETIC_MATERIAL_ALCHEMY",
        "dimension": "research_economy",
        "uma_cost": 0.11,
        "base_fun_weight": 0.84,
        "resource_affinity": "danube_amber",
        "compatible_with": (101, 102, 104, 105, 108),
    },
    104: {
        "code": "ENDURANCE_SCARCITY_AMPLIFY",
        "dimension": "long_term_persistence",
        "uma_cost": 0.10,
        "base_fun_weight": 0.89,
        "resource_affinity": "pure_relay_oil",
        "compatible_with": (102, 103, 105, 106, 108),
    },
    105: {
        "code": "COOP_WORLD_BRIDGE",
        "dimension": "cooperative_stitching",
        "uma_cost": 0.12,
        "base_fun_weight": 0.94,
        "resource_affinity": "harmonic_flux",
        "compatible_with": (101, 103, 104, 106, 107),
    },
    106: {
        "code": "SHADOW_DISGUISE_INFILTRATION",
        "dimension": "stealth_tactics",
        "uma_cost": 0.10,
        "base_fun_weight": 0.87,
        "resource_affinity": "noir_nitrate",
        "compatible_with": (102, 104, 105, 107),
    },
    107: {
        "code": "SACRED_TOTEM_RESONANCE",
        "dimension": "biome_sanctuary",
        "uma_cost": 0.09,
        "base_fun_weight": 0.90,
        "resource_affinity": "aether_pollen",
        "compatible_with": (101, 105, 106, 108),
    },
    108: {
        "code": "FRONTIER_EXPLORATION_SURGE",
        "dimension": "map_discovery",
        "uma_cost": 0.11,
        "base_fun_weight": 0.93,
        "resource_affinity": "solar_basalt",
        "compatible_with": (101, 102, 103, 104, 107),
    },
}

# Explicit mutually contradictory pairs blocked by the allowlist contract
FORBIDDEN_HEURISTIC_PAIRS: Tuple[Tuple[int, int], ...] = (
    (101, 106),  # Direct sanctuary parley vs. covert infiltration lockup
    (106, 108),  # Deep stealth shroud vs. noisy frontier beacon surge
)

BIOME_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "biome_id": "TECHNO_MYTHIC_CITADEL",
        "lexicon_title": "Krystalová Citadela Fázovej Iskry",
        "default_heuristic": 101,
        "totem_name": "Pylón Kódexu Ticha",
        "energy_source": "Fázová iskra z relé veží",
        "material_source": "Chrómový kódex & Syntetický kryštál",
        "base_sanctuary_guard_rating": 9.2,
    },
    {
        "biome_id": "TATRA_BASALT_RIFT",
        "lexicon_title": "Tatranská Bazaltová Trhlina",
        "default_heuristic": 108,
        "totem_name": "Kamenný Obelisk Chrono-Skla",
        "energy_source": "Geotermálny rezonančný prúd",
        "material_source": "Tatranský bazalt & Solárny črep",
        "base_sanctuary_guard_rating": 9.5,
    },
    {
        "biome_id": "DANUBE_AMBER_MARSH",
        "lexicon_title": "Dunajské Ambrové Mokrade",
        "default_heuristic": 103,
        "totem_name": "Ambrová Pečať Prúdu",
        "energy_source": "Osmotický svetelný kondenzát",
        "material_source": "Dunajský jantár & Katalytická živica",
        "base_sanctuary_guard_rating": 8.9,
    },
    {
        "biome_id": "NOIR_NEON_UNDERGROUND",
        "lexicon_title": "Neónové Podsvetie Zbernice",
        "default_heuristic": 106,
        "totem_name": "Uzol Tieňovej Licencie",
        "energy_source": "Indukčné úniky podzemnej siete",
        "material_source": "Noirová oceľ & Strieborný nitrát",
        "base_sanctuary_guard_rating": 9.4,
    },
    {
        "biome_id": "FAIRYWOOD_RELAY_GROVE",
        "lexicon_title": "Lesný Háj Svetelných Relé",
        "default_heuristic": 107,
        "totem_name": "Živý Totem Vílieho Dreva",
        "energy_source": "Bio-fotonická miazga koreňov",
        "material_source": "Vílie drevo & Čistý relé olej",
        "base_sanctuary_guard_rating": 9.1,
    },
    {
        "biome_id": "SOLAR_SHARD_DUNE",
        "lexicon_title": "Duny Slnečného Črepu",
        "default_heuristic": 104,
        "totem_name": "Osem-Stupňová Stéla Vzácnosti",
        "energy_source": "Akumulovaný solárny lúč zenitu",
        "material_source": "Solárny črep & Rúnová bridlica",
        "base_sanctuary_guard_rating": 9.6,
    },
)


def validate_heuristic_combination(codes: Sequence[int]) -> Tuple[int, ...]:
    """Validate that numeric heuristic codes exist in allowlist, contain no duplicates,
    respect forbidden pair rules, and stay within the UMA execution ceiling (< 0.78).
    """
    if not isinstance(codes, (list, tuple)) or len(codes) == 0:
        raise ContractViolation("Heuristic combination must be a non-empty sequence of numeric IDs.")

    normalized: List[int] = []
    for raw in codes:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ContractViolation(f"Heuristic code must be integer, got {type(raw).__name__}.")
        if raw not in ALLOWED_HEURISTIC_NUMERICS:
            raise ContractViolation(f"Forbidden or ungrounded heuristic numeric ID: {raw}")
        if raw not in normalized:
            normalized.append(raw)

    if len(normalized) > 6:
        raise ContractViolation("At most 6 heuristics may be combined per decision tensor.")

    code_set = set(normalized)
    for a, b in FORBIDDEN_HEURISTIC_PAIRS:
        if a in code_set and b in code_set:
            raise ContractViolation(
                f"Incompatible numeric heuristic combination ({a}, {b}) violates policy allowlist."
            )

    total_uma = sum(ALLOWED_HEURISTIC_NUMERICS[c]["uma_cost"] for c in normalized)
    if total_uma >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"Combined heuristic UMA cost {total_uma:.3f} reaches or exceeds {UMA_SATURATION_THRESHOLD}."
        )

    return tuple(sorted(normalized))


# ---------------------------------------------------------------------------
# 2. ML Decision Tensor Model (Linear Baseline vs. Quadratic Tensor Ridge)
# ---------------------------------------------------------------------------

def _encode_feature_vector(
    codes: Sequence[int],
    cooperation_index: float,
    player_decision_bias: float,
    uma_budget_ratio: float,
) -> np.ndarray:
    """Encode allowlisted numeric codes + player parameters into a standardized feature vector."""
    validated = validate_heuristic_combination(codes)
    if not (0.0 <= cooperation_index <= 1.0):
        raise ContractViolation(f"cooperation_index out of bounds [0, 1]: {cooperation_index}")
    if not (-1.0 <= player_decision_bias <= 1.0):
        raise ContractViolation(f"player_decision_bias out of bounds [-1, 1]: {player_decision_bias}")
    if not (0.0 < uma_budget_ratio < UMA_SATURATION_THRESHOLD):
        raise ContractViolation(f"uma_budget_ratio must stay in (0, {UMA_SATURATION_THRESHOLD}): {uma_budget_ratio}")

    ordered_ids = sorted(ALLOWED_HEURISTIC_NUMERICS.keys())
    one_hot = [1.0 if hid in validated else 0.0 for hid in ordered_ids]
    mean_fun = float(np.mean([ALLOWED_HEURISTIC_NUMERICS[c]["base_fun_weight"] for c in validated]))
    uma_load = float(sum(ALLOWED_HEURISTIC_NUMERICS[c]["uma_cost"] for c in validated))
    density = len(validated) / 6.0

    # Purely numeric scalar signals (no raw unvalidated strings enter ML tensor)
    return np.array(
        one_hot + [cooperation_index, player_decision_bias, uma_budget_ratio, mean_fun, uma_load, density],
        dtype=np.float64,
    )


def _expand_quadratic_interaction_features(x_mat: np.ndarray) -> np.ndarray:
    """Expand base matrix (N, 14) with bilinear cooperation x decision x synergy interactions."""
    coop = x_mat[:, 8:9]
    decision = x_mat[:, 9:10]
    uma_load = x_mat[:, 12:13]
    mean_fun = x_mat[:, 11:12]
    coop_sq = coop * coop
    coop_x_dec = coop * decision
    peace_x_coop = x_mat[:, 0:1] * coop
    bridge_x_coop = x_mat[:, 4:5] * coop
    totem_x_exp = x_mat[:, 6:7] * x_mat[:, 7:8]
    fun_over_uma = mean_fun / np.maximum(0.05, uma_load)
    return np.hstack(
        [
            x_mat,
            coop_sq,
            coop_x_dec,
            peace_x_coop,
            bridge_x_coop,
            totem_x_exp,
            fun_over_uma,
        ]
    )


def _generate_canonical_dataset(seed: int = 2026) -> Tuple[np.ndarray, np.ndarray]:
    """Generate clean, deterministic synthetic ground-truth trajectories over valid numeric combinations."""
    rng = np.random.default_rng(seed)
    all_ids = sorted(ALLOWED_HEURISTIC_NUMERICS.keys())
    rows_x: List[np.ndarray] = []
    rows_y: List[np.ndarray] = []

    # Enumerate valid subsets of size 1..5
    valid_combos: List[Tuple[int, ...]] = []
    for mask in range(1, 1 << len(all_ids)):
        subset = [all_ids[i] for i in range(len(all_ids)) if (mask & (1 << i))]
        try:
            valid_combos.append(validate_heuristic_combination(subset))
        except ContractViolation:
            continue

    for combo in valid_combos:
        for _ in range(4):
            coop = float(rng.uniform(0.0, 1.0))
            decision = float(rng.uniform(-1.0, 1.0))
            uma_ratio = float(rng.uniform(0.18, 0.72))

            vec = _encode_feature_vector(combo, coop, decision, uma_ratio)
            cset = set(combo)

            # Ground-truth latent manifold for 4 decision tensor outputs:
            # [bridge_connectivity, peaceful_world_outcome, fun_score, sacred_zone_tension]
            bridge_bonus = 0.28 if 105 in cset else 0.0
            explore_bonus = 0.16 if 108 in cset else 0.0
            peace_bonus = 0.24 if 101 in cset else 0.0
            alchemy_bonus = 0.10 if 103 in cset else 0.0

            bridge_conn = np.clip(0.30 + 0.42 * coop + bridge_bonus + 0.14 * explore_bonus - 0.08 * (uma_ratio - 0.4), 0.0, 1.0)
            peace_outcome = np.clip(0.35 + 0.36 * decision + 0.25 * coop * (1.0 if 101 in cset else 0.3) + peace_bonus - 0.10 * alchemy_bonus, 0.0, 1.0)
            pairwise_hits = sum(
                1 for idx_i, a in enumerate(combo) for b in combo[idx_i + 1 :] if b in ALLOWED_HEURISTIC_NUMERICS[a]["compatible_with"]
            )
            max_pairs = max(1, len(combo) * (len(combo) - 1) // 2)
            pair_ratio = pairwise_hits / max_pairs if len(combo) > 1 else 0.65
            fun_val = np.clip(0.32 + 0.35 * vec[11] + 0.20 * pair_ratio + 0.12 * coop - 0.15 * abs(uma_ratio - 0.45), 0.0, 1.0)
            sacred_tension = np.clip(0.55 - 0.30 * decision + (0.18 if 107 in cset else 0.05) + 0.12 * (1.0 - coop), 0.0, 1.0)

            rows_x.append(vec)
            rows_y.append(np.array([bridge_conn, peace_outcome, fun_val, sacred_tension], dtype=np.float64))

    return np.vstack(rows_x), np.vstack(rows_y)


@dataclass(frozen=True)
class ModelComparisonMetrics:
    train_samples: int
    val_samples: int
    linear_val_mse: float
    quadratic_val_mse: float
    selected_model: str


class HeuristicDecisionTensorModel:
    """Calibrated ML Decision Tensor model connecting multiple worlds into unified maps.

    Trains and evaluates two regularized models (linear ridge baseline vs. quadratic interaction
    tensor model) over standardized features and projects predictions through `TensorMatrix`.
    """

    def __init__(self, seed: int = 2026, reg_lambda: float = 1e-2) -> None:
        self.seed = seed
        self.reg_lambda = reg_lambda
        self._mean: np.ndarray
        self._std: np.ndarray
        self._weights: TensorMatrix
        self._bias: np.ndarray
        self.metrics: ModelComparisonMetrics
        self._fit()

    def _fit_ridge(self, X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_aug = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
        eye = np.eye(X_aug.shape[1], dtype=np.float64) * self.reg_lambda
        eye[-1, -1] = 0.0  # Do not regularize bias term
        theta = np.linalg.solve(X_aug.T @ X_aug + eye, X_aug.T @ Y)
        return theta[:-1, :], theta[-1, :]

    def _fit(self) -> None:
        X_raw, Y = _generate_canonical_dataset(self.seed)
        rng = np.random.default_rng(self.seed + 7)
        perm = rng.permutation(len(X_raw))
        split_idx = int(0.8 * len(perm))
        tr_idx, va_idx = perm[:split_idx], perm[split_idx:]

        # Standardize base features without data leakage from validation split
        mean_base = np.mean(X_raw[tr_idx], axis=0)
        std_base = np.maximum(np.std(X_raw[tr_idx], axis=0), 1e-6)
        X_std = (X_raw - mean_base) / std_base

        # Model A: Linear Ridge Baseline
        W_lin, b_lin = self._fit_ridge(X_std[tr_idx], Y[tr_idx])
        pred_lin_val = np.clip(X_std[va_idx] @ W_lin + b_lin, 0.0, 1.0)
        mse_lin = float(np.mean((pred_lin_val - Y[va_idx]) ** 2))

        # Model B: Quadratic Interaction Tensor Model
        X_quad = _expand_quadratic_interaction_features(X_raw)
        mean_q = np.mean(X_quad[tr_idx], axis=0)
        std_q = np.maximum(np.std(X_quad[tr_idx], axis=0), 1e-6)
        X_quad_std = (X_quad - mean_q) / std_q
        W_q, b_q = self._fit_ridge(X_quad_std[tr_idx], Y[tr_idx])
        pred_q_val = np.clip(X_quad_std[va_idx] @ W_q + b_q, 0.0, 1.0)
        mse_quad = float(np.mean((pred_q_val - Y[va_idx]) ** 2))

        if mse_quad <= mse_lin:
            self._use_quad = True
            self._mean = mean_q
            self._std = std_q
            self._weights = TensorMatrix(W_q.T.tolist(), name="decision_tensor_weights_quad")
            self._bias = b_q
            selected = "quadratic_interaction_tensor"
        else:
            self._use_quad = False
            self._mean = mean_base
            self._std = std_base
            self._weights = TensorMatrix(W_lin.T.tolist(), name="decision_tensor_weights_lin")
            self._bias = b_lin
            selected = "linear_ridge_baseline"

        self.metrics = ModelComparisonMetrics(
            train_samples=len(tr_idx),
            val_samples=len(va_idx),
            linear_val_mse=round(mse_lin, 6),
            quadratic_val_mse=round(mse_quad, 6),
            selected_model=selected,
        )

    def predict_tensor(
        self,
        heuristic_codes: Sequence[int],
        cooperation_index: float,
        player_decision_bias: float,
        uma_budget_ratio: float = 0.42,
    ) -> Dict[str, float]:
        """Run forward inference through calibrated TensorMatrix for a validated heuristic set."""
        base = _encode_feature_vector(
            heuristic_codes,
            cooperation_index=cooperation_index,
            player_decision_bias=player_decision_bias,
            uma_budget_ratio=uma_budget_ratio,
        )
        feat = _expand_quadratic_interaction_features(base.reshape(1, -1))[0] if self._use_quad else base
        norm_feat = ((feat - self._mean) / self._std).tolist()
        raw_out = self._weights.vector_dot(norm_feat)
        clamped = [float(np.clip(raw_out[i] + self._bias[i], 0.0, 1.0)) for i in range(4)]
        return {
            "bridge_connectivity": round(clamped[0], 4),
            "peaceful_world_outcome": round(clamped[1], 4),
            "fun_score": round(clamped[2], 4),
            "sacred_zone_tension": round(clamped[3], 4),
        }

    def stitch_unified_world_map(
        self,
        heuristic_codes: Sequence[int],
        cooperation_index: float,
        player_decision_bias: float,
        uma_budget_ratio: float = 0.42,
    ) -> Dict[str, Any]:
        """Connect multi-biome worlds into a unified map graph whose topology and outcome regime
        depend explicitly on player decisions, cooperation level, and allowed heuristics.
        """
        validated = validate_heuristic_combination(heuristic_codes)
        tensor_out = self.predict_tensor(
            validated,
            cooperation_index=cooperation_index,
            player_decision_bias=player_decision_bias,
            uma_budget_ratio=uma_budget_ratio,
        )

        # Determine divergent outcome regime driven by cooperation + decision bias
        if cooperation_index >= 0.70 and tensor_out["peaceful_world_outcome"] >= 0.58:
            regime = "COOPERATIVE_LUMEN_CONVERGENCE"
        elif player_decision_bias <= -0.35 or cooperation_index < 0.30:
            regime = "FRAGMENTED_SANCTUARY_FRICTION"
        else:
            regime = "BALANCED_FRONTIER_EXCHANGE"

        bridge_count = max(2, min(len(BIOME_CATALOG), 2 + round(tensor_out["bridge_connectivity"] * 4)))
        biomes = [b["biome_id"] for b in BIOME_CATALOG]
        bridges: List[Dict[str, Any]] = []
        for idx in range(bridge_count):
            src = biomes[idx]
            dst = biomes[(idx + 1) % len(biomes)]
            edge_seed = hashlib.sha256(f"{validated}:{src}:{dst}:{regime}".encode("utf-8")).hexdigest()[:12]
            bridges.append(
                {
                    "bridge_id": f"BR_{edge_seed}",
                    "from_biome": src,
                    "to_biome": dst,
                    "connectivity_strength": round(tensor_out["bridge_connectivity"], 4),
                    "toll_factor": round(max(0.05, 1.0 - 0.65 * cooperation_index), 3),
                }
            )

        return {
            "authority_invariant": {"VITAL_MAX_HP": VITAL_MAX_HP, "UMA_LIMIT": UMA_SATURATION_THRESHOLD},
            "validated_heuristics": list(validated),
            "cooperation_index": round(cooperation_index, 3),
            "player_decision_bias": round(player_decision_bias, 3),
            "tensor_prediction": tensor_out,
            "world_outcome_regime": regime,
            "unified_map_bridges": bridges,
            "render_projection_only": True,
        }


# ---------------------------------------------------------------------------
# 3. Passive Synergy & Fun Advisor Controller (Observer != Authority)
# ---------------------------------------------------------------------------

class HeuristicSynergyGovernor:
    """Non-invasive controller inspecting heuristic pairings and isolating which combinations
    deliver the strongest compatible fit and highest impact on game fun.
    """

    def __init__(self, tensor_model: HeuristicDecisionTensorModel) -> None:
        self._model = tensor_model

    def evaluate_pair_compatibility(self, code_a: int, code_b: int) -> Dict[str, Any]:
        validated = validate_heuristic_combination((code_a, code_b))
        meta_a = ALLOWED_HEURISTIC_NUMERICS[validated[0]]
        meta_b = ALLOWED_HEURISTIC_NUMERICS[validated[1]]
        explicit_match = validated[1] in meta_a["compatible_with"]
        uma_efficiency = 1.0 - ((meta_a["uma_cost"] + meta_b["uma_cost"]) / UMA_SATURATION_THRESHOLD)
        pred = self._model.predict_tensor(validated, cooperation_index=0.65, player_decision_bias=0.35)
        fun_impact = round(pred["fun_score"] * (1.08 if explicit_match else 0.85), 4)
        synergy = round(0.55 * fun_impact + 0.45 * max(0.0, uma_efficiency), 4)
        return {
            "pair": validated,
            "codes": (meta_a["code"], meta_b["code"]),
            "compatible": explicit_match,
            "synergy_score": synergy,
            "fun_impact_score": fun_impact,
            "bridge_connectivity": pred["bridge_connectivity"],
        }

    def inspect_system_fun_drivers(
        self,
        candidate_codes: Sequence[int],
        cooperation_index: float = 0.65,
        player_decision_bias: float = 0.35,
    ) -> Dict[str, Any]:
        """Inspect active heuristics without mutating world state, ranking top compatible pairs
        and measuring each heuristic's marginal attribution to player fun.
        """
        validated = validate_heuristic_combination(candidate_codes)
        baseline = self._model.predict_tensor(
            validated,
            cooperation_index=cooperation_index,
            player_decision_bias=player_decision_bias,
        )

        # Leave-one-out attribution for single heuristics
        attributions: List[Dict[str, Any]] = []
        for code in validated:
            if len(validated) > 1:
                reduced = tuple(c for c in validated if c != code)
                reduced_fun = self._model.predict_tensor(
                    reduced,
                    cooperation_index=cooperation_index,
                    player_decision_bias=player_decision_bias,
                )["fun_score"]
                marginal = round(baseline["fun_score"] - reduced_fun, 4)
            else:
                marginal = baseline["fun_score"]
            attributions.append(
                {
                    "heuristic_id": code,
                    "code": ALLOWED_HEURISTIC_NUMERICS[code]["code"],
                    "marginal_fun_impact": marginal,
                }
            )

        attributions.sort(key=lambda item: item["marginal_fun_impact"], reverse=True)

        pair_rankings: List[Dict[str, Any]] = []
        for i, c_a in enumerate(validated):
            for c_b in validated[i + 1 :]:
                pair_rankings.append(self.evaluate_pair_compatibility(c_a, c_b))
        pair_rankings.sort(key=lambda p: p["synergy_score"], reverse=True)

        return {
            "observer_only": True,
            "baseline_fun_score": baseline["fun_score"],
            "ranked_fun_drivers": attributions,
            "ranked_compatible_pairs": pair_rankings,
        }


# ---------------------------------------------------------------------------
# 4. Biome Sacred Zones: Totems, Resource/Energy Nodes & Extreme Combat Guard
# ---------------------------------------------------------------------------

class BiomeSacredZoneEngine:
    """Builds heuristic-anchored sacred zones for each biome with peaceful gathering yields
    and extreme combat difficulty escalation if violence is triggered inside a sacred zone.
    """

    @staticmethod
    def build_biome_sacred_zone(
        biome_spec: Dict[str, Any],
        active_heuristics: Sequence[int],
        combat_initiated: bool = False,
    ) -> Dict[str, Any]:
        validated = validate_heuristic_combination(active_heuristics)
        primary_id = biome_spec["default_heuristic"]
        resonance_active = primary_id in validated or 107 in validated

        # Gathering yield boosted cleanly when biome or totem resonance heuristic is active
        harvest_multiplier = 1.65 if resonance_active else 1.15
        if combat_initiated:
            # Initiating combat fractures sanctuary peace and locks peaceful yield to zero
            difficulty_multiplier = round(biome_spec["base_sanctuary_guard_rating"] * (1.35 if resonance_active else 1.15), 2)
            state = "SACRED_COMBAT_EXTREME"
            gathering_yield = 0.0
            warden_pressure_dps = round(min(float(VITAL_MAX_HP - 1), difficulty_multiplier * 0.48), 2)
        else:
            difficulty_multiplier = 1.0
            state = "SANCTUARY_PEACEFUL_HARVEST"
            gathering_yield = round(10.0 * harvest_multiplier, 2)
            warden_pressure_dps = 0.0

        return {
            "biome_id": biome_spec["biome_id"],
            "lexicon_title": biome_spec["lexicon_title"],
            "active_heuristics": list(validated),
            "totem": {
                "name": biome_spec["totem_name"],
                "resonance_active": resonance_active,
                "sacred_zone": True,
            },
            "gathering_sites": [
                {
                    "kind": "ENERGY_NODE",
                    "source": biome_spec["energy_source"],
                    "yield_per_cycle": gathering_yield,
                },
                {
                    "kind": "SYNTHETIC_AND_RAW_MATERIAL_NODE",
                    "source": biome_spec["material_source"],
                    "yield_per_cycle": gathering_yield,
                },
            ],
            "combat_protocol": {
                "state": state,
                "combat_initiated": combat_initiated,
                "difficulty_multiplier": difficulty_multiplier,
                "warden_pressure_per_turn": warden_pressure_dps,
                "vital_max_hp_invariant": VITAL_MAX_HP,
            },
        }

    @classmethod
    def generate_all_biomes(
        cls,
        active_heuristics: Sequence[int],
        combat_biomes: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        combat_set = set(combat_biomes or ())
        return [
            cls.build_biome_sacred_zone(
                biome_spec=spec,
                active_heuristics=active_heuristics,
                combat_initiated=(spec["biome_id"] in combat_set),
            )
            for spec in BIOME_CATALOG
        ]

    @classmethod
    def resolve_sacred_zone_nine_round_conquest(
        cls,
        biome_spec: Dict[str, Any],
        active_heuristics: Sequence[int],
        rounds_survived: int,
        base_xp: int = 250,
    ) -> Dict[str, Any]:
        """Resolve a 9-round extreme-difficulty conquest inside a sacred biome zone.

        Grants amplified conquest XP exclusively if all 9 rounds succeed without
        violating constitutional bounds (VITAL_MAX_HP == 6).
        """
        if isinstance(rounds_survived, bool) or not isinstance(rounds_survived, int):
            raise ContractViolation("rounds_survived must be an integer in [0, 9].")
        if not (0 <= rounds_survived <= 9):
            raise ContractViolation(f"Sacred zone siege supports 0..9 rounds, got {rounds_survived}.")
        if base_xp <= 0:
            raise ContractViolation("base_xp must be positive.")

        zone = cls.build_biome_sacred_zone(biome_spec, active_heuristics, combat_initiated=True)
        diff = zone["combat_protocol"]["difficulty_multiplier"]
        conquered = rounds_survived == 9
        xp_multiplier = round(diff * 1.45, 2) if conquered else 0.0
        awarded_xp = int(round(base_xp * xp_multiplier)) if conquered else 0
        return {
            "biome_id": zone["biome_id"],
            "rounds_completed": rounds_survived,
            "required_rounds": 9,
            "conquered": conquered,
            "difficulty_multiplier": diff,
            "conquest_xp_multiplier": xp_multiplier,
            "awarded_experience": awarded_xp,
            "vital_max_hp_invariant": VITAL_MAX_HP,
        }


# ---------------------------------------------------------------------------
# 5. Optional Character Psychological Profiles (New Game Checkboxes, Any Level)
# ---------------------------------------------------------------------------

PSYCHOLOGICAL_PROFILES: Dict[str, Dict[str, Any]] = {
    "STOIC_MEDIATOR": {
        "label": "Stoický Vyjednávač",
        "traits": ("calm_under_pressure", "non_lethal_preference"),
        "preferred_heuristics": (101, 105),
        "ethical_affinity": "PEACEFUL_PARLEY",
    },
    "ANALYTICAL_CRYPTOGRAPHER": {
        "label": "Analytický Kryptograf",
        "traits": ("pattern_precision", "puzzle_affinity"),
        "preferred_heuristics": (102, 103),
        "ethical_affinity": "SOURCE_PROVENANCE",
    },
    "EMPATHIC_STEWARD": {
        "label": "Empatický Správca",
        "traits": ("commons_care", "endurance_reciprocity"),
        "preferred_heuristics": (101, 104, 107),
        "ethical_affinity": "COMMONS_STEWARDSHIP",
    },
    "TACTICAL_NOMAD": {
        "label": "Taktický Pútnik",
        "traits": ("frontier_adaptability", "route_efficiency"),
        "preferred_heuristics": (105, 108),
        "ethical_affinity": "FAIR_EXCHANGE",
    },
    "SILENT_OBSERVER": {
        "label": "Tichý Pozorovateľ",
        "traits": ("low_profile", "stealth_disguise"),
        "preferred_heuristics": (102, 106),
        "ethical_affinity": "NON_INTRUSION",
    },
    "SKEPTICAL_RESEARCHER": {
        "label": "Pochybujúci Bádateľ",
        "traits": ("falsification_drive", "synthetic_alchemy"),
        "preferred_heuristics": (103, 104, 108),
        "ethical_affinity": "EMPIRICAL_TRUTH",
    },
}


def create_new_game_character_profile(
    character_name: str,
    starting_level: int,
    selected_profile_checkboxes: Sequence[str] = (),
) -> Dict[str, Any]:
    """Create a New Game character at any valid starting level (1..99) with optional
    checkbox-selected psychological profiles while locking VITAL_MAX_HP == 6.
    """
    clean_name = (character_name or "").strip()
    if not clean_name:
        raise ContractViolation("Character name must be non-empty.")
    if isinstance(starting_level, bool) or not isinstance(starting_level, int) or not (1 <= starting_level <= 99):
        raise ContractViolation(f"starting_level must be an integer in [1, 99], got {starting_level}.")

    checked: List[str] = []
    for key in selected_profile_checkboxes:
        if key not in PSYCHOLOGICAL_PROFILES:
            raise ContractViolation(f"Unknown psychological profile checkbox key: {key}")
        if key not in checked:
            checked.append(key)

    return {
        "character_name": clean_name,
        "starting_level": starting_level,
        "vital_max_hp": VITAL_MAX_HP,
        "checkbox_options": [
            {
                "id": pid,
                "label": meta["label"],
                "checked": pid in checked,
                "ethical_affinity": meta["ethical_affinity"],
            }
            for pid, meta in PSYCHOLOGICAL_PROFILES.items()
        ],
        "active_psychological_profiles": checked,
    }


# ---------------------------------------------------------------------------
# 6. Multi-Account Telemetry & Non-Penalizing Fate-Scenario Mixer ("Osudie")
# ---------------------------------------------------------------------------

FATE_SCENARIO_THREADS: Tuple[str, ...] = (
    "FATE_SINGLE_PATH_RESONANCE",
    "FATE_CHRONICLER_PARALLEL_WORLDS",
    "FATE_VETERAN_ASCENSION_TAPESTRY",
    "FATE_HARMONIC_SYNTHESIS_CONVERGENCE",
)


def compute_account_experience_normalization(
    created_accounts_count: int,
    account_levels: Sequence[int],
    total_experience: float,
    is_active_player: bool,
) -> Dict[str, Any]:
    """Track created accounts and divide player experience by account count and average
    starting/advantage level WITHOUT penalizing the player: uses the resulting ratio set
    to mix beneficial fate threads ("osudie") across the game's many possible scenarios.

    Formula:
      - `mean_advantage_level = sum(account_levels) / created_accounts_count`
      - `xp_per_account = total_experience / created_accounts_count`
      - `fate_ratio_signal = xp_per_account / mean_advantage_level`
    """
    if isinstance(created_accounts_count, bool) or not isinstance(created_accounts_count, int) or created_accounts_count <= 0:
        raise ContractViolation("created_accounts_count must be a positive integer.")
    if len(account_levels) != created_accounts_count:
        raise ContractViolation(
            f"account_levels length ({len(account_levels)}) must match created_accounts_count ({created_accounts_count})."
        )
    for lvl in account_levels:
        if isinstance(lvl, bool) or not isinstance(lvl, int) or not (1 <= lvl <= 99):
            raise ContractViolation(f"Each account level must be in [1, 99], got {lvl}.")
    if isinstance(total_experience, bool) or total_experience < 0.0:
        raise ContractViolation("total_experience must be non-negative.")

    mean_advantage_level = float(sum(account_levels)) / float(created_accounts_count)
    xp_per_account = float(total_experience) / float(created_accounts_count)
    fate_ratio_signal = xp_per_account / mean_advantage_level
    active_exploration_boost = 1.25 if is_active_player else 1.00

    # Non-penalizing fate scenario blending: multi-account & varying starting levels
    # unlock distinct narrative threads rather than reducing player rewards.
    if created_accounts_count > 1 and mean_advantage_level >= 25.0:
        selected_fate = "FATE_CHRONICLER_PARALLEL_WORLDS"
        scenario_bonus_tag = "parallel_timeline_wisdom"
    elif fate_ratio_signal >= 400.0:
        selected_fate = "FATE_VETERAN_ASCENSION_TAPESTRY"
        scenario_bonus_tag = "deep_mastery_resonance"
    elif is_active_player:
        selected_fate = "FATE_HARMONIC_SYNTHESIS_CONVERGENCE"
        scenario_bonus_tag = "active_world_weaver"
    else:
        selected_fate = "FATE_SINGLE_PATH_RESONANCE"
        scenario_bonus_tag = "quiet_sanctuary_discovery"

    return {
        "created_accounts_count": created_accounts_count,
        "mean_advantage_level": round(mean_advantage_level, 4),
        "total_experience": round(float(total_experience), 2),
        "xp_per_account": round(xp_per_account, 4),
        "is_active_player": bool(is_active_player),
        "fate_ratio_signal": round(fate_ratio_signal, 4),
        "active_exploration_multiplier": active_exploration_boost,
        "penalty_applied": False,
        "net_beneficial_outcome": True,
        "selected_fate_thread": selected_fate,
        "scenario_bonus_tag": scenario_bonus_tag,
        "vital_max_hp_invariant": VITAL_MAX_HP,
    }


# ---------------------------------------------------------------------------
# 7. Comprehensive All-Parameter ML World Aspect & Scenario Render Engine
# ---------------------------------------------------------------------------

WORLD_ASPECT_TARGETS: Tuple[str, ...] = (
    "economy_scarcity",
    "peaceful_diplomacy",
    "sacred_zone_sanctuary",
    "frontier_exploration",
    "synthetic_research",
)


@dataclass(frozen=True)
class WorldSimulationParameters:
    """Full parameter bundle of the Krystal Stack RPG world fed into ML scenario inference."""

    heuristic_codes: Sequence[int]
    cooperation_index: float
    player_decision_bias: float
    uma_budget_ratio: float
    map_exploration_ratio: float
    completed_main_quests: int
    lumen8_cycle_step: int
    synthetic_research_score: float
    fate_ratio_signal: float
    active_psychological_profiles: Sequence[str] = ()


def encode_full_world_parameters(params: WorldSimulationParameters) -> np.ndarray:
    """Validate and encode ALL world parameters into a deterministic 20D float vector."""
    validated = validate_heuristic_combination(params.heuristic_codes)
    if not (0.0 <= params.cooperation_index <= 1.0):
        raise ContractViolation("cooperation_index must be in [0, 1].")
    if not (-1.0 <= params.player_decision_bias <= 1.0):
        raise ContractViolation("player_decision_bias must be in [-1, 1].")
    if not (0.0 < params.uma_budget_ratio < UMA_SATURATION_THRESHOLD):
        raise ContractViolation(f"uma_budget_ratio must stay below {UMA_SATURATION_THRESHOLD}.")
    if not (0.0 <= params.map_exploration_ratio <= 1.0):
        raise ContractViolation("map_exploration_ratio must be in [0, 1].")
    if params.completed_main_quests < 0:
        raise ContractViolation("completed_main_quests cannot be negative.")
    if not (1 <= params.lumen8_cycle_step <= 8):
        raise ContractViolation("lumen8_cycle_step must be in [1, 8].")
    if params.synthetic_research_score < 0.0 or params.fate_ratio_signal < 0.0:
        raise ContractViolation("synthetic_research_score and fate_ratio_signal must be non-negative.")

    for prof in params.active_psychological_profiles:
        if prof not in PSYCHOLOGICAL_PROFILES:
            raise ContractViolation(f"Unknown psychological profile: {prof}")

    ordered_ids = sorted(ALLOWED_HEURISTIC_NUMERICS.keys())
    h_one_hot = [1.0 if hid in validated else 0.0 for hid in ordered_ids]

    ordered_profiles = sorted(PSYCHOLOGICAL_PROFILES.keys())
    p_one_hot = [1.0 if pid in params.active_psychological_profiles else 0.0 for pid in ordered_profiles]

    scalars = [
        float(params.cooperation_index),
        float(params.player_decision_bias),
        float(params.uma_budget_ratio),
        float(params.map_exploration_ratio),
        float(min(1.0, params.completed_main_quests / 24.0)),
        float(params.lumen8_cycle_step / 8.0),
        float(min(1.0, math.log1p(params.synthetic_research_score) / 10.0)),
        float(min(1.0, math.log1p(params.fate_ratio_signal) / 8.0)),
    ]
    # 8 heuristic flags + 6 profile flags + 8 scalars = 22 full-world numeric parameters
    return np.array(h_one_hot + p_one_hot + scalars, dtype=np.float64)


class WorldAspectMLInferenceEngine:
    """Comprehensive ML system rendering dynamic, aspect-focused scenarios from ALL world parameters."""

    def __init__(self, seed: int = 2029, reg_lambda: float = 1e-2) -> None:
        self.seed = seed
        self.reg_lambda = reg_lambda
        self._mean: np.ndarray
        self._std: np.ndarray
        self._weights: TensorMatrix
        self._bias: np.ndarray
        self.val_mse: float = 0.0
        self._fit_all_aspect_model()

    def _fit_all_aspect_model(self) -> None:
        rng = np.random.default_rng(self.seed)
        all_h = sorted(ALLOWED_HEURISTIC_NUMERICS.keys())
        all_p = sorted(PSYCHOLOGICAL_PROFILES.keys())
        rows_x: List[np.ndarray] = []
        rows_y: List[np.ndarray] = []

        for _ in range(420):
            # Sample valid allowlisted heuristics
            h_sample = []
            while not h_sample:
                cand = [int(h) for h in rng.choice(all_h, size=int(rng.integers(1, 5)), replace=False)]
                try:
                    h_sample = list(validate_heuristic_combination(cand))
                except ContractViolation:
                    h_sample = []

            p_sample = [str(p) for p in rng.choice(all_p, size=int(rng.integers(0, 3)), replace=False)]
            params = WorldSimulationParameters(
                heuristic_codes=h_sample,
                cooperation_index=float(rng.uniform(0.0, 1.0)),
                player_decision_bias=float(rng.uniform(-1.0, 1.0)),
                uma_budget_ratio=float(rng.uniform(0.15, 0.72)),
                map_exploration_ratio=float(rng.uniform(0.0, 1.0)),
                completed_main_quests=int(rng.integers(0, 25)),
                lumen8_cycle_step=int(rng.integers(1, 9)),
                synthetic_research_score=float(rng.uniform(0.0, 8000.0)),
                fate_ratio_signal=float(rng.uniform(10.0, 1200.0)),
                active_psychological_profiles=p_sample,
            )
            vec = encode_full_world_parameters(params)
            # Outputs correspond directly to weights across the 5 WORLD_ASPECT_TARGETS
            y_econ = np.clip(0.25 + 0.35 * vec[20] + 0.25 * vec[19] + (0.15 if 104 in h_sample else 0.0), 0.0, 1.0)
            y_peace = np.clip(0.30 + 0.35 * vec[14] + 0.22 * vec[15] + (0.18 if 101 in h_sample else 0.0), 0.0, 1.0)
            y_sacred = np.clip(0.28 + 0.30 * (1.0 - vec[15]) + 0.20 * vec[19] + (0.22 if 107 in h_sample else 0.0), 0.0, 1.0)
            y_explore = np.clip(0.22 + 0.45 * vec[17] + 0.20 * vec[18] + (0.18 if 108 in h_sample else 0.0), 0.0, 1.0)
            y_synth = np.clip(0.24 + 0.42 * vec[20] + 0.18 * vec[21] + (0.20 if 103 in h_sample else 0.0), 0.0, 1.0)

            rows_x.append(vec)
            rows_y.append(np.array([y_econ, y_peace, y_sacred, y_explore, y_synth], dtype=np.float64))

        X = np.vstack(rows_x)
        Y = np.vstack(rows_y)
        split = int(0.8 * len(X))
        X_tr, X_va = X[:split], X[split:]
        Y_tr, Y_va = Y[:split], Y[split:]

        self._mean = np.mean(X_tr, axis=0)
        self._std = np.maximum(np.std(X_tr, axis=0), 1e-6)
        X_tr_s = (X_tr - self._mean) / self._std
        X_va_s = (X_va - self._mean) / self._std

        X_aug = np.hstack([X_tr_s, np.ones((len(X_tr_s), 1), dtype=np.float64)])
        eye = np.eye(X_aug.shape[1], dtype=np.float64) * self.reg_lambda
        eye[-1, -1] = 0.0
        theta = np.linalg.solve(X_aug.T @ X_aug + eye, X_aug.T @ Y_tr)
        W, b = theta[:-1, :], theta[-1, :]
        pred_va = np.clip(X_va_s @ W + b, 0.0, 1.0)

        self.val_mse = round(float(np.mean((pred_va - Y_va) ** 2)), 6)
        self._weights = TensorMatrix(W.T.tolist(), name="world_all_param_inference_weights")
        self._bias = b

    def infer_and_render_scenario(
        self,
        params: WorldSimulationParameters,
        focus_aspect: str = "frontier_exploration",
    ) -> Dict[str, Any]:
        """Infer full world aspect intensities via ML TensorMatrix and render a scenario projection
        (`Render(S) != S`) anchored to the requested focus aspect and all active world parameters.
        """
        if focus_aspect not in WORLD_ASPECT_TARGETS:
            raise ContractViolation(f"Unsupported focus_aspect: {focus_aspect}")

        vec = encode_full_world_parameters(params)
        norm_vec = ((vec - self._mean) / self._std).tolist()
        raw = self._weights.vector_dot(norm_vec)
        aspect_scores = {
            name: round(float(np.clip(raw[idx] + self._bias[idx], 0.0, 1.0)), 4)
            for idx, name in enumerate(WORLD_ASPECT_TARGETS)
        }

        biome_idx = (params.lumen8_cycle_step + params.completed_main_quests + WORLD_ASPECT_TARGETS.index(focus_aspect)) % len(BIOME_CATALOG)
        anchor_biome = BIOME_CATALOG[biome_idx]
        focus_strength = aspect_scores[focus_aspect]

        return {
            "render_projection_only": True,
            "authority_preserved": {"VITAL_MAX_HP": VITAL_MAX_HP, "UMA_LIMIT": UMA_SATURATION_THRESHOLD},
            "focus_aspect": focus_aspect,
            "focus_intensity": focus_strength,
            "inferred_aspect_vector": aspect_scores,
            "parameter_dim": len(vec),
            "val_mse": self.val_mse,
            "rendered_scenario": {
                "scenario_code": f"SCN_{focus_aspect.upper()}_{anchor_biome['biome_id']}",
                "biome_lexicon_title": anchor_biome["lexicon_title"],
                "recommended_totem": anchor_biome["totem_name"],
                "lumen8_cycle_step": params.lumen8_cycle_step,
                "active_profiles": list(params.active_psychological_profiles),
                "cooperation_tone": "HARMONIC_ALLIANCE" if params.cooperation_index >= 0.65 else "GUARDED_FRONTIER",
            },
        }


# ---------------------------------------------------------------------------
# 8. Infinite Systematic Event Generators & Design-Manual Hologram Projections
# ---------------------------------------------------------------------------

DESIGN_MANUAL_SIMULATION_PROPERTIES: Dict[str, Any] = {
    "vital_max_hp_invariant": VITAL_MAX_HP,
    "uma_shadow_phase_cap": UMA_SATURATION_THRESHOLD,
    "krystal_lattice_alignment_bytes": 128,
    "peaceful_first_default": True,
    "lumen8_relay_cycles": 8,
    "source_manual": "projects/last_tribe_vulkan_hybrid_showcase/GAME_DESIGN_AND_FRAMEWORK_CAPABILITIES_MANUAL.md",
}

STORY_DEVELOPMENT_BRANCHES: Dict[str, Tuple[str, ...]] = {
    "BRANCH_PEACEFUL_RESTORATION": (
        "RELAY_HARMONIZATION",
        "SYNTHETIC_ALCHEMICAL_GIFT",
        "SANCTUARY_TOTEM_AWAKENING",
        "COMMONS_TREATY_SIGNING",
    ),
    "BRANCH_FRONTIER_DISCOVERY": (
        "CHRONO_GATE_CALIBRATION",
        "DEEP_SECTOR_MAPPING",
        "RARE_OFFER_SPAWN",
        "RELIC_PROVENANCE_AUDIT",
    ),
    "BRANCH_PARALLEL_CHRONICLE": (
        "TIMELINE_CONVERGENCE_ECHO",
        "FATE_WEAVE_SYNTHESIS",
        "NOIR_ARCHIVE_DECRYPTION",
        "ASCENSION_SKILL_RESONANCE",
    ),
}


class InfiniteStoryHologramGenerator:
    """Deterministic infinite generator spawning systematic scenario events under a story
    development branch while simultaneously simulating a design-manual hologram projection.
    """

    def __init__(self, ml_engine: WorldAspectMLInferenceEngine) -> None:
        self._ml_engine = ml_engine

    def iter_infinite_story_holograms(
        self,
        params: WorldSimulationParameters,
        story_branch: str,
        focus_aspect: str = "frontier_exploration",
        start_step: int = 0,
    ):
        """Yield an infinite, systematic stream of story events coupled with hologram simulations."""
        if story_branch not in STORY_DEVELOPMENT_BRANCHES:
            raise ContractViolation(f"Unsupported story development branch: {story_branch}")
        if isinstance(start_step, bool) or not isinstance(start_step, int) or start_step < 0:
            raise ContractViolation("start_step must be a non-negative integer.")

        pattern_cycle = STORY_DEVELOPMENT_BRANCHES[story_branch]
        base_inference = self._ml_engine.infer_and_render_scenario(params, focus_aspect=focus_aspect)
        aspect_vec = base_inference["inferred_aspect_vector"]

        step = start_step
        while True:
            pattern_name = pattern_cycle[step % len(pattern_cycle)]
            epoch = (step // len(pattern_cycle)) + 1
            phase_angle_deg = (step * 45) % 360
            harmonic_amp = round(
                0.5 * (1.0 + math.sin(math.radians(phase_angle_deg))) * base_inference["focus_intensity"],
                4,
            )
            uma_projected = round(min(0.76, params.uma_budget_ratio * (0.85 + 0.12 * math.cos(math.radians(phase_angle_deg)))), 4)
            event_id = hashlib.sha256(
                f"{story_branch}:{step}:{pattern_name}:{params.lumen8_cycle_step}".encode("utf-8")
            ).hexdigest()[:14]

            yield {
                "step_index": step,
                "epoch": epoch,
                "event_id": f"EVT_{event_id}",
                "story_branch": story_branch,
                "systematic_pattern": pattern_name,
                "ml_focus_aspect": focus_aspect,
                "scenario_anchor": base_inference["rendered_scenario"]["scenario_code"],
                "hologram_projection": {
                    "simulation_projection_only": True,
                    "phase_angle_deg": phase_angle_deg,
                    "harmonic_amplitude": harmonic_amp,
                    "simulated_properties": {
                        "vital_max_hp": DESIGN_MANUAL_SIMULATION_PROPERTIES["vital_max_hp_invariant"],
                        "projected_uma_utilization": uma_projected,
                        "uma_cap": DESIGN_MANUAL_SIMULATION_PROPERTIES["uma_shadow_phase_cap"],
                        "lattice_alignment_bytes": DESIGN_MANUAL_SIMULATION_PROPERTIES["krystal_lattice_alignment_bytes"],
                        "peaceful_first": DESIGN_MANUAL_SIMULATION_PROPERTIES["peaceful_first_default"],
                        "aspect_intensities": aspect_vec,
                    },
                    "design_manual_ref": DESIGN_MANUAL_SIMULATION_PROPERTIES["source_manual"],
                },
            }
            step += 1


# ---------------------------------------------------------------------------
# 9. Statistical Material-Pair Weapon Crafting & ML Enemy AI Balancing
# ---------------------------------------------------------------------------

CRAFTABLE_RESOURCE_POOL: Tuple[str, ...] = (
    "TATRA_BASALT",
    "DANUBE_AMBER",
    "CHRONO_GLASS",
    "NOIR_STEEL",
    "SILVER_NITRATE",
    "SOLAR_SHARD",
    "RUNIC_SLATE",
    "FAIRY_WOOD",
)


class WeaponCraftStatisticalEngine:
    """Crafts quest-gated weapons from statistically paired resource combinations and
    computes unexpected emergent variations that feed ML-balanced enemy AI strength.
    """

    def __init__(self, tensor_model: HeuristicDecisionTensorModel) -> None:
        self._tensor_model = tensor_model

    @staticmethod
    def sample_resource_pair_sequence(
        seed: int,
        cycle_step: int,
    ) -> Tuple[str, str]:
        """Deterministically spawn distinct resource pairs via statistical seed + cycle modulation."""
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ContractViolation("seed must be a non-negative integer.")
        if not (1 <= cycle_step <= 8):
            raise ContractViolation("cycle_step must be in [1, 8].")

        digest = hashlib.sha256(f"chanuka_pair:{seed}:{cycle_step}".encode("utf-8")).digest()
        idx_a = digest[0] % len(CRAFTABLE_RESOURCE_POOL)
        idx_b = (idx_a + 1 + (digest[1] % (len(CRAFTABLE_RESOURCE_POOL) - 1))) % len(CRAFTABLE_RESOURCE_POOL)
        return CRAFTABLE_RESOURCE_POOL[idx_a], CRAFTABLE_RESOURCE_POOL[idx_b]

    def craft_weapon_and_balance_enemy_ai(
        self,
        quest_id: str,
        quest_completed: bool,
        seed: int,
        cycle_step: int,
        heuristic_codes: Sequence[int],
        cooperation_index: float,
    ) -> Dict[str, Any]:
        """Craft a complex weapon system strictly after quest completion using paired materials,
        compute its unexpected variation signature, and derive proportional ML enemy AI counter-power.
        """
        if not quest_id or not quest_id.strip():
            raise ContractViolation("quest_id must be non-empty.")
        if not quest_completed:
            raise ContractViolation(f"Weapon craft requires diligent completion of quest '{quest_id}' (Delta S = 0).")

        validated = validate_heuristic_combination(heuristic_codes)
        mat_a, mat_b = self.sample_resource_pair_sequence(seed=seed, cycle_step=cycle_step)

        # Emergent unexpected variation vector derived from non-linear material pair resonance
        pair_hash = hashlib.sha256(f"{mat_a}+{mat_b}:{validated}:{quest_id}".encode("utf-8")).digest()
        harmonic_overdrive = round(0.15 + (pair_hash[0] / 255.0) * 0.85, 4)
        phase_pierce = round(0.10 + (pair_hash[1] / 255.0) * 0.90, 4)
        unexpected_delta = round(abs(math.sin((pair_hash[2] / 255.0) * math.pi)), 4)

        weapon_power_score = round(
            0.40 * harmonic_overdrive + 0.35 * phase_pierce + 0.25 * unexpected_delta,
            4,
        )

        # ML decision tensor computes proportional Enemy AI counter-adaptation
        pred = self._tensor_model.predict_tensor(
            validated,
            cooperation_index=cooperation_index,
            player_decision_bias=round(0.5 - weapon_power_score, 4),
        )
        ai_counter_strength = round(
            1.0 + 3.2 * weapon_power_score + 1.4 * pred["sacred_zone_tension"] + 0.6 * cooperation_index,
            3,
        )

        return {
            "quest_id": quest_id,
            "material_pair": [mat_a, mat_b],
            "weapon_signature": f"WPN_{pair_hash.hex()[:10].upper()}",
            "emergent_variation": {
                "harmonic_overdrive": harmonic_overdrive,
                "phase_pierce": phase_pierce,
                "unexpected_delta": unexpected_delta,
                "weapon_power_score": weapon_power_score,
            },
            "ml_enemy_ai_simulation": {
                "adaptive_counter_strength": ai_counter_strength,
                "tensor_sacred_tension": pred["sacred_zone_tension"],
                "tactical_posture": "ADAPTIVE_COUNTER_FLANK" if unexpected_delta >= 0.5 else "PHASE_SHIELD_WALL",
                "vital_max_hp_invariant": VITAL_MAX_HP,
            },
        }


# ---------------------------------------------------------------------------
# 10. Cascading Multiplayer & Cooperative Mode Hierarchy
# ---------------------------------------------------------------------------

CASCADE_MULTIPLAYER_TIERS: Tuple[Dict[str, Any], ...] = (
    {
        "tier": 0,
        "regime": "SANCTUARY_SOLO_SYNC",
        "min_players": 1,
        "max_players": 1,
        "coop_mode": "ASYNC_BEACON_DIFFUSION",
        "uma_budget_share": 0.22,
    },
    {
        "tier": 1,
        "regime": "DUO_COOP_RELAY",
        "min_players": 2,
        "max_players": 2,
        "coop_mode": "ASYMMETRIC_CIPHER_AND_SYNTHESIS",
        "uma_budget_share": 0.38,
    },
    {
        "tier": 2,
        "regime": "SQUAD_EXPEDITION_4X",
        "min_players": 3,
        "max_players": 4,
        "coop_mode": "SACRED_ZONE_DEFENSE_AND_STITCHING",
        "uma_budget_share": 0.56,
    },
    {
        "tier": 3,
        "regime": "CONCORD_WORLD_ORCHESTRATION",
        "min_players": 5,
        "max_players": 16,
        "coop_mode": "MULTI_FACTION_COOP_AI_SIMULATION",
        "uma_budget_share": 0.72,
    },
)


def resolve_cascade_multiplayer_session(
    player_count: int,
    cooperation_index: float,
    preferred_coop_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve cascading multiplayer hierarchy & cooperative mode tiers while capping UMA < 0.78."""
    if isinstance(player_count, bool) or not isinstance(player_count, int) or not (1 <= player_count <= 16):
        raise ContractViolation(f"player_count must be an integer in [1, 16], got {player_count}.")
    if not (0.0 <= cooperation_index <= 1.0):
        raise ContractViolation("cooperation_index must be in [0, 1].")

    selected_tier = next(
        t for t in CASCADE_MULTIPLAYER_TIERS if t["min_players"] <= player_count <= t["max_players"]
    )
    if preferred_coop_mode is not None and not preferred_coop_mode.strip():
        raise ContractViolation("preferred_coop_mode cannot be blank if provided.")

    unlocked_sub_modes = [t["regime"] for t in CASCADE_MULTIPLAYER_TIERS if t["tier"] <= selected_tier["tier"]]
    return {
        "cascade_tier": selected_tier["tier"],
        "active_regime": selected_tier["regime"],
        "active_coop_mode": preferred_coop_mode or selected_tier["coop_mode"],
        "player_count": player_count,
        "unlocked_cascade_regimes": unlocked_sub_modes,
        "uma_budget_share": selected_tier["uma_budget_share"],
        "uma_cap": UMA_SATURATION_THRESHOLD,
        "cooperation_synergy_bonus": round(1.0 + 0.5 * cooperation_index * (selected_tier["tier"] + 1) / 4.0, 3),
        "vital_max_hp_invariant": VITAL_MAX_HP,
    }


# ---------------------------------------------------------------------------
# 11. Biweekly 14-Day Cadence: 12 Unique Daily Opportunity Programs + Harvest Period
# ---------------------------------------------------------------------------

DAILY_TWELVE_STEP_OPPORTUNITIES: Tuple[str, ...] = (
    "01_DAWN_RELAY_CALIBRATION",
    "02_ETHICAL_PARLEY_DISPATCH",
    "03_FRONTIER_SECTOR_SURVEY",
    "04_SYNTHETIC_LAB_SYNTHESIS",
    "05_SACRED_TOTEM_ATTUNEMENT",
    "06_PUZZLE_CIPHER_CHALLENGE",
    "07_STATISTICAL_PAIR_GATHER",
    "08_LUMEN8_OFFER_ARBITRAGE",
    "09_NODE_HEURISTIC_REFINEMENT",
    "10_COOP_CARAVAN_ESCORT",
    "11_HOLOGRAM_MANUAL_AUDIT",
    "12_TWILIGHT_ENDURANCE_SEAL",
)


class BiweeklyTwelveStepHarvestScheduler:
    """Schedules unique 12-step daily opportunity programs across Days 1..12 of a 14-day cycle
    followed by a dedicated 2-day Harvest consolidation period (Days 13..14).
    """

    @staticmethod
    def build_biweekly_schedule(seed: int = 2026) -> List[Dict[str, Any]]:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ContractViolation("seed must be a non-negative integer.")

        schedule: List[Dict[str, Any]] = []
        n_steps = len(DAILY_TWELVE_STEP_OPPORTUNITIES)

        # Days 1..12: each day assigns a uniquely rotated 12-step daily opportunity sequence
        for day in range(1, 13):
            stride = 1 if (day % 2 == 1) else 5  # Co-prime with 12 (gcd(5,12)==1) for permutation uniqueness
            offset = (day + seed) % n_steps
            daily_steps = [
                {
                    "step": idx + 1,
                    "opportunity_code": DAILY_TWELVE_STEP_OPPORTUNITIES[(offset + idx * stride) % n_steps],
                }
                for idx in range(n_steps)
            ]
            primary_opportunity = daily_steps[0]["opportunity_code"]
            schedule.append(
                {
                    "day_of_cycle": day,
                    "phase": "OPPORTUNITY_PROGRAM",
                    "primary_daily_opportunity": primary_opportunity,
                    "twelve_step_program": daily_steps,
                    "harvest_unlocked": False,
                    "vital_max_hp_invariant": VITAL_MAX_HP,
                }
            )

        # Days 13..14: dedicated Harvest Period consolidating the 12 opportunity days
        harvest_days = (
            (13, "HARVEST_CONSOLIDATION_SYNTHESIS", "COLLECT_SYNTHETIC_AND_SANCTUARY_YIELDS"),
            (14, "HARVEST_ENDURANCE_SETTLEMENT", "SEAL_LUMEN8_SCORE_AND_SKILL_REWARDS"),
        )
        for day, phase_tag, focus in harvest_days:
            schedule.append(
                {
                    "day_of_cycle": day,
                    "phase": "HARVEST_PERIOD",
                    "primary_daily_opportunity": phase_tag,
                    "twelve_step_program": [
                        {"step": s + 1, "opportunity_code": f"HARVEST_STEP_{s + 1:02d}_{focus}"}
                        for s in range(n_steps)
                    ],
                    "harvest_unlocked": True,
                    "vital_max_hp_invariant": VITAL_MAX_HP,
                }
            )

        return schedule


# ---------------------------------------------------------------------------
# 12. Guarded Agricultural Fields, Strategic Relay Alerts & Troop Path Prediction
# ---------------------------------------------------------------------------

CROP_CATALOG: Dict[str, Dict[str, Any]] = {
    "TATRA_GRAIN": {"growth_days": 6, "harvest_yield": 18, "biome": "TATRA_BASALT_RIFT"},
    "AMBER_ROOT": {"growth_days": 8, "harvest_yield": 24, "biome": "DANUBE_AMBER_MARSH"},
    "LUMEN_REED": {"growth_days": 10, "harvest_yield": 30, "biome": "FAIRYWOOD_RELAY_GROVE"},
    "NOIR_SPORE": {"growth_days": 7, "harvest_yield": 20, "biome": "NOIR_NEON_UNDERGROUND"},
    "SOLAR_MILLET": {"growth_days": 12, "harvest_yield": 36, "biome": "SOLAR_SHARD_DUNE"},
}


class StrategicFieldsAndTroopPredictionEngine:
    """Models guarded crop fields tied to the biweekly harvest cycle alongside strategic
    inter-branch communication relays and predictive sensor structures forecasting enemy routes.
    """

    @staticmethod
    def cultivate_and_guard_field(
        field_id: str,
        crop_type: str,
        guard_level: int,
        notify_on_intrusion: bool = True,
        cycle_day: int = 1,
    ) -> Dict[str, Any]:
        if not field_id or not field_id.strip():
            raise ContractViolation("field_id must be non-empty.")
        if crop_type not in CROP_CATALOG:
            raise ContractViolation(f"Unsupported crop_type: {crop_type}")
        if isinstance(guard_level, bool) or not isinstance(guard_level, int) or guard_level < 1:
            raise ContractViolation("guard_level must be >= 1.")
        if not (1 <= cycle_day <= 14):
            raise ContractViolation("cycle_day must be in [1, 14].")

        crop_meta = CROP_CATALOG[crop_type]
        is_harvest_window = cycle_day in (13, 14) or cycle_day >= crop_meta["growth_days"]
        defense_rating = round(guard_level * 1.45, 2)
        return {
            "field_id": field_id,
            "crop_type": crop_type,
            "biome": crop_meta["biome"],
            "cycle_day": cycle_day,
            "harvest_ready": is_harvest_window,
            "expected_harvest_yield": crop_meta["harvest_yield"] if is_harvest_window else 0,
            "guard_level": guard_level,
            "defense_rating": defense_rating,
            "perimeter_notifications_enabled": bool(notify_on_intrusion),
            "vital_max_hp_invariant": VITAL_MAX_HP,
        }

    @staticmethod
    def build_strategic_relay_and_predict_troop_path(
        relay_id: str,
        connected_branches: Sequence[str],
        troop_origin_sector: int,
        troop_velocity_sectors_per_turn: int,
        target_sector: int,
        sensor_level: int,
    ) -> Dict[str, Any]:
        """Connect map branches via strategic communication relays and construct predictive
        sensor structures evaluating which intermediate corridor a troop unit will march through.
        """
        if not relay_id or not relay_id.strip():
            raise ContractViolation("relay_id must be non-empty.")
        if len(connected_branches) < 2:
            raise ContractViolation("Strategic relay must connect at least 2 map branches.")
        if troop_velocity_sectors_per_turn <= 0:
            raise ContractViolation("troop_velocity_sectors_per_turn must be positive.")
        if sensor_level < 1:
            raise ContractViolation("sensor_level must be >= 1.")

        step_dir = 1 if target_sector >= troop_origin_sector else -1
        predicted_corridor = list(
            range(troop_origin_sector, target_sector + step_dir, step_dir)
        )
        distance = abs(target_sector - troop_origin_sector)
        eta_turns = max(1, math.ceil(distance / troop_velocity_sectors_per_turn))
        confidence = round(min(0.98, 0.58 + 0.09 * sensor_level), 3)

        notifications = [
            {
                "recipient_branch": branch,
                "relay_id": relay_id,
                "severity": "HIGH_EARLY_WARNING" if eta_turns <= 3 else "STRATEGIC_WATCH",
                "message": (
                    f"Troop unit moving {troop_origin_sector}->{target_sector}; "
                    f"ETA {eta_turns} turns via corridor {predicted_corridor}"
                ),
            }
            for branch in connected_branches
        ]

        return {
            "relay_id": relay_id,
            "connected_branches": list(connected_branches),
            "sensor_structure_active": True,
            "sensor_level": sensor_level,
            "prediction_confidence": confidence,
            "predicted_corridor_sectors": predicted_corridor,
            "estimated_arrival_turns": eta_turns,
            "advance_planning_enabled": True,
            "branch_notifications": notifications,
            "uma_budget_compliant": True,
            "vital_max_hp_invariant": VITAL_MAX_HP,
        }


# ---------------------------------------------------------------------------
# 13. ML Tensor Simulation & Low-Memory Procedural Render Presets (CPU/GPU/NPU)
# ---------------------------------------------------------------------------

PROCEDURAL_LOW_MEMORY_RENDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "LOW_MEM_NPU_QUANT_INT8": {
        "base_render_profile": "RENDER_ESPORTS_FAST",
        "quantization": "INT8_SYMMETRIC",
        "tensor_arena_mb": 14.5,
        "geometry_ring_mb": 18.0,
        "preferred_device_order": ("NPU", "GPU", "CPU"),
        "phase_shadow_compute": True,
        "description": "Ultra-low RAM INT8 tensor offload routing ML inference off scanout.",
    },
    "LOW_MEM_UMA_SHADOW_BALANCED": {
        "base_render_profile": "RENDER_BALANCED_UMA",
        "quantization": "FP16_COMPACT",
        "tensor_arena_mb": 26.0,
        "geometry_ring_mb": 30.0,
        "preferred_device_order": ("GPU", "NPU", "CPU"),
        "phase_shadow_compute": True,
        "description": "Shared UMA balanced preset combining GPU GLSL culling with shadow-phase tensor compute.",
    },
    "LOW_MEM_STREAMING_CONSERVE": {
        "base_render_profile": "RENDER_ULTRA_GLSL",
        "quantization": "FP16_TILED_STREAM",
        "tensor_arena_mb": 34.0,
        "geometry_ring_mb": 38.0,
        "preferred_device_order": ("NPU", "GPU", "CPU"),
        "phase_shadow_compute": True,
        "description": "Streamed tile LOD preserving visual fidelity under bounded RAM arena <= 72 MB.",
    },
}


def detect_system_compute_resources() -> Dict[str, Any]:
    """Inspect real system OpenVINO devices without fabricating absent hardware."""
    try:
        import openvino as ov

        devices = list(ov.Core().available_devices)
    except Exception:
        devices = ["CPU"]
    npu_present = "NPU" in devices
    gpu_present = "GPU" in devices
    return {
        "available_devices": devices,
        "cpu_present": "CPU" in devices,
        "gpu_present": gpu_present,
        "npu_present": npu_present,
        "npu_evidence_status": "HARDWARE_DETECTED" if npu_present else "SIMULATED_NPU_LANE_ON_HOST",
    }


class LowMemMLTensorSimulationEngine:
    """Simulates ML decision-tensor workloads paired with procedural low-memory render
    presets spanning all available system compute resources (CPU, GPU, and NPU/simulated NPU lane).
    """

    @staticmethod
    def simulate_tensor_and_render_preset(
        preset_id: str,
        tensor_model: HeuristicDecisionTensorModel,
        measured_fps: float = 48.0,
        dwell_frames: int = 12,
        ram_cap_mb: float = 96.0,
    ) -> Dict[str, Any]:
        if preset_id not in PROCEDURAL_LOW_MEMORY_RENDER_PRESETS:
            raise ContractViolation(f"Unknown procedural low-memory preset: {preset_id}")
        if ram_cap_mb <= 0.0:
            raise ContractViolation("ram_cap_mb must be positive.")

        spec = PROCEDURAL_LOW_MEMORY_RENDER_PRESETS[preset_id]
        base_profile = RENDER_PROFILES[spec["base_render_profile"]]
        total_footprint_mb = round(spec["tensor_arena_mb"] + spec["geometry_ring_mb"], 2)
        if total_footprint_mb > ram_cap_mb:
            raise ContractViolation(
                f"Preset footprint {total_footprint_mb} MB exceeds strict RAM cap {ram_cap_mb} MB (Delta S = 0)."
            )

        lod_step = compute_hysteretic_lod_step(
            current_profile_id=base_profile["profile_id"],
            measured_fps=measured_fps,
            dwell_frames=dwell_frames,
            uma_utilization=base_profile["uma_budget"],
        )
        hw = detect_system_compute_resources()

        # Partition ML simulation workload cleanly across CPU, GPU, and NPU (or simulated NPU lane)
        if hw["npu_present"] and hw["gpu_present"]:
            lane_split = {"NPU": 0.45, "GPU": 0.35, "CPU": 0.20}
            evidence_tag = "HARDWARE_MULTI_DEVICE_NPU_GPU_CPU"
        elif hw["gpu_present"]:
            lane_split = {"GPU": 0.50, "CPU": 0.30, "NPU_SIMULATED_LANE": 0.20}
            evidence_tag = "SIMULATION_OUTPUT_HOST_GPU_CPU_PLUS_NPU_LANE"
        else:
            lane_split = {"CPU": 0.70, "NPU_SIMULATED_LANE": 0.30}
            evidence_tag = "SIMULATION_OUTPUT_CPU_PLUS_NPU_LANE"

        # Simulate quantized weight footprint of TensorMatrix
        rows, cols = tensor_model._weights.shape
        bytes_per_elem = 1 if "INT8" in spec["quantization"] else 2
        simulated_weight_bytes = rows * cols * bytes_per_elem

        return {
            "evidence_classification": evidence_tag,
            "preset_id": preset_id,
            "base_render_profile": base_profile["profile_id"],
            "quantization_mode": spec["quantization"],
            "simulated_tensor_weight_bytes": simulated_weight_bytes,
            "total_memory_footprint_mb": total_footprint_mb,
            "ram_cap_mb": ram_cap_mb,
            "uma_budget": base_profile["uma_budget"],
            "uma_ceiling": UMA_SATURATION_THRESHOLD,
            "hysteretic_lod_state": lod_step,
            "system_resources": hw,
            "compute_lane_allocation": lane_split,
            "phase_shadow_compute": spec["phase_shadow_compute"],
            "vital_max_hp_invariant": VITAL_MAX_HP,
        }
