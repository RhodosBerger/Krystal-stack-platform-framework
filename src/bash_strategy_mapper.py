#!/usr/bin/env python3
"""
================================================================================
KRYSTAL-STACK: BASH STRATEGY MAPPER (NS_BASH_02)
================================================================================
Module: src/bash_strategy_mapper.py
Purpose: Map semantic primitives to L0-L8 layer affinity, strategy tier,
         constraint bounds, rollback plans, and risk scores.
Constitutional Invariant: VITAL_MAX_HP == 6
================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import VITAL_MAX_HP, ContractViolation
from krystal_kernel.sovereign_bot_scale_dimensioner import (
    LayerSystemId,
    ScaleDomain,
    GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER,
)
from src.bash_semantic_analyzer import SemanticPrimitive, BashOpType

if VITAL_MAX_HP != 6:
    raise ContractViolation(f"Constitutional invariant breach: VITAL_MAX_HP must be 6, got {VITAL_MAX_HP}")


# ==============================================================================
# 1. STRATEGY TAG DATA STRUCTURE
# ==============================================================================

@dataclass(frozen=True)
class StrategyTag:
    """
    Strategy metadata for a semantic primitive.
    Includes layer affinity, tier, constraint bounds, rollback plan, and risk score.
    """
    primitive_id: str
    op_type: BashOpType
    layer_affinity: LayerSystemId
    strategy_tier: str  # READ_ONLY, MUTATING_LOCAL, MUTATING_SYSTEM, PRIVILEGED, LONG_RUNNING
    constraint_bounds: Dict[str, Any]
    rollback_plan: str
    risk_score: float  # [0.0, 1.0]
    concurrency_limit: int
    latency_budget_ms: float
    memory_budget: float  # normalized [0.0, 1.0]
    requires_sudo: bool
    vital_max_hp: int = VITAL_MAX_HP

    def __post_init__(self) -> None:
        if self.vital_max_hp != VITAL_MAX_HP:
            raise ContractViolation(f"VITAL_MAX_HP breach in StrategyTag: {self.vital_max_hp} != {VITAL_MAX_HP}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["op_type"] = self.op_type.value
        d["layer_affinity"] = self.layer_affinity.value
        return d


@dataclass
class LayerBudgetStatus:
    """Current budget status for a sovereign layer."""
    layer_id: LayerSystemId
    max_concurrency: int
    active_operations: int = 0
    available_slots: int = 0
    memory_pressure: float = 0.0  # [0.0, 1.0]
    latency_headroom_ms: float = 0.0
    utilization_ratio: float = 0.0  # active / max
    vital_max_hp: int = VITAL_MAX_HP

    def __post_init__(self) -> None:
        if self.vital_max_hp != VITAL_MAX_HP:
            raise ContractViolation(f"VITAL_MAX_HP breach in LayerBudgetStatus: {self.vital_max_hp} != {VITAL_MAX_HP}")
        if self.available_slots == 0:
            self.available_slots = self.max_concurrency - self.active_operations

    def can_accommodate(self, tag: StrategyTag) -> bool:
        """Check if layer can accommodate this operation."""
        return (
            self.available_slots >= 1 and
            self.memory_pressure + tag.memory_budget <= 1.0 and
            self.latency_headroom_ms >= tag.latency_budget_ms
        )


# ==============================================================================
# 2. LAYER-TO-SCALE DOMAIN MAPPING
# ==============================================================================

LAYER_SCALE_MAP: Dict[LayerSystemId, ScaleDomain] = {
    LayerSystemId.L0_SILICON_PDN: ScaleDomain.MICRO_SILICON_NS,
    LayerSystemId.L1_CHRONO_UMA: ScaleDomain.MESO_VBLANK_MS,
    LayerSystemId.L2_SPATIAL_SYMPLECTIC: ScaleDomain.MESO_VBLANK_MS,
    LayerSystemId.L3_COGNITIVE_CADENCE: ScaleDomain.MACRO_CADENCE_MS,
    LayerSystemId.L4_COORDINATION_FABRIC: ScaleDomain.MESO_VBLANK_MS,
    LayerSystemId.L5_CONSTITUTIONAL_GATE: ScaleDomain.EPOCH_GOVERNANCE_S,
    LayerSystemId.L6_EXECUTION_FABRIC: ScaleDomain.MICRO_SILICON_NS,
    LayerSystemId.L7_BACKPRESSURE_CONTROLLER: ScaleDomain.MESO_VBLANK_MS,
    LayerSystemId.L8_TRANSACTIONAL_COMMIT_LEDGER: ScaleDomain.MESO_VBLANK_MS,
}


# ==============================================================================
# 3. BASH STRATEGY MAPPER
# ==============================================================================

class BashStrategyMapper:
    """
    Maps semantic primitives to strategy tags with layer affinity,
    constraint bounds, rollback plans, and risk scores.
    Integrates with SovereignBotScaleDimensioner for layer budgets.
    """

    # Tier weights for risk scoring
    TIER_RISK_WEIGHTS: Dict[str, float] = {
        "READ_ONLY": 0.1,
        "MUTATING_LOCAL": 0.4,
        "MUTATING_SYSTEM": 0.6,
        "PRIVILEGED": 0.8,
        "LONG_RUNNING": 0.5,
    }

    # Base constraint templates per op_type
    OP_CONSTRAINT_TEMPLATES: Dict[str, Dict[str, Any]] = {
        "FILE_READ": {
            "max_memory": 0.5, "max_latency_ms": 100, "max_concurrency": 16,
            "requires_sudo": False, "timeout_s": 30
        },
        "FILE_WRITE": {
            "max_memory": 0.6, "max_latency_ms": 500, "max_concurrency": 4,
            "requires_sudo": False, "timeout_s": 60
        },
        "PROCESS_SPAWN": {
            "max_memory": 0.7, "max_latency_ms": 30000, "max_concurrency": 4,
            "requires_sudo": False, "timeout_s": 300
        },
        "PIPE": {
            "max_memory": 0.5, "max_latency_ms": 100, "max_concurrency": 8,
            "requires_sudo": False, "timeout_s": 60
        },
        "REDIRECT": {
            "max_memory": 0.5, "max_latency_ms": 200, "max_concurrency": 8,
            "requires_sudo": False, "timeout_s": 30
        },
        "NETWORK": {
            "max_memory": 0.6, "max_latency_ms": 5000, "max_concurrency": 4,
            "requires_sudo": False, "timeout_s": 30, "uma_ceiling": 0.78
        },
        "PACKAGE": {
            "max_memory": 0.8, "max_latency_ms": 300000, "max_concurrency": 1,
            "requires_sudo": True, "timeout_s": 600
        },
        "VARIABLE": {
            "max_memory": 0.1, "max_latency_ms": 10, "max_concurrency": 64,
            "requires_sudo": False, "timeout_s": 5
        },
        "CONTROL_FLOW": {
            "max_memory": 0.5, "max_latency_ms": 3600000, "max_concurrency": 4,
            "requires_sudo": False, "timeout_s": 3600, "max_iterations": 10000
        },
        "UNKNOWN": {
            "max_memory": 0.5, "max_latency_ms": 1000, "max_concurrency": 4,
            "requires_sudo": False, "timeout_s": 60
        },
    }

    # Rollback plan templates per op_type
    ROLLBACK_TEMPLATES: Dict[str, str] = {
        "FILE_READ": "No rollback needed (read-only operation)",
        "FILE_WRITE": "Backup file before write; restore original on failure (cp {file}.bak {file})",
        "PROCESS_SPAWN": "Track spawned PID; send SIGTERM then SIGKILL on rollback (kill -TERM {pid} && sleep 2 && kill -KILL {pid})",
        "PIPE": "Terminate pipeline processes; upstream may need individual termination",
        "REDIRECT": "Same as FILE_WRITE/FILE_READ depending on redirection direction",
        "NETWORK": "Close open connections; remove temporary download files; release port bindings",
        "PACKAGE": "Package removal with autoremove; restore configuration from backup (apt-get remove --purge {pkg} && apt-get autoremove)",
        "VARIABLE": "Unset variable; restore previous value from snapshot if tracked",
        "CONTROL_FLOW": "Break/continue handling; send SIGINT to loop process; track iteration counter",
        "UNKNOWN": "Manual review required; snapshot system state before execution",
    }

    def __init__(self, dimensioner: Optional[Any] = None) -> None:
        self._dimensioner = dimensioner or GLOBAL_SOVEREIGN_BOT_SCALE_DIMENSIONER
        self._layer_budgets: Dict[LayerSystemId, LayerBudgetStatus] = {}
        self._refresh_layer_budgets()

    def _refresh_layer_budgets(self) -> None:
        """Refresh layer budget status from sovereign dimensioner."""
        for layer_id in LayerSystemId:
            profile = self._dimensioner.get_scale_profile(LAYER_SCALE_MAP[layer_id])
            # Estimate current load (simplified: assume 20% baseline utilization)
            active = max(1, int(profile.max_concurrency * 0.2))
            self._layer_budgets[layer_id] = LayerBudgetStatus(
                layer_id=layer_id,
                max_concurrency=profile.max_concurrency,
                active_operations=active,
                available_slots=profile.max_concurrency - active,
                memory_pressure=0.2,  # baseline
                latency_headroom_ms=profile.max_latency_budget_ms,  # per-operation budget
                utilization_ratio=active / profile.max_concurrency,
            )

    def map(self, primitives: List[SemanticPrimitive]) -> List[StrategyTag]:
        """
        Map a list of semantic primitives to strategy tags.
        """
        tags: List[StrategyTag] = []
        for prim in primitives:
            tag = self._map_primitive(prim)
            tags.append(tag)
        return tags

    def _map_primitive(self, prim: SemanticPrimitive) -> StrategyTag:
        """Map a single semantic primitive to a strategy tag."""
        op_type_str = prim.op_type.value

        # Get base templates
        constraints = self.OP_CONSTRAINT_TEMPLATES.get(op_type_str, self.OP_CONSTRAINT_TEMPLATES["UNKNOWN"])
        rollback = self.ROLLBACK_TEMPLATES.get(op_type_str, self.ROLLBACK_TEMPLATES["UNKNOWN"])

        # Layer affinity from primitive (already set by analyzer)
        layer = prim.layer_affinity

        # Strategy tier from primitive
        tier = prim.strategy_tier

        # Compute risk score: base tier weight + constraint pressure + confidence penalty
        base_risk = self.TIER_RISK_WEIGHTS.get(tier, 0.5)
        constraint_pressure = self._compute_constraint_pressure(constraints)
        confidence_penalty = (1.0 - prim.confidence) * 0.3
        risk_score = min(1.0, base_risk + constraint_pressure + confidence_penalty)

        # Get layer budget
        budget = self._layer_budgets.get(layer)
        concurrency_limit = budget.max_concurrency if budget else 4

        return StrategyTag(
            primitive_id=prim.primitive_id,
            op_type=prim.op_type,
            layer_affinity=layer,
            strategy_tier=tier,
            constraint_bounds=constraints,
            rollback_plan=rollback,
            risk_score=risk_score,
            concurrency_limit=concurrency_limit,
            latency_budget_ms=constraints.get("max_latency_ms", 1000.0),
            memory_budget=constraints.get("max_memory", 0.5),
            requires_sudo=constraints.get("requires_sudo", False),
        )

    def _compute_constraint_pressure(self, constraints: Dict[str, Any]) -> float:
        """Compute additional risk from tight constraints."""
        pressure = 0.0
        # High memory budget -> higher pressure
        mem = constraints.get("max_memory", 0.5)
        if mem > 0.7:
            pressure += 0.2
        elif mem > 0.5:
            pressure += 0.1

        # Low concurrency limit -> higher pressure
        conc = constraints.get("max_concurrency", 4)
        if conc <= 1:
            pressure += 0.2
        elif conc <= 4:
            pressure += 0.1

        # Sudo requirement -> higher pressure
        if constraints.get("requires_sudo", False):
            pressure += 0.15

        return min(0.5, pressure)

    def evaluate_feasibility(self, tags: List[StrategyTag]) -> Tuple[bool, List[str]]:
        """
        Evaluate if a set of strategy tags can be executed within current budgets.
        Returns (feasible, list_of_violations).
        """
        violations = []
        layer_demands: Dict[LayerSystemId, int] = {}

        for tag in tags:
            layer = tag.layer_affinity
            budget = self._layer_budgets.get(layer)

            if not budget:
                violations.append(f"Unknown layer: {layer.value}")
                continue

            layer_demands[layer] = layer_demands.get(layer, 0) + 1

            # Check concurrency
            if layer_demands[layer] > budget.available_slots:
                violations.append(
                    f"Layer {layer.value} concurrency exceeded: "
                    f"{layer_demands[layer]} demanded, {budget.available_slots} available"
                )

            # Check memory
            if budget.memory_pressure + tag.memory_budget > 1.0:
                violations.append(
                    f"Layer {layer.value} memory pressure would exceed 1.0: "
                    f"{budget.memory_pressure:.2f} + {tag.memory_budget:.2f}"
                )

            # Check latency: operation's latency budget must be within layer's per-operation budget
            if tag.latency_budget_ms > budget.latency_headroom_ms:
                violations.append(
                    f"Layer {layer.value} latency budget insufficient: "
                    f"operation needs {tag.latency_budget_ms:.1f}ms, layer allows {budget.latency_headroom_ms:.1f}ms"
                )

            # Sudo check
            if tag.requires_sudo:
                # In automated context, sudo is a constraint violation
                violations.append(f"Operation requires sudo (not permitted in automated context): {tag.primitive_id}")

        return len(violations) == 0, violations

    def reserve_resources(self, tags: List[StrategyTag]) -> None:
        """Reserve layer resources for planned operations."""
        for tag in tags:
            budget = self._layer_budgets.get(tag.layer_affinity)
            if budget:
                budget.active_operations += 1
                budget.available_slots -= 1
                budget.memory_pressure += tag.memory_budget
                budget.utilization_ratio = budget.active_operations / budget.max_concurrency

    def release_resources(self, tags: List[StrategyTag]) -> None:
        """Release layer resources after operations complete."""
        for tag in tags:
            budget = self._layer_budgets.get(tag.layer_affinity)
            if budget:
                budget.active_operations = max(0, budget.active_operations - 1)
                budget.available_slots = budget.max_concurrency - budget.active_operations
                budget.memory_pressure = max(0.0, budget.memory_pressure - tag.memory_budget)
                budget.utilization_ratio = budget.active_operations / budget.max_concurrency


# ==============================================================================
# 4. DIAGNOSTIC ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    print("=== Krystal Bash Strategy Mapper Diagnostic ===")
    assert VITAL_MAX_HP == 6

    from src.bash_semantic_analyzer import BashSemanticAnalyzer

    analyzer = BashSemanticAnalyzer()
    mapper = BashStrategyMapper()

    test_cmd = "cat /etc/passwd | grep root | sed -i 's/foo/bar/g' config.txt && apt-get update"
    print(f"Analyzing: {test_cmd}")

    ast = analyzer.parse(test_cmd)
    primitives = analyzer.decompose(ast)
    tags = mapper.map(primitives)

    for tag in tags:
        print(f"  [{tag.op_type.value}] {tag.primitive_id} -> {tag.layer_affinity.value} / {tag.strategy_tier}")
        print(f"    Risk: {tag.risk_score:.2f}, Concurrency: {tag.concurrency_limit}, Mem: {tag.memory_budget:.2f}, Latency: {tag.latency_budget_ms:.0f}ms")
        print(f"    Rollback: {tag.rollback_plan[:80]}...")

    feasible, violations = mapper.evaluate_feasibility(tags)
    print(f"\nFeasible: {feasible}")
    if violations:
        for v in violations:
            print(f"  VIOLATION: {v}")

    print("\n✓ BashStrategyMapper operational with VITAL_MAX_HP == 6 invariant.")
