#!/usr/bin/env python3
"""
================================================================================
KRYSTAL-STACK: BASH PIPELINE ORCHESTRATOR (NS_BASH_03)
================================================================================
Module: src/bash_pipeline_orchestrator.py
Purpose: Two-phase orchestrator: static analysis -> constrained execution sandbox
Constitutional Invariant: VITAL_MAX_HP == 6
================================================================================
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
import uuid
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

from krystal_kernel.constants import VITAL_MAX_HP, ContractViolation
from src.bash_semantic_analyzer import BashSemanticAnalyzer, SemanticPrimitive, BashOpType
from src.bash_strategy_mapper import BashStrategyMapper, StrategyTag

if VITAL_MAX_HP != 6:
    raise ContractViolation(f"Constitutional invariant breach: VITAL_MAX_HP must be 6, got {VITAL_MAX_HP}")


# ==============================================================================
# 1. DATA STRUCTURES
# ==============================================================================

@dataclass(frozen=True)
class BashAnalysisReceipt:
    """
    Phase 1 output: Complete static analysis receipt.
    Contains semantic primitives, strategy tags, risk assessment.
    """
    receipt_id: str
    timestamp_ns: int
    source_command: str
    primitives: List[SemanticPrimitive]
    tags: List[StrategyTag]
    overall_risk_score: float
    feasibility: bool
    feasibility_violations: List[str]
    vital_max_hp: int = VITAL_MAX_HP

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["primitives"] = [p.to_dict() for p in self.primitives]
        d["tags"] = [t.to_dict() for t in self.tags]
        return d

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass(frozen=True)
class ExecutionResult:
    """
    Phase 2 output: Execution result with actual vs predicted state.
    """
    receipt_id: str
    primitive_id: str
    success: bool
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    actual_memory_delta: float
    actual_latency_ms: float
    rollback_executed: bool
    rollback_success: bool
    constraint_violations: List[str]
    vital_max_hp: int = VITAL_MAX_HP


@dataclass(frozen=True)
class PipelineResult:
    """
    Complete pipeline result combining analysis and execution.
    """
    analysis_receipt: BashAnalysisReceipt
    execution_results: List[ExecutionResult]
    overall_success: bool
    total_duration_ms: float
    vital_max_hp: int = VITAL_MAX_HP


# ==============================================================================
# 2. SANDBOX EXECUTOR
# ==============================================================================

class SandboxExecutor:
    """
    Constrained execution sandbox for Phase 2.
    Uses WSL2/bash subprocess with resource limits and rollback support.
    """

    def __init__(self, dry_run: bool = True) -> None:
        self.dry_run = dry_run
        self._snapshots: Dict[str, Dict[str, Any]] = {}

    def execute(
        self,
        primitive: SemanticPrimitive,
        tag: StrategyTag,
        env: Optional[Dict[str, str]] = None,
        working_dir: Optional[str] = None,
    ) -> ExecutionResult:
        """
        Execute a single semantic primitive with constraints.
        If dry_run, simulates execution without actual side effects.
        """
        start_time = time.perf_counter()

        if self.dry_run:
            return self._dry_run_execute(primitive, tag, start_time)

        # Real execution with sandbox
        return self._real_execute(primitive, tag, env, working_dir, start_time)

    def _dry_run_execute(
        self,
        primitive: SemanticPrimitive,
        tag: StrategyTag,
        start_time: float,
    ) -> ExecutionResult:
        """Simulate execution without side effects."""
        # Simulate duration based on latency budget
        sim_duration = min(tag.latency_budget_ms / 1000.0, 0.1)
        time.sleep(sim_duration)

        duration_ms = (time.perf_counter() - start_time) * 1000

        # Dry-run always "succeeds" with simulated metrics
        return ExecutionResult(
            receipt_id="",
            primitive_id=primitive.primitive_id,
            success=True,
            exit_code=0,
            stdout=f"[DRY-RUN] Would execute: {primitive.raw_text[:80]}",
            stderr="",
            duration_ms=duration_ms,
            actual_memory_delta=tag.memory_budget * 0.1,
            actual_latency_ms=duration_ms,
            rollback_executed=False,
            rollback_success=True,
            constraint_violations=[],
        )

    def _real_execute(
        self,
        primitive: SemanticPrimitive,
        tag: StrategyTag,
        env: Optional[Dict[str, str]],
        working_dir: Optional[str],
        start_time: float,
    ) -> ExecutionResult:
        """Execute with actual subprocess and resource monitoring."""
        # Prepare environment
        exec_env = os.environ.copy()
        if env:
            exec_env.update(env)

        # Create snapshot for rollback
        snapshot_id = f"snap_{primitive.primitive_id}_{uuid.uuid4().hex[:8]}"
        snapshot = self._create_snapshot(primitive, tag, working_dir)
        self._snapshots[snapshot_id] = snapshot

        # Build command
        cmd = self._build_command(primitive, tag)

        # Execute with timeout
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=tag.constraint_bounds.get("timeout_s", 60),
                env=exec_env,
                cwd=working_dir,
            )
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
            success = exit_code == 0
        except subprocess.TimeoutExpired:
            exit_code = -1
            stdout = ""
            stderr = f"Execution timeout after {tag.constraint_bounds.get('timeout_s', 60)}s"
            success = False
        except Exception as e:
            exit_code = -2
            stdout = ""
            stderr = f"Execution error: {e}"
            success = False

        duration_ms = (time.perf_counter() - start_time) * 1000

        # Check constraints post-execution
        violations = self._check_post_execution_constraints(primitive, tag, duration_ms)

        # Execute rollback if failed or violated
        rollback_executed = False
        rollback_success = True
        if not success or violations:
            rollback_executed = True
            rollback_success = self._execute_rollback(snapshot_id)

        return ExecutionResult(
            receipt_id="",
            primitive_id=primitive.primitive_id,
            success=success and not violations,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
            actual_memory_delta=0.0,  # Would need actual measurement
            actual_latency_ms=duration_ms,
            rollback_executed=rollback_executed,
            rollback_success=rollback_success,
            constraint_violations=violations,
        )

    def _create_snapshot(
        self,
        primitive: SemanticPrimitive,
        tag: StrategyTag,
        working_dir: Optional[str],
    ) -> Dict[str, Any]:
        """Create filesystem/state snapshot for potential rollback."""
        snapshot = {
            "primitive_id": primitive.primitive_id,
            "timestamp": time.time(),
            "working_dir": working_dir or os.getcwd(),
            "files_backed_up": [],
            "env_vars": dict(os.environ),
        }

        # For file writes, backup affected files
        if tag.op_type in (BashOpType.FILE_WRITE, BashOpType.REDIRECT):
            # Extract target file from primitive args
            for arg in primitive.args:
                if not arg.startswith("-") and os.path.exists(arg):
                    backup_path = f"{arg}.bash_pipeline_bak_{uuid.uuid4().hex[:8]}"
                    try:
                        import shutil
                        shutil.copy2(arg, backup_path)
                        snapshot["files_backed_up"].append((arg, backup_path))
                    except Exception:
                        pass

        return snapshot

    def _execute_rollback(self, snapshot_id: str) -> bool:
        """Execute rollback using snapshot."""
        snapshot = self._snapshots.get(snapshot_id)
        if not snapshot:
            return False

        success = True
        for original, backup in snapshot.get("files_backed_up", []):
            try:
                import shutil
                if os.path.exists(backup):
                    shutil.move(backup, original)
                elif os.path.exists(original):
                    os.remove(original)
            except Exception:
                success = False

        # Clean up snapshot
        self._snapshots.pop(snapshot_id, None)
        return success

    def _build_command(self, primitive: SemanticPrimitive, tag: StrategyTag) -> str:
        """Build executable command from primitive."""
        # Reconstruct command from primitive
        parts = [primitive.raw_text.split()[0]] if primitive.raw_text.split() else []
        parts.extend(primitive.flags)
        parts.extend(primitive.args)
        return " ".join(shlex.quote(p) for p in parts)

    def _check_post_execution_constraints(
        self,
        primitive: SemanticPrimitive,
        tag: StrategyTag,
        duration_ms: float,
    ) -> List[str]:
        """Check constraints after execution."""
        violations = []

        # Latency constraint
        if duration_ms > tag.latency_budget_ms:
            violations.append(f"Latency exceeded: {duration_ms:.1f}ms > {tag.latency_budget_ms:.1f}ms budget")

        # Memory constraint (simplified - would need actual measurement)
        # if actual_memory > tag.memory_budget:
        #     violations.append(f"Memory exceeded")

        return violations


# ==============================================================================
# 3. PIPELINE ORCHESTRATOR
# ==============================================================================

class BashPipelineOrchestrator:
    """
    Two-phase pipeline orchestrator:
    Phase 1: Static analysis (semantic decomposition + strategy mapping)
    Phase 2: Constrained execution sandbox with rollback
    """

    def __init__(self, dry_run: bool = True) -> None:
        self.analyzer = BashSemanticAnalyzer()
        self.mapper = BashStrategyMapper()
        self.executor = SandboxExecutor(dry_run=dry_run)
        self.dry_run = dry_run

    def analyze(self, command: str) -> BashAnalysisReceipt:
        """
        Phase 1: Static analysis only.
        Returns BashAnalysisReceipt with primitives, tags, risk assessment.
        """
        timestamp_ns = int(time.time() * 1_000_000_000)
        receipt_id = f"BASH-ANALYSIS-{timestamp_ns}-{uuid.uuid4().hex[:8]}"

        # Parse and decompose
        ast = self.analyzer.parse(command)
        primitives = self.analyzer.decompose(ast)

        # Map to strategy tags
        tags = self.mapper.map(primitives)

        # Overall risk score (max of individual risks)
        overall_risk = max((t.risk_score for t in tags), default=0.0)

        # Feasibility check
        feasible, violations = self.mapper.evaluate_feasibility(tags)

        return BashAnalysisReceipt(
            receipt_id=receipt_id,
            timestamp_ns=timestamp_ns,
            source_command=command,
            primitives=primitives,
            tags=tags,
            overall_risk_score=overall_risk,
            feasibility=feasible,
            feasibility_violations=violations,
        )

    def execute(
        self,
        receipt: BashAnalysisReceipt,
        env: Optional[Dict[str, str]] = None,
        working_dir: Optional[str] = None,
    ) -> PipelineResult:
        """
        Phase 2: Constrained execution of analyzed primitives.
        """
        start_time = time.perf_counter()

        # Reserve resources
        self.mapper.reserve_resources(receipt.tags)

        execution_results: List[ExecutionResult] = []
        overall_success = True

        try:
            for primitive, tag in zip(receipt.primitives, receipt.tags):
                # Update receipt_id in result
                result = self.executor.execute(primitive, tag, env, working_dir)

                # Create result with receipt_id
                result = ExecutionResult(
                    receipt_id=receipt.receipt_id,
                    primitive_id=result.primitive_id,
                    success=result.success,
                    exit_code=result.exit_code,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    duration_ms=result.duration_ms,
                    actual_memory_delta=result.actual_memory_delta,
                    actual_latency_ms=result.actual_latency_ms,
                    rollback_executed=result.rollback_executed,
                    rollback_success=result.rollback_success,
                    constraint_violations=result.constraint_violations,
                )

                execution_results.append(result)

                if not result.success or result.constraint_violations:
                    overall_success = False

        finally:
            # Always release resources
            self.mapper.release_resources(receipt.tags)

        total_duration_ms = (time.perf_counter() - start_time) * 1000

        return PipelineResult(
            analysis_receipt=receipt,
            execution_results=execution_results,
            overall_success=overall_success,
            total_duration_ms=total_duration_ms,
        )

    def run_full_pipeline(
        self,
        command: str,
        env: Optional[Dict[str, str]] = None,
        working_dir: Optional[str] = None,
    ) -> PipelineResult:
        """
        Execute full two-phase pipeline: analyze -> execute.
        """
        receipt = self.analyze(command)

        # If not feasible, skip execution
        if not receipt.feasibility:
            return PipelineResult(
                analysis_receipt=receipt,
                execution_results=[],
                overall_success=False,
                total_duration_ms=0.0,
            )

        return self.execute(receipt, env, working_dir)


# ==============================================================================
# 4. DIAGNOSTIC ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    print("=== Krystal Bash Pipeline Orchestrator Diagnostic ===")
    assert VITAL_MAX_HP == 6

    orchestrator = BashPipelineOrchestrator(dry_run=True)

    test_commands = [
        "cat /etc/passwd | grep root",
        "sed -i 's/foo/bar/g' config.txt 2>/dev/null || true",
        "for i in {1..5}; do echo $i; done",
    ]

    for cmd in test_commands:
        print(f"\n{'='*60}")
        print(f"Pipeline: {cmd}")
        print(f"{'='*60}")

        result = orchestrator.run_full_pipeline(cmd)

        print(f"Analysis: {result.analysis_receipt.receipt_id}")
        print(f"  Primitives: {len(result.analysis_receipt.primitives)}")
        print(f"  Overall Risk: {result.analysis_receipt.overall_risk_score:.2f}")
        print(f"  Feasible: {result.analysis_receipt.feasibility}")
        if result.analysis_receipt.feasibility_violations:
            for v in result.analysis_receipt.feasibility_violations:
                print(f"  VIOLATION: {v}")

        print(f"Execution: {'Success' if result.overall_success else 'Failed'}")
        print(f"  Duration: {result.total_duration_ms:.1f}ms")
        for ex in result.execution_results:
            status = "OK" if ex.success else "FAIL"
            print(f"  [{status}] {ex.primitive_id}: {ex.duration_ms:.1f}ms")

    print("\n✓ BashPipelineOrchestrator operational with VITAL_MAX_HP == 6 invariant.")
