#!/usr/bin/env python3
"""
================================================================================
TESTS: BASH NEUROSYMBOLIC PIPELINE
================================================================================
Module: tests/test_bash_neurosymbolic_pipeline.py
Tests for: bash_semantic_analyzer, bash_strategy_mapper,
           bash_pipeline_orchestrator, bash_receipt_serializer
Constitutional Invariant: VITAL_MAX_HP == 6
================================================================================
"""

from __future__ import annotations

import json
import time
import tempfile
from pathlib import Path

import pytest

from krystal_kernel.constants import ContractViolation
from src.bash_semantic_analyzer import (
    BashSemanticAnalyzer,
    BashOpType,
    BashAST,
)
from src.bash_strategy_mapper import (
    BashStrategyMapper,
    StrategyTag,
    LayerBudgetStatus,
)
from src.bash_pipeline_orchestrator import (
    BashPipelineOrchestrator,
    BashAnalysisReceipt,
    ExecutionResult,
    PipelineResult,
    SandboxExecutor,
)
from src.bash_receipt_serializer import (
    JsonlReceiptSerializer,
    MarkdownDocGenerator,
    SkillTemplateGenerator,
    BashReceiptSerializer,
)


class TestBashSemanticAnalyzer:
    """Tests for BashSemanticAnalyzer."""

    @pytest.fixture
    def analyzer(self) -> BashSemanticAnalyzer:
        return BashSemanticAnalyzer()

    def test_parse_simple_command(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test parsing a simple command."""
        ast = analyzer.parse("cat /etc/passwd")
        assert isinstance(ast, BashAST)
        assert len(ast.root_nodes) > 0
        assert ast.source_text == "cat /etc/passwd"

    def test_parse_pipeline(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test parsing a piped command."""
        ast = analyzer.parse("cat file.txt | grep pattern")
        assert len(ast.root_nodes) > 0
        # Should have at least command and pipe nodes
        all_nodes = ast.all_nodes()
        assert any(n.kind == "command" for n in all_nodes)
        assert any(n.kind == "pipe" for n in all_nodes)

    def test_parse_redirection(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test parsing redirection."""
        ast = analyzer.parse("echo hello > output.txt")
        all_nodes = ast.all_nodes()
        assert any(n.kind == "redirect" for n in all_nodes)

    def test_parse_control_flow(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test parsing control flow constructs."""
        ast = analyzer.parse("for i in {1..5}; do echo $i; done")
        all_nodes = ast.all_nodes()
        assert any(n.kind in ("for", "while", "until") for n in all_nodes)

    def test_empty_command_raises(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test that empty command raises ContractViolation."""
        with pytest.raises(ContractViolation, match="Empty bash command"):
            analyzer.parse("")

    def test_decompose_file_read(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test decomposition of file read command."""
        ast = analyzer.parse("cat /etc/passwd")
        primitives = analyzer.decompose(ast)
        assert len(primitives) >= 1
        prim = primitives[0]
        assert prim.op_type == BashOpType.FILE_READ
        assert prim.layer_affinity.value == "L3_COGNITIVE_CADENCE"
        assert prim.strategy_tier == "READ_ONLY"
        assert prim.confidence > 0.5

    def test_decompose_file_write(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test decomposition of file write command."""
        ast = analyzer.parse("echo hello > output.txt")
        primitives = analyzer.decompose(ast)
        # Should have at least one FILE_WRITE primitive (from redirect or echo)
        write_prims = [p for p in primitives if p.op_type == BashOpType.FILE_WRITE]
        assert len(write_prims) >= 1

    def test_decompose_sed_inplace(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test sed -i is classified as FILE_WRITE."""
        ast = analyzer.parse("sed -i 's/foo/bar/g' config.txt")
        primitives = analyzer.decompose(ast)
        write_prims = [p for p in primitives if p.op_type == BashOpType.FILE_WRITE]
        assert len(write_prims) >= 1

    def test_decompose_package_install(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test apt-get install is classified as PACKAGE."""
        ast = analyzer.parse("apt-get update && apt-get install -y vim")
        primitives = analyzer.decompose(ast)
        pkg_prims = [p for p in primitives if p.op_type == BashOpType.PACKAGE]
        assert len(pkg_prims) >= 1
        for p in pkg_prims:
            assert p.layer_affinity.value == "L5_CONSTITUTIONAL_GATE"
            assert p.strategy_tier == "PRIVILEGED"
            # requires_sudo is on StrategyTag, not SemanticPrimitive

    def test_decompose_network(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test curl is classified as NETWORK."""
        ast = analyzer.parse("curl https://api.example.com")
        primitives = analyzer.decompose(ast)
        net_prims = [p for p in primitives if p.op_type == BashOpType.NETWORK]
        assert len(net_prims) >= 1
        for p in net_prims:
            assert p.layer_affinity.value == "L7_BACKPRESSURE_CONTROLLER"
            assert p.strategy_tier == "MUTATING_SYSTEM"

    def test_decompose_control_flow(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test for loop is classified as CONTROL_FLOW."""
        ast = analyzer.parse("for i in {1..10}; do echo $i; done")
        primitives = analyzer.decompose(ast)
        flow_prims = [p for p in primitives if p.op_type == BashOpType.CONTROL_FLOW]
        assert len(flow_prims) >= 1
        for p in flow_prims:
            assert p.layer_affinity.value == "L3_COGNITIVE_CADENCE"
            assert p.strategy_tier == "LONG_RUNNING"

    def test_decompose_variable(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test export is classified as VARIABLE."""
        ast = analyzer.parse("export PATH=/usr/local/bin:$PATH")
        primitives = analyzer.decompose(ast)
        var_prims = [p for p in primitives if p.op_type == BashOpType.VARIABLE]
        assert len(var_prims) >= 1
        for p in var_prims:
            assert p.layer_affinity.value == "L3_COGNITIVE_CADENCE"
            assert p.strategy_tier == "READ_ONLY"

    def test_confidence_scoring(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test confidence scores are reasonable."""
        ast = analyzer.parse("cat /etc/passwd")
        primitives = analyzer.decompose(ast)
        for p in primitives:
            assert 0.0 <= p.confidence <= 1.0
            # Known commands should have high confidence
            if p.op_type != BashOpType.UNKNOWN:
                assert p.confidence > 0.3

    def test_risk_scores(self, analyzer: BashSemanticAnalyzer) -> None:
        """Test risk scores are in valid range."""
        ast = analyzer.parse("cat /etc/passwd | sed -i 's/x/y/g' file.txt && apt-get install vim")
        primitives = analyzer.decompose(ast)
        for p in primitives:
            assert 0.0 <= p.risk_score <= 1.0


class TestBashStrategyMapper:
    """Tests for BashStrategyMapper."""

    @pytest.fixture
    def mapper(self) -> BashStrategyMapper:
        return BashStrategyMapper()

    @pytest.fixture
    def analyzer(self) -> BashSemanticAnalyzer:
        return BashSemanticAnalyzer()

    def test_map_primitives(self, mapper: BashStrategyMapper, analyzer: BashSemanticAnalyzer) -> None:
        """Test mapping primitives to strategy tags."""
        ast = analyzer.parse("cat file.txt | grep pattern")
        primitives = analyzer.decompose(ast)
        tags = mapper.map(primitives)
        assert len(tags) == len(primitives)
        for tag in tags:
            assert isinstance(tag, StrategyTag)
            assert tag.primitive_id in [p.primitive_id for p in primitives]

    def test_strategy_tag_fields(self, mapper: BashStrategyMapper, analyzer: BashSemanticAnalyzer) -> None:
        """Test strategy tag has all required fields."""
        ast = analyzer.parse("cat /etc/passwd")
        primitives = analyzer.decompose(ast)
        tags = mapper.map(primitives)
        tag = tags[0]
        assert tag.layer_affinity is not None
        assert tag.strategy_tier in ("READ_ONLY", "MUTATING_LOCAL", "MUTATING_SYSTEM", "PRIVILEGED", "LONG_RUNNING")
        assert 0.0 <= tag.risk_score <= 1.0
        assert tag.concurrency_limit > 0
        assert tag.latency_budget_ms > 0
        assert 0.0 <= tag.memory_budget <= 1.0
        assert isinstance(tag.requires_sudo, bool)
        assert tag.rollback_plan

    def test_evaluate_feasibility(self, mapper: BashStrategyMapper, analyzer: BashSemanticAnalyzer) -> None:
        """Test feasibility evaluation."""
        ast = analyzer.parse("cat /etc/passwd")
        primitives = analyzer.decompose(ast)
        tags = mapper.map(primitives)
        feasible, violations = mapper.evaluate_feasibility(tags)
        assert feasible is True
        assert violations == []

    def test_feasibility_concurrency_limit(self, mapper: BashStrategyMapper, analyzer: BashSemanticAnalyzer) -> None:
        """Test feasibility detects concurrency limit."""
        # Create many tags for same layer to exceed concurrency
        ast = analyzer.parse("cat /etc/passwd")
        primitives = analyzer.decompose(ast)
        tags = mapper.map(primitives)

        # Duplicate tags to exceed L1 concurrency (256)
        many_tags = tags * 300
        feasible, violations = mapper.evaluate_feasibility(many_tags)
        assert feasible is False
        assert any("concurrency exceeded" in v for v in violations)

    def test_feasibility_sudo_rejection(self, mapper: BashStrategyMapper, analyzer: BashSemanticAnalyzer) -> None:
        """Test feasibility rejects sudo in automated context."""
        ast = analyzer.parse("apt-get install vim")
        primitives = analyzer.decompose(ast)
        tags = mapper.map(primitives)
        feasible, violations = mapper.evaluate_feasibility(tags)
        assert feasible is False
        assert any("requires sudo" in v for v in violations)

    def test_reserve_release_resources(self, mapper: BashStrategyMapper, analyzer: BashSemanticAnalyzer) -> None:
        """Test resource reservation and release."""
        ast = analyzer.parse("cat /etc/passwd")
        primitives = analyzer.decompose(ast)
        tags = mapper.map(primitives)

        initial_active = mapper._layer_budgets[tags[0].layer_affinity].active_operations
        mapper.reserve_resources(tags)
        assert mapper._layer_budgets[tags[0].layer_affinity].active_operations == initial_active + 1

        mapper.release_resources(tags)
        assert mapper._layer_budgets[tags[0].layer_affinity].active_operations == initial_active

    def test_layer_budget_status(self, mapper: BashStrategyMapper) -> None:
        """Test LayerBudgetStatus can_accommodate."""
        from krystal_kernel.sovereign_bot_scale_dimensioner import LayerSystemId

        budget = LayerBudgetStatus(
            layer_id=LayerSystemId.L1_CHRONO_UMA,
            max_concurrency=10,
            active_operations=2,
            available_slots=8,
            memory_pressure=0.3,
            latency_headroom_ms=100.0,
            utilization_ratio=0.2,
        )

        # Create a mock tag
        tag = StrategyTag(
            primitive_id="test",
            op_type=BashOpType.FILE_READ,
            layer_affinity=LayerSystemId.L1_CHRONO_UMA,
            strategy_tier="READ_ONLY",
            constraint_bounds={"max_memory": 0.5, "max_latency_ms": 100},
            rollback_plan="test",
            risk_score=0.1,
            concurrency_limit=10,
            latency_budget_ms=50.0,
            memory_budget=0.2,
            requires_sudo=False,
        )

        assert budget.can_accommodate(tag) is True

        # Test memory pressure exceed
        budget.memory_pressure = 0.9
        assert budget.can_accommodate(tag) is False


class TestBashPipelineOrchestrator:
    """Tests for BashPipelineOrchestrator."""

    @pytest.fixture
    def orchestrator(self) -> BashPipelineOrchestrator:
        return BashPipelineOrchestrator(dry_run=True)

    def test_analyze_phase(self, orchestrator: BashPipelineOrchestrator) -> None:
        """Test Phase 1: static analysis."""
        receipt = orchestrator.analyze("cat /etc/passwd | grep root")
        assert isinstance(receipt, BashAnalysisReceipt)
        assert receipt.receipt_id.startswith("BASH-ANALYSIS-")
        assert len(receipt.primitives) >= 1
        assert len(receipt.tags) == len(receipt.primitives)
        assert 0.0 <= receipt.overall_risk_score <= 1.0
        assert isinstance(receipt.feasibility, bool)

    def test_analyze_infeasible(self, orchestrator: BashPipelineOrchestrator) -> None:
        """Test analysis of infeasible command (requires sudo)."""
        receipt = orchestrator.analyze("apt-get install vim")
        assert receipt.feasibility is False
        assert len(receipt.feasibility_violations) > 0
        assert any("sudo" in v for v in receipt.feasibility_violations)

    def test_execute_phase_dry_run(self, orchestrator: BashPipelineOrchestrator) -> None:
        """Test Phase 2: dry-run execution."""
        receipt = orchestrator.analyze("cat /etc/passwd | grep root")
        result = orchestrator.execute(receipt)
        assert isinstance(result, PipelineResult)
        assert result.analysis_receipt == receipt
        assert len(result.execution_results) == len(receipt.primitives)
        assert isinstance(result.overall_success, bool)
        assert result.total_duration_ms >= 0

    def test_full_pipeline(self, orchestrator: BashPipelineOrchestrator) -> None:
        """Test full two-phase pipeline."""
        result = orchestrator.run_full_pipeline("cat /etc/passwd | grep root")
        assert isinstance(result, PipelineResult)
        assert result.overall_success is True

    def test_full_pipeline_infeasible_skips_execution(self, orchestrator: BashPipelineOrchestrator) -> None:
        """Test infeasible commands skip execution."""
        result = orchestrator.run_full_pipeline("apt-get install vim")
        assert result.overall_success is False
        assert len(result.execution_results) == 0

    def test_sandbox_executor_dry_run(self) -> None:
        """Test SandboxExecutor dry-run mode."""
        from src.bash_semantic_analyzer import BashSemanticAnalyzer
        from src.bash_strategy_mapper import BashStrategyMapper

        analyzer = BashSemanticAnalyzer()
        mapper = BashStrategyMapper()
        executor = SandboxExecutor(dry_run=True)

        ast = analyzer.parse("cat /etc/passwd")
        primitives = analyzer.decompose(ast)
        tags = mapper.map(primitives)

        result = executor.execute(primitives[0], tags[0])
        assert isinstance(result, ExecutionResult)
        assert result.success is True
        assert result.rollback_executed is False
        assert result.duration_ms >= 0
        assert "[DRY-RUN]" in result.stdout


class TestBashReceiptSerializer:
    """Tests for receipt serialization."""

    @pytest.fixture
    def temp_dir(self) -> Path:
        with tempfile.TemporaryDirectory() as tmp:
            yield Path(tmp)

    @pytest.fixture
    def sample_receipt(self) -> BashAnalysisReceipt:
        from src.bash_semantic_analyzer import BashSemanticAnalyzer
        from src.bash_strategy_mapper import BashStrategyMapper

        analyzer = BashSemanticAnalyzer()
        mapper = BashStrategyMapper()

        ast = analyzer.parse("cat /etc/passwd | grep root")
        primitives = analyzer.decompose(ast)
        tags = mapper.map(primitives)

        return BashAnalysisReceipt(
            receipt_id="TEST-RECEIPT-001",
            timestamp_ns=int(time.time() * 1_000_000_000),
            source_command="cat /etc/passwd | grep root",
            primitives=primitives,
            tags=tags,
            overall_risk_score=0.25,
            feasibility=True,
            feasibility_violations=[],
        )

    @pytest.fixture
    def sample_pipeline_result(self, sample_receipt: BashAnalysisReceipt) -> PipelineResult:
        return PipelineResult(
            analysis_receipt=sample_receipt,
            execution_results=[],
            overall_success=True,
            total_duration_ms=10.5,
        )

    def test_jsonl_serializer(self, temp_dir: Path, sample_receipt: BashAnalysisReceipt) -> None:
        """Test JSONL serialization."""
        serializer = JsonlReceiptSerializer(temp_dir)
        filepath = serializer.serialize_analysis_receipt(sample_receipt)
        assert filepath.exists()
        assert filepath.suffix == ".jsonl"

        # Verify content
        with filepath.open() as f:
            data = json.loads(f.readline())
        assert data["receipt_id"] == "TEST-RECEIPT-001"
        assert data["source_command"] == "cat /etc/passwd | grep root"

    def test_markdown_generator(self, temp_dir: Path, sample_receipt: BashAnalysisReceipt) -> None:
        """Test Markdown documentation generation."""
        generator = MarkdownDocGenerator(temp_dir)
        filepath = generator.generate_analysis_doc(sample_receipt)
        assert filepath.exists()
        assert filepath.suffix == ".md"

        content = filepath.read_text()
        assert "TEST-RECEIPT-001" in content
        assert "cat /etc/passwd" in content
        assert "Semantic Primitives" in content
        assert "Strategy Tags" in content

    def test_skill_template_generator(self, temp_dir: Path, sample_receipt: BashAnalysisReceipt) -> None:
        """Test skill template generation."""
        generator = SkillTemplateGenerator(temp_dir)
        files = generator.generate_skill_templates(sample_receipt)
        assert len(files) == len(sample_receipt.primitives)

        for f in files:
            assert f.exists()
            content = f.read_text()
            assert "SKILL_BASH_" in content
            assert "def main()" in content
            assert "argparse" in content

    def test_master_serializer(self, temp_dir: Path, sample_pipeline_result: PipelineResult) -> None:
        """Test master serializer coordinating all formats."""
        serializer = BashReceiptSerializer(reports_dir=temp_dir, skills_dir=temp_dir)
        paths = serializer.serialize_all(sample_pipeline_result, generate_skills=True)

        assert "jsonl" in paths
        assert "markdown" in paths
        assert "skills" in paths
        assert len(paths["jsonl"]) >= 1
        assert len(paths["markdown"]) >= 1
        assert len(paths["skills"]) >= 1

        # Verify all files exist
        for fmt, files in paths.items():
            for f in files:
                assert f.exists(), f"Missing file: {f}"

    def test_execution_result_serialization(self, temp_dir: Path) -> None:
        """Test ExecutionResult JSONL serialization."""
        serializer = JsonlReceiptSerializer(temp_dir)
        result = ExecutionResult(
            receipt_id="TEST-RECEIPT",
            primitive_id="prim_0000",
            success=True,
            exit_code=0,
            stdout="output",
            stderr="",
            duration_ms=5.0,
            actual_memory_delta=0.1,
            actual_latency_ms=5.0,
            rollback_executed=False,
            rollback_success=True,
            constraint_violations=[],
        )
        filepath = serializer.serialize_execution_result(result)
        assert filepath.exists()

        with filepath.open() as f:
            data = json.loads(f.readline())
        assert data["primitive_id"] == "prim_0000"
        assert data["success"] is True


class TestIntegration:
    """Integration tests for the full pipeline."""

    def test_pipeline_with_various_commands(self) -> None:
        """Test pipeline with a variety of command types."""
        orchestrator = BashPipelineOrchestrator(dry_run=True)

        test_commands = [
            "cat /etc/passwd",
            "grep pattern file.txt",
            "sed -i 's/old/new/g' config.txt",
            "for i in {1..5}; do echo $i; done",
            "export VAR=value",
            "echo hello > output.txt",
            "curl -s https://httpbin.org/get",
        ]

        for cmd in test_commands:
            result = orchestrator.run_full_pipeline(cmd)
            assert isinstance(result, PipelineResult)
            # Dry-run should always succeed for feasible commands
            receipt = result.analysis_receipt
            if receipt.feasibility:
                assert result.overall_success is True
            else:
                # Infeasible (e.g., sudo) should not execute
                assert result.overall_success is False
                assert len(result.execution_results) == 0

    def test_vital_max_hp_invariant(self) -> None:
        """Test VITAL_MAX_HP == 6 is enforced throughout."""
        from src.bash_semantic_analyzer import BashSemanticAnalyzer
        from src.bash_strategy_mapper import BashStrategyMapper
        from src.bash_pipeline_orchestrator import BashPipelineOrchestrator

        analyzer = BashSemanticAnalyzer()
        mapper = BashStrategyMapper()
        orchestrator = BashPipelineOrchestrator(dry_run=True)

        # All should have VITAL_MAX_HP == 6
        ast = analyzer.parse("cat /etc/passwd")
        primitives = analyzer.decompose(ast)
        for p in primitives:
            assert p.vital_max_hp == 6

        tags = mapper.map(primitives)
        for t in tags:
            assert t.vital_max_hp == 6

        receipt = orchestrator.analyze("cat /etc/passwd")
        assert receipt.vital_max_hp == 6

        result = orchestrator.execute(receipt)
        assert result.vital_max_hp == 6


if __name__ == "__main__":
    import time
    pytest.main([__file__, "-v"])
