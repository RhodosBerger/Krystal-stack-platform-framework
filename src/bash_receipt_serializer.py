#!/usr/bin/env python3
"""
================================================================================
KRYSTAL-STACK: BASH RECEIPT SERIALIZER (NS_BASH_04)
================================================================================
Module: src/bash_receipt_serializer.py
Purpose: Serialize pipeline results to JSONL receipts, Markdown docs,
         and executable skill templates for skills_library.py
Constitutional Invariant: VITAL_MAX_HP == 6
================================================================================
"""

from __future__ import annotations

import json
import shlex
import time
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from krystal_kernel.constants import VITAL_MAX_HP, ContractViolation
from src.bash_semantic_analyzer import SemanticPrimitive
from src.bash_strategy_mapper import StrategyTag
from src.bash_pipeline_orchestrator import BashAnalysisReceipt, ExecutionResult, PipelineResult

if VITAL_MAX_HP != 6:
    raise ContractViolation(f"Constitutional invariant breach: VITAL_MAX_HP must be 6, got {VITAL_MAX_HP}")


# ==============================================================================
# 1. OUTPUT PATHS
# ==============================================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "reports"
SKILLS_DIR = REPO_ROOT / "projects" / "last_tribe_vulkan_hybrid_showcase"

# Ensure directories exist
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SKILLS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 2. JSONL RECEIPT SERIALIZER
# ==============================================================================

class JsonlReceiptSerializer:
    """
    Serializes pipeline artifacts to JSONL format for audit trail.
    Each line is a complete, self-contained JSON object.
    """

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = output_dir or REPORTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def serialize_analysis_receipt(self, receipt: BashAnalysisReceipt) -> Path:
        """Serialize BashAnalysisReceipt to JSONL file."""
        timestamp = datetime.fromtimestamp(receipt.timestamp_ns / 1_000_000_000)
        filename = f"bash_analysis_{timestamp.strftime('%Y%m%d_%H%M%S')}_{receipt.receipt_id}.jsonl"
        filepath = self.output_dir / filename

        # Write as single-line JSON
        with filepath.open("w", encoding="utf-8") as f:
            f.write(receipt.to_jsonl() + "\n")

        return filepath

    def serialize_execution_result(self, result: ExecutionResult) -> Path:
        """Serialize ExecutionResult to JSONL file."""
        timestamp = datetime.now()
        filename = f"bash_execution_{timestamp.strftime('%Y%m%d_%H%M%S')}_{result.receipt_id}_{result.primitive_id}.jsonl"
        filepath = self.output_dir / filename

        d = asdict(result)
        d["primitive_id"] = result.primitive_id  # Ensure included

        with filepath.open("w", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

        return filepath

    def serialize_pipeline_result(self, result: PipelineResult) -> Path:
        """Serialize complete PipelineResult to JSONL file."""
        timestamp = datetime.now()
        filename = f"bash_pipeline_{timestamp.strftime('%Y%m%d_%H%M%S')}_{result.analysis_receipt.receipt_id}.jsonl"
        filepath = self.output_dir / filename

        d = {
            "pipeline_receipt_id": f"PIPELINE-{int(time.time()*1000)}-{uuid.uuid4().hex[:8]}",
            "timestamp_ns": int(time.time() * 1_000_000_000),
            "analysis_receipt": result.analysis_receipt.to_dict(),
            "execution_results": [asdict(ex) for ex in result.execution_results],
            "overall_success": result.overall_success,
            "total_duration_ms": result.total_duration_ms,
            "vital_max_hp": result.vital_max_hp,
        }

        with filepath.open("w", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

        return filepath


# ==============================================================================
# 3. MARKDOWN DOCUMENTATION GENERATOR
# ==============================================================================

class MarkdownDocGenerator:
    """
    Generates human-readable Markdown documentation from pipeline results.
    """

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = output_dir or REPORTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_analysis_doc(self, receipt: BashAnalysisReceipt) -> Path:
        """Generate Markdown documentation for analysis receipt."""
        timestamp = datetime.fromtimestamp(receipt.timestamp_ns / 1_000_000_000)
        filename = f"bash_analysis_{timestamp.strftime('%Y%m%d_%H%M%S')}_{receipt.receipt_id}.md"
        filepath = self.output_dir / filename

        lines = [
            f"# Bash Command Analysis: `{receipt.receipt_id}`",
            "",
            f"**Timestamp:** {timestamp.isoformat()}",
            f"**Source Command:** `{receipt.source_command}`",
            f"**Overall Risk Score:** {receipt.overall_risk_score:.2f}",
            f"**Feasible:** {'✅ Yes' if receipt.feasibility else '❌ No'}",
            f"**VITAL_MAX_HP:** {receipt.vital_max_hp}",
            "",
            "## Feasibility Violations",
        ]

        if receipt.feasibility_violations:
            for v in receipt.feasibility_violations:
                lines.append(f"- ⚠️ {v}")
        else:
            lines.append("- None")

        lines.extend([
            "",
            "## Semantic Primitives",
            "",
            "| ID | Op Type | Layer | Tier | Risk | Confidence | Raw Text |",
            "|----|---------|-------|------|------|------------|----------|",
        ])

        for prim, tag in zip(receipt.primitives, receipt.tags):
            raw_short = prim.raw_text[:80].replace("|", "\\|")
            lines.append(
                f"| {prim.primitive_id} | {prim.op_type.value} | "
                f"{tag.layer_affinity.value} | {tag.strategy_tier} | "
                f"{tag.risk_score:.2f} | {prim.confidence:.2f} | {raw_short} |"
            )

        lines.extend([
            "",
            "## Strategy Tags",
            "",
            "| Primitive | Layer | Tier | Concurrency | Memory | Latency (ms) | Sudo | Rollback Plan |",
            "|-----------|-------|------|-------------|--------|--------------|------|---------------|",
        ])

        for tag in receipt.tags:
            rollback_short = tag.rollback_plan[:60].replace("|", "\\|")
            lines.append(
                f"| {tag.primitive_id} | {tag.layer_affinity.value} | "
                f"{tag.strategy_tier} | {tag.concurrency_limit} | "
                f"{tag.memory_budget:.2f} | {tag.latency_budget_ms:.0f} | "
                f"{'Yes' if tag.requires_sudo else 'No'} | {rollback_short} |"
            )

        # Add constraint bounds table
        lines.extend([
            "",
            "## Constraint Bounds per Primitive",
            "",
            "| Primitive | Max Memory | Max Latency (ms) | Max Concurrency | Requires Sudo | Timeout (s) |",
            "|-----------|------------|------------------|-----------------|---------------|-------------|",
        ])

        for tag in receipt.tags:
            cb = tag.constraint_bounds
            lines.append(
                f"| {tag.primitive_id} | {cb.get('max_memory', 'N/A')} | "
                f"{cb.get('max_latency_ms', 'N/A')} | {cb.get('max_concurrency', 'N/A')} | "
                f"{'Yes' if cb.get('requires_sudo', False) else 'No'} | {cb.get('timeout_s', 'N/A')} |"
            )

        content = "\n".join(lines)

        with filepath.open("w", encoding="utf-8") as f:
            f.write(content)

        return filepath

    def generate_execution_doc(self, result: PipelineResult) -> Path:
        """Generate Markdown documentation for execution results."""
        timestamp = datetime.now()
        filename = f"bash_execution_{timestamp.strftime('%Y%m%d_%H%M%S')}_{result.analysis_receipt.receipt_id}.md"
        filepath = self.output_dir / filename

        lines = [
            f"# Bash Execution Results: `{result.analysis_receipt.receipt_id}`",
            "",
            f"**Pipeline Success:** {'✅ Yes' if result.overall_success else '❌ No'}",
            f"**Total Duration:** {result.total_duration_ms:.1f}ms",
            f"**VITAL_MAX_HP:** {result.vital_max_hp}",
            "",
            "## Execution Results",
            "",
            "| Primitive | Success | Exit Code | Duration (ms) | Rollback | Rollback OK | Violations |",
            "|-----------|---------|-----------|---------------|----------|-------------|------------|",
        ]

        for ex in result.execution_results:
            violations_str = "; ".join(ex.constraint_violations) if ex.constraint_violations else "None"
            lines.append(
                f"| {ex.primitive_id} | {'✅' if ex.success else '❌'} | "
                f"{ex.exit_code} | {ex.duration_ms:.1f} | "
                f"{'Yes' if ex.rollback_executed else 'No'} | "
                f"{'✅' if ex.rollback_success else 'N/A'} | {violations_str} |"
            )

        content = "\n".join(lines)

        with filepath.open("w", encoding="utf-8") as f:
            f.write(content)

        return filepath


# ==============================================================================
# 4. SKILL TEMPLATE GENERATOR
# ==============================================================================

class SkillTemplateGenerator:
    """
    Generates executable skill templates for skills_library.py
    from analyzed bash primitives.
    """

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = output_dir or SKILLS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_skill_templates(self, receipt: BashAnalysisReceipt) -> List[Path]:
        """Generate skill template Python code for each primitive."""
        generated_files: List[Path] = []

        for prim, tag in zip(receipt.primitives, receipt.tags):
            skill_id = f"SKILL_BASH_{prim.op_type.value}_{prim.primitive_id.upper()}"
            filepath = self.output_dir / f"skill_{skill_id.lower()}.py"

            # Build skill template
            template = self._build_skill_template(skill_id, prim, tag)

            with filepath.open("w", encoding="utf-8") as f:
                f.write(template)

            generated_files.append(filepath)

        return generated_files

    def _build_skill_template(
        self,
        skill_id: str,
        prim: SemanticPrimitive,
        tag: StrategyTag,
    ) -> str:
        """Build a complete skill template file."""
        safe_cmd = prim.raw_text.replace("{", "{{").replace("}", "}}")
        now_iso = datetime.now().isoformat()

        # Build parameter list
        param_lines = []
        for i, arg in enumerate(prim.args):
            if not arg.startswith("-"):
                param_name = f"arg_{i}"
                param_lines.append(f'    ("{param_name}", "str", "{arg}", "Argument {i}"),')

        # Build cmd_parts
        cmd_parts_list = [f'args.arg_{i}' for i in range(len(prim.args)) if not prim.args[i].startswith("-")]
        cmd_parts_str = ", ".join(cmd_parts_list)

        # Build template as a single string
        template = f'''#!/usr/bin/env python3
# Auto-generated skill template: {skill_id}
# Source primitive: {prim.primitive_id} ({prim.op_type.value})
# Generated: {now_iso}

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys

from krystal_kernel.constants import VITAL_MAX_HP, ContractViolation

if VITAL_MAX_HP != 6:
    raise ContractViolation(f"Constitutional invariant breach: VITAL_MAX_HP must be 6, got {{VITAL_MAX_HP}}")

SKILL_ID = "{skill_id}"
SKILL_TITLE_SK = "Bash: {prim.op_type.value} - {prim.raw_text[:50]}"
SKILL_TITLE_EN = "Bash: {prim.op_type.value} - {prim.raw_text[:50]}"
SKILL_CATEGORY = "bash_automation"
SKILL_KEYWORDS = ("bash", "{prim.op_type.value.lower()}", "automation")
SKILL_IS_READ_ONLY = {str(tag.strategy_tier == 'READ_ONLY').lower()}
SKILL_UI_PANEL_TARGET = "Z4_AUDIT_PREVIEW"
SKILL_PURPOSE_ID = "PURPOSE_AUTOMATION"
SKILL_PARAMS = (
{chr(10).join(param_lines)}
)

SKILL_POWERSHELL_TEMPLATE = "{self._escape_for_template(safe_cmd)}"
SKILL_BASH_TEMPLATE = "{self._escape_for_template(safe_cmd)}"
SKILL_PYTHON_TEMPLATE = \"\"\"
import subprocess
import shlex
cmd = {shlex.quote(safe_cmd)}
result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
print(result.stdout)
if result.stderr:
    print(result.stderr, file=sys.stderr)
sys.exit(result.returncode)
\"\"\"

SKILL_DESCRIPTION_SK = "{prim.op_type.value}: {prim.raw_text[:80]}"

def main():
    parser = argparse.ArgumentParser(description=SKILL_DESCRIPTION_SK)
    parser.add_argument('--dry-run', action='store_true', help='Simulate without execution')
'''

        # Add parameter arguments
        for i, arg in enumerate(prim.args):
            if not arg.startswith("-"):
                param_name = f"arg_{i}"
                template += f'    parser.add_argument("--{param_name}", default="{arg}", help="Argument {i}")\n'

        template += f'''
    args = parser.parse_args()

    # Build command with provided arguments
    cmd_parts = [{cmd_parts_str}]
    cmd = ' '.join(shlex.quote(p) for p in cmd_parts)

    if args.dry_run:
        print(f'[DRY-RUN] Would execute: {{cmd}}')
        return 0

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, file=sys.stderr, end='')
    return result.returncode

if __name__ == '__main__':
    sys.exit(main())
'''

        return template

    def _escape_for_template(self, text: str) -> str:
        """Escape text for use in template strings."""
        return text.replace('"', '\\"').replace("{", "{{").replace("}", "}}")


# ==============================================================================
# 5. MASTER SERIALIZER (CONVENIENCE)
# ==============================================================================

class BashReceiptSerializer:
    """
    Master serializer coordinating JSONL, Markdown, and Skill generation.
    """

    def __init__(
        self,
        reports_dir: Optional[Path] = None,
        skills_dir: Optional[Path] = None,
    ) -> None:
        self.jsonl = JsonlReceiptSerializer(reports_dir)
        self.markdown = MarkdownDocGenerator(reports_dir)
        self.skills = SkillTemplateGenerator(skills_dir)

    def serialize_all(
        self,
        result: PipelineResult,
        generate_skills: bool = True,
    ) -> Dict[str, List[Path]]:
        """
        Serialize complete pipeline result to all formats.
        Returns dict with paths for each format.
        """
        paths = {
            "jsonl": [],
            "markdown": [],
            "skills": [],
        }

        # JSONL
        paths["jsonl"].append(self.jsonl.serialize_analysis_receipt(result.analysis_receipt))
        for ex in result.execution_results:
            paths["jsonl"].append(self.jsonl.serialize_execution_result(ex))
        paths["jsonl"].append(self.jsonl.serialize_pipeline_result(result))

        # Markdown
        paths["markdown"].append(self.markdown.generate_analysis_doc(result.analysis_receipt))
        if result.execution_results:
            paths["markdown"].append(self.markdown.generate_execution_doc(result))

        # Skills
        if generate_skills:
            paths["skills"] = self.skills.generate_skill_templates(result.analysis_receipt)

        return paths


# ==============================================================================
# 6. DIAGNOSTIC ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    print("=== Krystal Bash Receipt Serializer Diagnostic ===")
    assert VITAL_MAX_HP == 6

    from src.bash_pipeline_orchestrator import BashPipelineOrchestrator

    orchestrator = BashPipelineOrchestrator(dry_run=True)
    serializer = BashReceiptSerializer()

    test_cmd = "cat /etc/passwd | grep root | sed -i 's/foo/bar/g' config.txt 2>/dev/null || true"
    print(f"Testing serialization for: {test_cmd}")

    result = orchestrator.run_full_pipeline(test_cmd)
    paths = serializer.serialize_all(result, generate_skills=True)

    print("\nGenerated files:")
    for fmt, files in paths.items():
        print(f"  {fmt.upper()}: {len(files)} files")
        for f in files[:3]:  # Show first 3
            print(f"    {f}")
        if len(files) > 3:
            print(f"    ... and {len(files) - 3} more")

    print("\n✓ BashReceiptSerializer operational with VITAL_MAX_HP == 6 invariant.")
