#!/usr/bin/env python3
"""
KRYSTAL-STACK // AUTOMATED HEADLESS MVP CI GATE ORCHESTRATOR
============================================================
Single-command verification gate suitable for local dev loops, `/goal`,
`/schedule`, and GitHub Actions publication checks:
  1. Zero bare `assert` scan across critical runtime & showcase Python modules.
  2. Universal presets JSON schema & invariant validation (`VITAL_MAX_HP == 6`, `UMA < 0.78`).
  3. Zero-to-Hero terminal installer `--dry-run --verify` check (`core,openvino,showcase,godot,redis,nextcloud`).
  4. Full `pytest -W error::ResourceWarning` pass on the hybrid showcase suite.

Zero bare `assert` statements inside this orchestrator.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from scripts.install_krystal_benchmark import PRESETS_FILE, run_installer

CRITICAL_PYTHON_MODULES: List[str] = [
    "scripts/install_krystal_benchmark.py",
    "scripts/run_mvp_ci_gate.py",
    "projects/last_tribe_vulkan_hybrid_showcase/showcase_engine.py",
    "projects/last_tribe_vulkan_hybrid_showcase/hub_router.py",
    "projects/last_tribe_vulkan_hybrid_showcase/action_knowledge_model.py",
    "projects/last_tribe_vulkan_hybrid_showcase/tactical_enemy_director.py",
    "projects/last_tribe_vulkan_hybrid_showcase/derived_game_pattern_io_modules.py",
    "projects/last_tribe_vulkan_hybrid_showcase/xerj_dusan_krystal_synthesis.py",
    "projects/last_tribe_vulkan_hybrid_showcase/procedural_scene_compositor.py",
    "projects/last_tribe_vulkan_hybrid_showcase/uma_zero_gc_connector.py",
    "projects/last_tribe_vulkan_hybrid_showcase/algebraic_formation_tactics.py",
    "projects/last_tribe_vulkan_hybrid_showcase/experimental_theory_aggregator.py",
    "projects/last_tribe_vulkan_hybrid_showcase/best_practices_game_engine.py",
    "projects/last_tribe_vulkan_hybrid_showcase/render_pipeline_algorithms.py",
    "projects/last_tribe_vulkan_hybrid_showcase/purposeful_artifact_forge.py",
    "projects/last_tribe_vulkan_hybrid_showcase/purposeful_scenario_synthesizer.py",
    "projects/last_tribe_vulkan_hybrid_showcase/lost_heaven_hybrid.py",
    "projects/last_tribe_vulkan_hybrid_showcase/lost_heaven_scenarios.py",
    "projects/last_tribe_vulkan_hybrid_showcase/dual_game_modes.py",
    "projects/last_tribe_vulkan_hybrid_showcase/future_scene_sensor_bridge.py",
    "projects/last_tribe_vulkan_hybrid_showcase/procedural_sector_generator.py",
    "krystal_kernel/smef_three_space.py",
    "benchmarks/smef_lost_heaven_benchmark.py",
]


def run_mvp_verification_gate(*, run_pytest: bool = True) -> Dict[str, Any]:
    bare_assert_counts: Dict[str, int] = {}
    for rel in CRITICAL_PYTHON_MODULES:
        p = REPO_ROOT / rel
        if not p.is_file():
            raise ContractViolation(f"Critical module missing: {rel}", violation_code="ERR_GATE_MISSING_FILE")
        tree = ast.parse(p.read_text(encoding="utf-8"))
        cnt = len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)])
        bare_assert_counts[rel] = cnt
        if cnt != 0:
            raise ContractViolation(f"Bare assert detected in {rel}: {cnt}", violation_code="ERR_GATE_BARE_ASSERT")

    manifest = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
    if manifest.get("constitutional_invariants", {}).get("vital_max_hp") != VITAL_MAX_HP:
        raise ContractViolation("Preset manifest VITAL_MAX_HP mismatch", violation_code="ERR_GATE_PRESET_HP")
    if float(manifest.get("constitutional_invariants", {}).get("uma_saturation_threshold", 1.0)) != UMA_SATURATION_THRESHOLD:
        raise ContractViolation("Preset manifest UMA mismatch", violation_code="ERR_GATE_PRESET_UMA")

    installer_report = run_installer(
        preset_id="PRESET_INTEL_UMA_24GB_120HZ",
        components=["core", "openvino", "showcase", "godot", "redis", "nextcloud"],
        venv_dir=REPO_ROOT / ".venv",
        dry_run=True,
        verify=True,
    )
    if not installer_report.get("verification", {}).get("verified"):
        raise ContractViolation("Installer verification failed", violation_code="ERR_GATE_INSTALLER")

    pytest_exit = 0
    if run_pytest:
        proc = subprocess.run(
            [
                sys.executable,
                "-W",
                "error::ResourceWarning",
                "-m",
                "pytest",
                "tests/test_kmttm_pvp_hybrid_community_build.py",
                "tests/test_smef_three_space_and_lost_heaven.py",
                "-q",
            ],
            cwd=str(REPO_ROOT),
            check=False,
        )
        pytest_exit = proc.returncode
        if pytest_exit != 0:
            raise ContractViolation(f"Pytest gate failed with exit code {pytest_exit}", violation_code="ERR_GATE_PYTEST")

    return {
        "status": "OK",
        "project_brand": "Krystal-Stack Path Game",
        "vital_max_hp": VITAL_MAX_HP,
        "modules_checked": len(bare_assert_counts),
        "total_bare_asserts": sum(bare_assert_counts.values()),
        "installer_verified": True,
        "pytest_exit_code": pytest_exit,
    }


def main() -> int:
    report = run_mvp_verification_gate(run_pytest=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
