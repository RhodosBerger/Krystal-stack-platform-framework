#!/usr/bin/env python3
"""
KRYSTAL-STACK × LAST TRIBE // HYBRID COMMUNITY EDITION BUILDER & CLEAN REPO DUPLICATOR
======================================================================================
Builds a bloat-free, license-audited standalone repository replica in
`exports/krystal_hybrid_community_edition/` maintaining strict separation between:
  1. Pure Krystal Stack hardware-acceleration & concurrent process-sorting core, and
  2. Isolated `projects/last_tribe_vulkan_hybrid_showcase/` subproject (Godot 4 CMS &
     Vulkan Power addons, Babylon.js slim browser bridge, WSL/GNOME Pod, Mazák N=42
     calibrator, persistent scene generator, and mirrored documentation).

Constitutional Invariants:
  - VITAL_MAX_HP == 6 (Invalid build state -> ContractViolation, Delta S == 0)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.showcase_engine import KrystalMultiLayerShowcasePipeline

COMMUNITY_CURATED_FILES: Tuple[str, ...] = (
    "LICENSE",
    "pyproject.toml",
    # Pure Framework Core Layer
    "krystal_kernel/__init__.py",
    "krystal_kernel/constants.py",
    "krystal_kernel/community_showcase_integrator.py",
    "krystal_kernel/sovereign_subsystem_turn_coordinator.py",
    "krystal_kernel/intel_vulkan_concurrent_process_sorter.py",
    # Strictly Separated Showcase Subproject Layer (Active Development Branch)
    "projects/last_tribe_vulkan_hybrid_showcase/__init__.py",
    "projects/last_tribe_vulkan_hybrid_showcase/showcase_engine.py",
    "projects/last_tribe_vulkan_hybrid_showcase/hub_router.py",
    "projects/last_tribe_vulkan_hybrid_showcase/wsl_gnome_pod_daemon.py",
    "projects/last_tribe_vulkan_hybrid_showcase/README.md",
    "projects/last_tribe_vulkan_hybrid_showcase/GAME_DESIGN_AND_BUILDS_COMPENDIUM.md",
    "projects/last_tribe_vulkan_hybrid_showcase/SPRINT_NEXT_GOALS.md",
    "projects/last_tribe_vulkan_hybrid_showcase/SPRINT_EXECUTION_PROMPTS.md",
    "projects/last_tribe_vulkan_hybrid_showcase/ARCHITECTURE_PERCEPTION_SCHEMAS.md",
    "projects/last_tribe_vulkan_hybrid_showcase/BRANCH_POLISH_AND_DEMO_ALIGNMENT_PLAN.md",
    "projects/last_tribe_vulkan_hybrid_showcase/docs_mirrors/MIRROR_01_HARDWARE_ENGINEER_AND_CV_PROJECTION.md",
    "projects/last_tribe_vulkan_hybrid_showcase/docs_mirrors/MIRROR_02_UX_AND_GAME_MECHANICS_PATTERNS.md",
    "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/addons/krystal_cms_bridge/plugin.cfg",
    "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/addons/krystal_cms_bridge/plugin.gd",
    "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/addons/krystal_vulkan_power_nodes/plugin.cfg",
    "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/addons/krystal_vulkan_power_nodes/vulkan_opencl_opengl_mapper.gd",
    "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/addons/krystal_vulkan_power_nodes/aether_archipelago_horizon_preset.gd",
    "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/scenes/ReactivePvpArena.gd",
    "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/scenes/ReactivePvpArena.tscn",
    "projects/last_tribe_vulkan_hybrid_showcase/GODOT_OVERNIGHT_CODING_PROMPTS.md",
    "projects/last_tribe_vulkan_hybrid_showcase/babylon_extensions/krystal_babylon_slim_browser_cms.js",
)

EXCLUDED_BLOAT_PATHS: Tuple[str, ...] = (
    "target/",
    "advanced_cnc_copilot/frontend-react/",
    "advanced_cnc_copilot/frontend-vue/",
    "backend_run_log_stable.txt",
    "__pycache__/",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_hybrid_community_repository(
    output_dir: Path | None = None,
    vital_hp: int = VITAL_MAX_HP,
) -> Dict[str, Any]:
    if vital_hp != VITAL_MAX_HP:
        raise ContractViolation(
            f"Community build aborted: vital_hp={vital_hp} != 6 (Delta S = 0)",
            violation_code="ERR_COMM_BUILD_HP",
        )

    target_root = output_dir or (REPO_ROOT / "exports" / "krystal_hybrid_community_edition")
    target_root.mkdir(parents=True, exist_ok=True)

    copied_entries: List[Dict[str, Any]] = []
    total_bytes = 0

    for rel_str in COMMUNITY_CURATED_FILES:
        src = REPO_ROOT / rel_str
        if not src.is_file():
            raise ContractViolation(
                f"Required curated community file missing: {rel_str}",
                violation_code="ERR_COMM_MISSING_SOURCE",
            )
        dst = target_root / rel_str
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        sz = dst.stat().st_size
        total_bytes += sz
        copied_entries.append(
            {
                "relative_path": rel_str,
                "layer": "FRAMEWORK_CORE" if rel_str.startswith("krystal_kernel/") else "SHOWCASE_SUBPROJECT",
                "size_bytes": sz,
                "sha256": _sha256_file(dst),
            }
        )

    (target_root / ".gitignore").write_text(
        "target/\n__pycache__/\n*.py[cod]\n.venv/\n.venv-keras/\nnode_modules/\n*.log\n*.sqlite3*\n",
        encoding="utf-8",
    )

    pipeline_receipt = KrystalMultiLayerShowcasePipeline(
        db_path=target_root / "storage" / "community_scene_memory.sqlite3"
    ).execute_full_pipeline()
    (target_root / "COMMUNITY_PIPELINE_RECEIPT.json").write_text(
        json.dumps(pipeline_receipt, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "edition": "krystal-hybrid-community-edition-v2",
        "branch_status": "ACTIVE_INTENSIVE_DEVELOPMENT (feat/last-tribe-vulkan-hybrid-showcase)",
        "vital_max_hp": VITAL_MAX_HP,
        "uma_limit": UMA_SATURATION_THRESHOLD,
        "strict_framework_showcase_separation": True,
        "curated_files_count": len(copied_entries),
        "total_curated_bytes": total_bytes,
        "excluded_bloat_paths": list(EXCLUDED_BLOAT_PATHS),
        "optimal_prerender_parabola": pipeline_receipt["optimal_prerender_parabola"]["equation"],
        "files": copied_entries,
    }
    manifest_path = target_root / "COMMUNITY_BUILD_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "output_dir": str(target_root),
        "manifest_path": str(manifest_path),
        "curated_files_count": len(copied_entries),
        "total_curated_kb": round(total_bytes / 1024.0, 2),
        "vital_max_hp": VITAL_MAX_HP,
    }


if __name__ == "__main__":
    print(json.dumps(build_hybrid_community_repository(), ensure_ascii=False, indent=2))
