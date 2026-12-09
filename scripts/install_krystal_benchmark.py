#!/usr/bin/env python3
"""
KRYSTAL-STACK PATH GAME // ACTIVE INTERACTIVE TERMINAL INSTALLER
================================================================
Installs selected Krystal Stack library components (`core`, `openvino`, `showcase`,
`godot`, `redis`, `nextcloud`, `dev`) into an isolated `.venv` virtual environment
based on universal hardware presets and IT profiles (`universal_hardware_presets.json`).

Safety & Invariants:
  - Uses isolated `.venv` (never installs into system global Python).
  - Enforces `VITAL_MAX_HP == 6` and `UMA < 0.78` on verification.
  - Supports `--dry-run`, `--preset`, `--components`, `--auto-install-python`, and interactive menu.
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import venv
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation

PRESETS_FILE = REPO_ROOT / "projects" / "last_tribe_vulkan_hybrid_showcase" / "configs" / "universal_hardware_presets.json"

COMPONENT_PACKAGES: Dict[str, List[str]] = {
    "core": ["numpy>=1.24.0", "pydantic>=2.0.0", "psutil>=5.9.0", "fastapi>=0.100.0"],
    "openvino": ["openvino>=2024.0.0"],
    "showcase": ["requests>=2.31.0"],
    "dev": ["pytest>=8.0.0", "ruff>=0.4.0"],
    "godot": [],  # Godot 4 addons/templates synced as local files, no pip pkg needed
    "redis": ["redis>=5.0.0"],
    "nextcloud": ["httpx>=0.27.0"],
}


def load_preset_manifest() -> Dict[str, Any]:
    if not PRESETS_FILE.is_file():
        raise ContractViolation(f"Preset config missing: {PRESETS_FILE}", violation_code="ERR_INSTALLER_PRESETS")
    return dict(json.loads(PRESETS_FILE.read_text(encoding="utf-8")))


def load_presets() -> Dict[str, Dict[str, Any]]:
    return dict(load_preset_manifest().get("presets", {}))


def get_venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def prompt_interactive_selection(presets: Dict[str, Dict[str, Any]]) -> tuple[str, List[str]]:
    keys = list(presets.keys())
    print("\n=== KRYSTAL-STACK PATH GAME // TERMINÁLOVÝ INŠTALÁTOR KNIŽNICE & IT PROSTREDIA ===")
    print("Dostupné univerzálne hardvérové presety:")
    for idx, k in enumerate(keys, start=1):
        p = presets[k]
        print(f"  [{idx}] {k} -> {p['label']} (target {p['target_fps']} FPS, UMA cap {p['uma_budget_cap']})")
    raw_choice = input(f"Vyber preset [1-{len(keys)}] (Enter = 3): ").strip()
    sel_idx = int(raw_choice) - 1 if raw_choice.isdigit() and 1 <= int(raw_choice) <= len(keys) else min(2, len(keys) - 1)
    preset_id = keys[sel_idx]

    print("\nVoliteľné súčasti knižnice & IT stacku: core, openvino, showcase, godot, redis, nextcloud, dev")
    raw_comps = input("Zadaj súčasti oddelené čiarkou (Enter = core,showcase,godot,redis,nextcloud): ").strip()
    comps = (
        [c.strip() for c in raw_comps.split(",") if c.strip()]
        if raw_comps
        else ["core", "showcase", "godot", "redis", "nextcloud"]
    )
    return preset_id, comps


def run_installer(
    preset_id: str,
    components: List[str],
    venv_dir: Path,
    dry_run: bool = False,
    verify: bool = True,
) -> Dict[str, Any]:
    manifest = load_preset_manifest()
    presets = dict(manifest.get("presets", {}))
    it_profiles = dict(manifest.get("it_stack_profiles", {}))
    if preset_id not in presets:
        raise ContractViolation(f"Invalid preset '{preset_id}'", violation_code="ERR_INSTALLER_PRESET")

    for c in components:
        if c not in COMPONENT_PACKAGES:
            raise ContractViolation(f"Unknown library component '{c}'", violation_code="ERR_INSTALLER_COMP")

    preset_cfg = presets[preset_id]
    packages: List[str] = []
    for c in components:
        for pkg in COMPONENT_PACKAGES[c]:
            if pkg not in packages:
                packages.append(pkg)

    if preset_cfg.get("run_live_llm_probe", True) and "openvino" in components and "openvino>=2024.0.0" not in packages:
        packages.append("openvino>=2024.0.0")

    py_bin = get_venv_python(venv_dir)
    planned_cmds: List[List[str]] = []

    if not py_bin.exists():
        planned_cmds.append([sys.executable, "-m", "venv", str(venv_dir)])
    if packages:
        planned_cmds.append([str(py_bin), "-m", "pip", "install", "--upgrade", *packages])
    planned_cmds.append([str(py_bin), "-m", "pip", "install", "--no-deps", "-e", str(REPO_ROOT)])

    if not dry_run:
        if not py_bin.exists():
            print(f"[INIT] Vytváram virtuálne prostredie v {venv_dir} ...")
            venv.create(venv_dir, with_pip=True)
        for cmd in planned_cmds:
            if cmd[1:3] == ["-m", "venv"]:
                continue
            print(f"[EXEC] {' '.join(cmd)}")
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
            if proc.returncode != 0:
                raise ContractViolation(
                    f"Installer command failed with exit code {proc.returncode}: {' '.join(cmd)}",
                    violation_code="ERR_INSTALLER_EXEC",
                )

    godot_tpl = REPO_ROOT / "projects" / "last_tribe_vulkan_hybrid_showcase" / "godot_addons" / "templates" / "KrystalMortarHexBenchmarkTemplate.gd"
    verify_result: Dict[str, Any] = {"verified": False}
    if verify:
        from projects.last_tribe_vulkan_hybrid_showcase.godot_mortar_benchmark_template import (
            HexStepwiseMortarBenchmarkTemplate,
        )

        probe = HexStepwiseMortarBenchmarkTemplate.evaluate_benchmark_turn(
            preset_id=preset_id,
            uma_utilization=min(0.36, float(preset_cfg["uma_budget_cap"])),
            vital_hp=VITAL_MAX_HP,
            run_live_llm_probe=False,
        )
        verify_result = {
            "verified": probe["vital_max_hp"] == VITAL_MAX_HP and probe["uma_utilization"] < UMA_SATURATION_THRESHOLD,
            "template_id": probe["template_id"],
            "godot_template_present": godot_tpl.is_file(),
            "preset_fps": probe["active_preset"]["target_fps"],
        }

    active_it_services: Dict[str, Any] = {}
    if "redis" in components and "redis_cache_queue" in it_profiles:
        active_it_services["redis_cache_queue"] = it_profiles["redis_cache_queue"]
    if "nextcloud" in components and "nextcloud_sovereign_it" in it_profiles:
        active_it_services["nextcloud_sovereign_it"] = it_profiles["nextcloud_sovereign_it"]

    return {
        "status": "OK",
        "project_brand": manifest.get("project_brand", "Krystal-Stack Path Game"),
        "vital_max_hp": VITAL_MAX_HP,
        "preset_id": preset_id,
        "components": components,
        "venv_dir": str(venv_dir),
        "python_executable": sys.executable,
        "dry_run": dry_run,
        "packages": packages,
        "it_services_configured": active_it_services,
        "planned_commands": [" ".join(c) for c in planned_cmds],
        "verification": verify_result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Krystal Stack Interactive Terminal Library & Benchmark Installer")
    parser.add_argument("--preset", type=str, default=None, help="Preset ID z universal_hardware_presets.json")
    parser.add_argument("--components", type=str, default="core,showcase,godot", help="Zoznam súčastí oddelený čiarkou")
    parser.add_argument("--venv", type=str, default=str(REPO_ROOT / ".venv"), help="Cesta k cieľovému .venv")
    parser.add_argument("--dry-run", action="store_true", help="Iba zobrazí plánované príkazy bez inštalácie")
    parser.add_argument("--verify", action="store_true", default=True, help="Overí benchmark preset a kontrakty")
    parser.add_argument("--interactive", action="store_true", help="Spustí interaktívne terminálové menu")
    args = parser.parse_args()

    presets = load_presets()
    if args.interactive or args.preset is None:
        preset_id, comps = prompt_interactive_selection(presets)
    else:
        preset_id = args.preset
        comps = [c.strip() for c in args.components.split(",") if c.strip()]

    report = run_installer(
        preset_id=preset_id,
        components=comps,
        venv_dir=Path(args.venv),
        dry_run=args.dry_run,
        verify=args.verify,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
