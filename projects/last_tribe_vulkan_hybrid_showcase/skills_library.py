#!/usr/bin/env python3
"""
KRYSTAL STACK // UNIFIED EXECUTABLE SKILLS LIBRARY (`skills_library.py`)
=========================================================================
Catalogs both:
  1. Verified Disk Agent Skills (`.agents/skills/*/SKILL.md`).
  2. Parameterized Executable Terminal & UI Skills (`EXECUTABLE_SKILL_LIBRARY`)
     with strict schema bounds, safety classification (`is_read_only`),
     PowerShell / WSL Bash / Python rendering, and Constitutional Invariants.

Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78, TEMP <= 75.0 C
  - Zero bare `assert` statements (`ContractViolation` -> `Delta S == 0`).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import (
    list_workspace_skill_inventory,
)

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.\-/: >+,=]+$")


@dataclass(frozen=True)
class SkillParamSpec:
    name: str
    param_type: str  # int, float, str
    default: Any
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    choices: Optional[Tuple[str, ...]] = None
    description_sk: str = ""


@dataclass(frozen=True)
class ExecutableSkillSpec:
    skill_id: str
    title_sk: str
    title_en: str
    category: str
    keywords: Tuple[str, ...]
    is_read_only: bool
    ui_panel_target: str
    purpose_id: str
    params: Tuple[SkillParamSpec, ...]
    powershell_template: str
    bash_template: str
    python_template: str
    description_sk: str


EXECUTABLE_SKILL_LIBRARY: Dict[str, ExecutableSkillSpec] = {
    "SKILL_PYTEST_VERIFIER": ExecutableSkillSpec(
        skill_id="SKILL_PYTEST_VERIFIER",
        title_sk="Overenie Showcase Testov (Pytest Suite)",
        title_en="Showcase Pytest Verification Runner",
        category="testing_verification",
        keywords=("pytest", "test", "over", "verif", "check", "skuska"),
        is_read_only=True,
        ui_panel_target="Z4_AUDIT_PREVIEW",
        purpose_id="PURPOSE_DISTRIBUTION_GATE",
        params=(
            SkillParamSpec("test_target", "str", "tests/test_platform_peak_assets.py", description_sk="Cesta k test súboru"),
            SkillParamSpec("keyword_filter", "str", "", description_sk="Voliteľný -k filter testov"),
        ),
        powershell_template="$env:PYTHONIOENCODING='utf-8'; .\\.venv\\Scripts\\python.exe -m pytest {test_target} -v{k_flag_ps}",
        bash_template="PYTHONIOENCODING=utf-8 .venv/bin/python -m pytest {test_target} -v{k_flag_sh}",
        python_template="import pytest; raise SystemExit(pytest.main(['{test_target}', '-v']))",
        description_sk="Spustí deterministickú pytest verifikáciu bez mutácie kódu.",
    ),
    "SKILL_INFINITE_UI_STREAM": ExecutableSkillSpec(
        skill_id="SKILL_INFINITE_UI_STREAM",
        title_sk="Generátor Nekonečnej UI Geometrie & Loopov",
        title_en="Infinite UI Geometry & Loop Streamer",
        category="ui_geometry",
        keywords=("ui", "layout", "bento", "hex", "loop", "affiliate", "game", "geometr", "rozhranie"),
        is_read_only=True,
        ui_panel_target="Z3_CENTER_STAGE",
        purpose_id="PURPOSE_LOGISTICS_DISPATCH",
        params=(
            SkillParamSpec(
                "loop_id",
                "str",
                "LOOP_GOLDEN_BENTO_GRID",
                choices=(
                    "LOOP_GOLDEN_BENTO_GRID",
                    "LOOP_HEX_RADIAL_DOCK",
                    "LOOP_SPLIT_AFFILIATE_FUNNEL",
                    "LOOP_ISOMETRIC_BIOME_TILES",
                    "LOOP_5ZONE_HUD_CANVAS",
                ),
                description_sk="Vybraný geometrický loop vzor",
            ),
            SkillParamSpec(
                "content_library_id",
                "str",
                "auto",
                choices=(
                    "auto",
                    "all",
                    "affiliate_funnel_lib",
                    "game_biome_combat_lib",
                    "hardware_telemetry_ui_lib",
                    "robotics_mlops_edge_lib",
                    "editorial_community_kit_lib",
                ),
                description_sk="Doménová knižnica obsahu",
            ),
            SkillParamSpec("batch_size", "int", 6, min_val=1, max_val=24, description_sk="Počet generovaných uzlov"),
            SkillParamSpec("uma_utilization", "float", 0.44, min_val=0.05, max_val=0.77, description_sk="Cieľové UMA využitie (< 0.78)"),
        ),
        powershell_template=(
            ".\\.venv\\Scripts\\python.exe -c \"import json; from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine "
            "import autocomplete_ui_stream; print(json.dumps(autocomplete_ui_stream(loop_id='{loop_id}', "
            "content_library_id='{content_library_id}', batch_size={batch_size}, uma_utilization={uma_utilization})['geometry_audit'], indent=2))\""
        ),
        bash_template=(
            "python3 -c \"import json; from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine "
            "import autocomplete_ui_stream; print(json.dumps(autocomplete_ui_stream(loop_id='{loop_id}', "
            "content_library_id='{content_library_id}', batch_size={batch_size}, uma_utilization={uma_utilization})['geometry_audit'], indent=2))\""
        ),
        python_template=(
            "from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine import autocomplete_ui_stream\n"
            "res = autocomplete_ui_stream(loop_id='{loop_id}', content_library_id='{content_library_id}', "
            "batch_size={batch_size}, uma_utilization={uma_utilization})"
        ),
        description_sk="Nakonfiguruje a vygeneruje neprekrývajúce sa UI uzly pre zvolený loop a knižnicu.",
    ),
    "SKILL_DISPLAY_ADAPT_CALIBRATOR": ExecutableSkillSpec(
        skill_id="SKILL_DISPLAY_ADAPT_CALIBRATOR",
        title_sk="Adaptácia Displeja (L0–L8) & Skill Kalibrácia",
        title_en="Display Adaptation & Skill Calibrator",
        category="display_adaptation",
        keywords=("adapt", "uma", "temp", "teplot", "fps", "skill", "vrstv", "layer", "thermal", "kalibr"),
        is_read_only=True,
        ui_panel_target="Z1_Z5_ADAPTATION",
        purpose_id="PURPOSE_THERMAL_GUARD",
        params=(
            SkillParamSpec("uma_utilization", "float", 0.44, min_val=0.05, max_val=0.77, description_sk="UMA pomer (< 0.78)"),
            SkillParamSpec("ambient_temp_c", "float", 64.0, min_val=20.0, max_val=75.0, description_sk="Teplota °C (<= 75.0)"),
            SkillParamSpec("measured_fps", "float", 58.0, min_val=10.0, max_val=240.0, description_sk="Namerané FPS"),
        ),
        powershell_template=(
            ".\\.venv\\Scripts\\python.exe -c \"import json; from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning "
            "import adapt_display_capabilities; print(json.dumps(adapt_display_capabilities(uma_utilization={uma_utilization}, "
            "ambient_temp_c={ambient_temp_c}, measured_fps={measured_fps}), indent=2))\""
        ),
        bash_template=(
            "python3 -c \"import json; from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning "
            "import adapt_display_capabilities; print(json.dumps(adapt_display_capabilities(uma_utilization={uma_utilization}, "
            "ambient_temp_c={ambient_temp_c}, measured_fps={measured_fps}), indent=2))\""
        ),
        python_template=(
            "from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import adapt_display_capabilities\n"
            "plan = adapt_display_capabilities(uma_utilization={uma_utilization}, ambient_temp_c={ambient_temp_c}, measured_fps={measured_fps})"
        ),
        description_sk="Vyhodnotí L0–L8 vrstvy a bezpečne adaptuje režim zobrazenia (State A/B, Zero-WebGL fallback).",
    ),
    "SKILL_SHORTCUT_TIMELINE_COMPILER": ExecutableSkillSpec(
        skill_id="SKILL_SHORTCUT_TIMELINE_COMPILER",
        title_sk="Kompilátor Časovej Osi Aktív (Skratky)",
        title_en="Shortcut Asset Timeline Compiler",
        category="asset_timeline",
        keywords=("timeline", "os", "skratk", "shortcut", "video", "edl", "asset", "aktiva"),
        is_read_only=True,
        ui_panel_target="Z4_TIMELINE_EDL",
        purpose_id="PURPOSE_LOGISTICS_DISPATCH",
        params=(
            SkillParamSpec("shortcut_sequence", "str", "1 -> 2 -> 3 -> 5", description_sk="Sekvencia skratiek (1-5, Q/W/E/R/T, P, H)"),
            SkillParamSpec("speed_scale", "float", 1.0, min_val=0.25, max_val=4.0, description_sk="Rýchlosť prehrávania (0.25 - 4.0)"),
        ),
        powershell_template=(
            ".\\.venv\\Scripts\\python.exe -c \"import json; from projects.last_tribe_vulkan_hybrid_showcase.asset_timeline_composer "
            "import compose_asset_timeline; print(json.dumps(compose_asset_timeline(shortcut_sequence='{shortcut_sequence}', "
            "speed_scale={speed_scale})['edl_cutlist'], indent=2))\""
        ),
        bash_template=(
            "python3 -c \"import json; from projects.last_tribe_vulkan_hybrid_showcase.asset_timeline_composer "
            "import compose_asset_timeline; print(json.dumps(compose_asset_timeline(shortcut_sequence='{shortcut_sequence}', "
            "speed_scale={speed_scale})['edl_cutlist'], indent=2))\""
        ),
        python_template=(
            "from projects.last_tribe_vulkan_hybrid_showcase.asset_timeline_composer import compose_asset_timeline\n"
            "tl = compose_asset_timeline(shortcut_sequence='{shortcut_sequence}', speed_scale={speed_scale})"
        ),
        description_sk="Skompiluje klávesovú sekvenciu skratiek do bezkolíznych časových kľúčových snímok a EDL cutlistu.",
    ),
    "SKILL_PURPOSE_ROOT_SYNTHESIZER": ExecutableSkillSpec(
        skill_id="SKILL_PURPOSE_ROOT_SYNTHESIZER",
        title_sk="Syntetizátor Koreňov Účelu (Intent -> Feature)",
        title_en="Purpose Root Feature Synthesizer",
        category="purpose_synthesis",
        keywords=("purpose", "ucel", "koren", "root", "intent", "synt", "feature", "vlastnost"),
        is_read_only=True,
        ui_panel_target="Z3_CENTER_STAGE",
        purpose_id="PURPOSE_TRANSMUTE_IPC",
        params=(
            SkillParamSpec(
                "purpose_root_id",
                "str",
                "AUTO_FROM_INTENT",
                choices=(
                    "AUTO_FROM_INTENT",
                    "BLEND_HYBRID",
                    "ROOT_CONVERSION_ENGINE",
                    "ROOT_SPATIAL_SIMULATION",
                    "ROOT_THERMAL_PRESERVATION",
                    "ROOT_SKILL_EVOLUTION",
                ),
                description_sk="Koreň účelu alebo AUTO_FROM_INTENT",
            ),
            SkillParamSpec("batch_size", "int", 4, min_val=1, max_val=12, description_sk="Veľkosť generovaného balíka"),
        ),
        powershell_template=(
            ".\\.venv\\Scripts\\python.exe -c \"import json; from projects.last_tribe_vulkan_hybrid_showcase.purpose_root_synthesizer "
            "import compose_feature_from_purpose_roots; print(json.dumps(compose_feature_from_purpose_roots("
            "purpose_root_id='{purpose_root_id}', batch_size={batch_size})['effective_plan'], indent=2))\""
        ),
        bash_template=(
            "python3 -c \"import json; from projects.last_tribe_vulkan_hybrid_showcase.purpose_root_synthesizer "
            "import compose_feature_from_purpose_roots; print(json.dumps(compose_feature_from_purpose_roots("
            "purpose_root_id='{purpose_root_id}', batch_size={batch_size})['effective_plan'], indent=2))\""
        ),
        python_template=(
            "from projects.last_tribe_vulkan_hybrid_showcase.purpose_root_synthesizer import compose_feature_from_purpose_roots\n"
            "res = compose_feature_from_purpose_roots(purpose_root_id='{purpose_root_id}', batch_size={batch_size})"
        ),
        description_sk="Zostaví kompletnú novú funkciu z koreňa účelu pod L0–L8 adaptáciou.",
    ),
    "SKILL_LOCALHOST_HUB_LAUNCH": ExecutableSkillSpec(
        skill_id="SKILL_LOCALHOST_HUB_LAUNCH",
        title_sk="Konfigurácia & Štart Localhost Hub Servera",
        title_en="Localhost Production Hub Launcher",
        category="runtime_operations",
        keywords=("server", "hub", "localhost", "port", "spust", "start", "http"),
        is_read_only=False,
        ui_panel_target="Z1_TOP_SPINE",
        purpose_id="PURPOSE_CLOCK_ACTUATION",
        params=(
            SkillParamSpec("port", "int", 8080, min_val=1024, max_val=65535, description_sk="TCP port localhost servera"),
        ),
        powershell_template="$env:PYTHONIOENCODING='utf-8'; .\\.venv\\Scripts\\python.exe krystal_web_hub\\server.py {port}",
        bash_template="PYTHONIOENCODING=utf-8 python3 krystal_web_hub/server.py {port}",
        python_template="from krystal_web_hub.server import start_server; start_server(port={port})",
        description_sk="Pripraví príkaz na spustenie Krystal Production Hubu na zadanom porte.",
    ),
}


def validate_skill_parameters(skill_id: str, raw_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate and coerce parameters strictly against SkillParamSpec bounds."""
    if skill_id not in EXECUTABLE_SKILL_LIBRARY:
        raise ContractViolation(f"Unknown skill_id='{skill_id}'", violation_code="ERR_SKILL_UNKNOWN")
    spec = EXECUTABLE_SKILL_LIBRARY[skill_id]
    incoming = raw_params or {}
    resolved: Dict[str, Any] = {}

    for p in spec.params:
        val = incoming.get(p.name, p.default)
        if p.param_type == "int":
            try:
                coerced: Any = int(val)
            except (TypeError, ValueError) as exc:
                raise ContractViolation(f"Param {p.name}={val!r} must be int", violation_code="ERR_SKILL_PARAM_TYPE") from exc
            if p.min_val is not None and coerced < p.min_val:
                raise ContractViolation(f"Param {p.name}={coerced} < {p.min_val}", violation_code="ERR_SKILL_PARAM_BOUNDS")
            if p.max_val is not None and coerced > p.max_val:
                raise ContractViolation(f"Param {p.name}={coerced} > {p.max_val}", violation_code="ERR_SKILL_PARAM_BOUNDS")
        elif p.param_type == "float":
            try:
                coerced = round(float(val), 4)
            except (TypeError, ValueError) as exc:
                raise ContractViolation(f"Param {p.name}={val!r} must be float", violation_code="ERR_SKILL_PARAM_TYPE") from exc
            if p.min_val is not None and coerced < p.min_val:
                raise ContractViolation(f"Param {p.name}={coerced} < {p.min_val}", violation_code="ERR_SKILL_PARAM_BOUNDS")
            if p.max_val is not None and coerced > p.max_val:
                raise ContractViolation(f"Param {p.name}={coerced} > {p.max_val}", violation_code="ERR_SKILL_PARAM_BOUNDS")
        else:
            coerced = str(val)
            if coerced and not _SAFE_TOKEN_RE.match(coerced):
                raise ContractViolation(
                    f"Unsafe characters blocked in {p.name}={coerced!r}",
                    violation_code="ERR_SHELL_INJECTION_GUARD",
                )
            if p.choices is not None and coerced not in p.choices:
                raise ContractViolation(
                    f"Param {p.name}={coerced!r} not in allowed {p.choices}",
                    violation_code="ERR_SKILL_PARAM_CHOICE",
                )

        # Extra constitutional parity checks
        if p.name == "uma_utilization" and float(coerced) >= UMA_SATURATION_THRESHOLD:
            raise ContractViolation(
                f"Constitutional breach: uma_utilization={coerced} >= {UMA_SATURATION_THRESHOLD}",
                violation_code="ERR_SKILL_UMA_CEILING",
            )
        if p.name == "ambient_temp_c" and float(coerced) > ARRHENIUS_MAX_TEMP_C:
            raise ContractViolation(
                f"Constitutional breach: ambient_temp_c={coerced} > {ARRHENIUS_MAX_TEMP_C}",
                violation_code="ERR_SKILL_TEMP_CEILING",
            )
        resolved[p.name] = coerced
    return resolved


def render_skill_scripts(skill_id: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Render safe PowerShell, WSL Bash, Python, and CLI scripts for a validated skill."""
    resolved = validate_skill_parameters(skill_id, params)
    spec = EXECUTABLE_SKILL_LIBRARY[skill_id]
    fmt_ctx = dict(resolved)
    if skill_id == "SKILL_PYTEST_VERIFIER":
        kf = resolved.get("keyword_filter", "").strip()
        fmt_ctx["k_flag_ps"] = f" -k '{kf}'" if kf else ""
        fmt_ctx["k_flag_sh"] = f" -k '{kf}'" if kf else ""

    cli_args = " ".join(f"--param {k}={v!r}" for k, v in resolved.items())
    cli_command = (
        f".\\.venv\\Scripts\\python.exe -m projects.last_tribe_vulkan_hybrid_showcase.terminal_script_llm_assistant "
        f"--skill {skill_id} {cli_args}".strip()
    )

    return {
        "skill_id": skill_id,
        "resolved_parameters": resolved,
        "powershell_script": spec.powershell_template.format(**fmt_ctx),
        "bash_wsl_script": spec.bash_template.format(**fmt_ctx),
        "python_snippet": spec.python_template.format(**fmt_ctx),
        "assistant_cli_command": cli_command,
        "is_read_only": spec.is_read_only,
        "requires_confirmation": not spec.is_read_only,
    }


def list_skills_library() -> Dict[str, Any]:
    """Return both Executable Terminal Skills Library and verified disk `.agents/skills` inventory."""
    disk_skills = list_workspace_skill_inventory()
    executable_out: List[Dict[str, Any]] = []
    for spec in EXECUTABLE_SKILL_LIBRARY.values():
        executable_out.append(
            {
                "skill_id": spec.skill_id,
                "title_sk": spec.title_sk,
                "title_en": spec.title_en,
                "category": spec.category,
                "keywords": list(spec.keywords),
                "is_read_only": spec.is_read_only,
                "ui_panel_target": spec.ui_panel_target,
                "purpose_id": spec.purpose_id,
                "description_sk": spec.description_sk,
                "params": [asdict(p) for p in spec.params],
                "default_scripts": render_skill_scripts(spec.skill_id),
            }
        )
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "executable_skill_count": len(executable_out),
        "executable_skills": executable_out,
        "workspace_disk_skills": disk_skills,
    }
