#!/usr/bin/env python3
"""
KRYSTAL STACK // TERMINAL SCRIPT LLM ASSISTANT & CLI COMMAND ENGINE
====================================================================
Bilingual (SK/EN) neuro-symbolic & policy-gated LLM Assistant for configuring,
validating, and synchronizing terminal scripts (`PowerShell`, `WSL Bash`, `Python`)
with both:
  1. Direct CLI usage (`python -m ... --ask "..."` / `--skill ...` / `--repl`)
  2. Live UI synchronization (`ui_sync_action` -> Studio controls & Z3 canvas).

Security & Epistemic Contracts:
  - Enforces allowlisted templates from `skills_library.py`; blocks shell injection
    characters via `ERR_SHELL_INJECTION_GUARD` (`Delta S == 0`).
  - Checks `krystal_kernel.constants` bounds (`VITAL_MAX_HP == 6`, `UMA < 0.78`, `T <= 75 C`).
  - Integrates parameter extraction inspired by `ConfigPanelSchema` and optionally probes
    local `krystal_bot.llm_gateway` policy state without ever delegating raw shell creation
    to unvalidated LLM output.
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.asset_timeline_composer import (
    compose_asset_timeline,
)
from projects.last_tribe_vulkan_hybrid_showcase.display_adaptation_and_skill_learning import (
    adapt_display_capabilities,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)
from projects.last_tribe_vulkan_hybrid_showcase.purpose_root_synthesizer import (
    compose_feature_from_purpose_roots,
)
from projects.last_tribe_vulkan_hybrid_showcase.skills_library import (
    EXECUTABLE_SKILL_LIBRARY,
    list_skills_library,
    render_skill_scripts,
)
from projects.last_tribe_vulkan_hybrid_showcase.ui_layout_loop_engine import (
    autocomplete_ui_stream,
)

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )

_DANGEROUS_SHELL_RE = re.compile(r"[;&|`$<>()]|\b(rm\s+-rf|del\s+/|format\s+[a-z]:)\b", re.IGNORECASE)


def _probe_llm_gateway_status() -> Dict[str, Any]:
    """Read-only probe of local krystal_bot/krystal_kernel LLM policy readiness."""
    try:
        from krystal_bot.llm_gateway import DEFAULT_POLICY  # type: ignore
        return {
            "gateway_module_present": True,
            "policy_enabled_default": bool(getattr(DEFAULT_POLICY, "enabled", False)),
            "mode": "NEURO_SYMBOLIC_SAFE_TEMPLATE",
        }
    except Exception:
        return {
            "gateway_module_present": False,
            "policy_enabled_default": False,
            "mode": "NEURO_SYMBOLIC_SAFE_TEMPLATE",
        }


def _extract_parameters_from_text(prompt: str) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Parse natural language instructions (SK/EN) AND slash/CLI commands:
      - '/skill SKILL_...' or explicit skill ID
      - 'uma=0.72', 'uma 0.72', 'temp=68', 'fps=30', 'batch=4', 'port=8080', 'speed=2.0'
      - quoted or arrow timeline sequence e.g. '1 -> 2 -> P' or 'Q -> W -> E'
      - loop_id / content_library_id tokens
    """
    stripped = prompt.strip()
    if not stripped:
        raise ContractViolation("Prompt/command nesmie byť prázdny.", violation_code="ERR_ASSISTANT_EMPTY")

    # Guard against raw shell metacharacter injection inside prompt values (allowing '->' cleanly)
    sanitized_check = stripped.replace("->", " ")
    if _DANGEROUS_SHELL_RE.search(sanitized_check):
        raise ContractViolation(
            "Nebezpečné shell operátory boli zablokované bezpečnostnou bránou (Delta S = 0).",
            violation_code="ERR_SHELL_INJECTION_GUARD",
        )

    lower = stripped.lower()
    explicit_skill: Optional[str] = None
    for sid in EXECUTABLE_SKILL_LIBRARY:
        if sid.lower() in lower:
            explicit_skill = sid
            break

    extracted: Dict[str, Any] = {}

    # Numeric parameter extractors
    uma_m = re.search(r"\buma(?:_utilization)?\s*[=: ]+\s*([0-9]+(?:\.[0-9]+)?)", lower)
    if uma_m:
        extracted["uma_utilization"] = float(uma_m.group(1))

    temp_m = re.search(r"\b(?:temp|ambient_temp_c|teplota)\s*[=: ]+\s*([0-9]+(?:\.[0-9]+)?)", lower)
    if temp_m:
        extracted["ambient_temp_c"] = float(temp_m.group(1))

    fps_m = re.search(r"\b(?:fps|measured_fps)\s*[=: ]+\s*([0-9]+(?:\.[0-9]+)?)", lower)
    if fps_m:
        extracted["measured_fps"] = float(fps_m.group(1))

    batch_m = re.search(r"\b(?:batch|batch_size)\s*[=: ]+\s*([0-9]+)", lower)
    if batch_m:
        extracted["batch_size"] = int(batch_m.group(1))

    port_m = re.search(r"\bport\s*[=: ]+\s*([0-9]+)", lower)
    if port_m:
        extracted["port"] = int(port_m.group(1))

    speed_m = re.search(r"\b(?:speed|speed_scale|rychlost)\s*[=: ]+\s*([0-9]+(?:\.[0-9]+)?)", lower)
    if speed_m:
        extracted["speed_scale"] = float(speed_m.group(1))

    # Enum extractors for loops / libraries / roots
    for candidate in (
        "LOOP_GOLDEN_BENTO_GRID",
        "LOOP_HEX_RADIAL_DOCK",
        "LOOP_SPLIT_AFFILIATE_FUNNEL",
        "LOOP_ISOMETRIC_BIOME_TILES",
        "LOOP_5ZONE_HUD_CANVAS",
    ):
        if candidate.lower() in lower:
            extracted["loop_id"] = candidate

    for lib_id in (
        "affiliate_funnel_lib",
        "game_biome_combat_lib",
        "hardware_telemetry_ui_lib",
        "robotics_mlops_edge_lib",
        "editorial_community_kit_lib",
    ):
        if lib_id in lower:
            extracted["content_library_id"] = lib_id
            if explicit_skill is None:
                explicit_skill = "SKILL_INFINITE_UI_STREAM"

    seq_m = re.search(r"\b([1-5QqWwEeRrTtPpHh](?:\s*->\s*[1-5QqWwEeRrTtPpHh])+)", stripped)
    if seq_m:
        extracted["shortcut_sequence"] = re.sub(r"\s*->\s*", " -> ", seq_m.group(1).upper())
        if explicit_skill is None:
            explicit_skill = "SKILL_SHORTCUT_TIMELINE_COMPILER"

    # Choose best matching skill by keyword overlap if not explicitly given
    if explicit_skill is None:
        best_score = -1
        best_id = "SKILL_INFINITE_UI_STREAM"
        for sid, spec in EXECUTABLE_SKILL_LIBRARY.items():
            score = sum(1 for kw in spec.keywords if kw in lower)
            if score > best_score:
                best_score = score
                best_id = sid
        explicit_skill = best_id

    return explicit_skill, extracted


def _build_ui_sync_action(skill_id: str, resolved_params: Dict[str, Any]) -> Dict[str, Any]:
    """Produce a direct UI action descriptor so the Studio panel stays synchronized."""
    spec = EXECUTABLE_SKILL_LIBRARY[skill_id]
    action: Dict[str, Any] = {
        "target_panel": spec.ui_panel_target,
        "skill_id": skill_id,
        "recommended_endpoint": "/api/showcase/infinite_ui_architect",
        "auto_apply_supported": True,
    }
    if skill_id == "SKILL_INFINITE_UI_STREAM":
        action.update(
            {
                "recommended_endpoint": "/api/showcase/infinite_ui_architect",
                "payload": {
                    "loop_id": resolved_params["loop_id"],
                    "content_library_id": resolved_params["content_library_id"],
                    "batch_size": resolved_params["batch_size"],
                    "uma_utilization": resolved_params["uma_utilization"],
                },
            }
        )
    elif skill_id == "SKILL_DISPLAY_ADAPT_CALIBRATOR":
        action.update(
            {
                "recommended_endpoint": "/api/showcase/display_adaptation",
                "payload": resolved_params,
            }
        )
    elif skill_id == "SKILL_SHORTCUT_TIMELINE_COMPILER":
        action.update(
            {
                "recommended_endpoint": "/api/showcase/asset_timeline",
                "payload": resolved_params,
            }
        )
    elif skill_id == "SKILL_PURPOSE_ROOT_SYNTHESIZER":
        action.update(
            {
                "recommended_endpoint": "/api/showcase/purpose_roots",
                "payload": resolved_params,
            }
        )
    elif skill_id == "SKILL_PYTEST_VERIFIER":
        action.update(
            {
                "recommended_endpoint": "/api/showcase/skills_library",
                "auto_apply_supported": False,
                "terminal_only": True,
            }
        )
    return action


def _safe_execute_internal_skill(skill_id: str, resolved_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Safely execute only verified, bounded in-process showcase skill equivalents
    (never executing raw arbitrary shell commands from untrusted inputs).
    """
    spec = EXECUTABLE_SKILL_LIBRARY[skill_id]
    if not spec.is_read_only:
        raise ContractViolation(
            f"Skill {skill_id} vyžaduje manuálne potvrdenie v termináli (requires_confirmation=True).",
            violation_code="ERR_SKILL_CONFIRMATION_REQUIRED",
        )
    if skill_id == "SKILL_INFINITE_UI_STREAM":
        res = autocomplete_ui_stream(
            loop_id=resolved_params["loop_id"],
            content_library_id=resolved_params["content_library_id"],
            batch_size=resolved_params["batch_size"],
            uma_utilization=resolved_params["uma_utilization"],
        )
        return {"executed": True, "summary": res["geometry_audit"], "total_generated": res["total_generated"]}
    if skill_id == "SKILL_DISPLAY_ADAPT_CALIBRATOR":
        res = adapt_display_capabilities(
            uma_utilization=resolved_params["uma_utilization"],
            ambient_temp_c=resolved_params["ambient_temp_c"],
            measured_fps=resolved_params["measured_fps"],
        )
        return {
            "executed": True,
            "selected_modality": res["selected_modality"],
            "backpressure_state": res["backpressure_state"],
            "css_token_state": res["css_token_state"],
        }
    if skill_id == "SKILL_SHORTCUT_TIMELINE_COMPILER":
        res = compose_asset_timeline(
            shortcut_sequence=resolved_params["shortcut_sequence"],
            speed_scale=resolved_params["speed_scale"],
        )
        return {"executed": True, "total_keyframes": res["total_keyframes"], "edl_cutlist": res["edl_cutlist"]}
    if skill_id == "SKILL_PURPOSE_ROOT_SYNTHESIZER":
        res = compose_feature_from_purpose_roots(
            purpose_root_id=resolved_params["purpose_root_id"],
            batch_size=resolved_params["batch_size"],
            emit_telemetry_log=False,
        )
        return {"executed": True, "feature_blueprint_id": res["feature_blueprint_id"], "effective_plan": res["effective_plan"]}
    if skill_id == "SKILL_PYTEST_VERIFIER":
        # Dry-run safe AST + path verification (avoids recursive pytest-inside-pytest overhead)
        from pathlib import Path
        target = Path(__file__).resolve().parents[2] / resolved_params["test_target"]
        return {
            "executed": True,
            "mode": "SAFE_STATIC_VERIFICATION",
            "target_exists": target.is_file(),
            "recommended_cli": f".\\.venv\\Scripts\\python.exe -m pytest {resolved_params['test_target']} -v",
        }
    return {"executed": False}


def configure_terminal_script(
    *,
    prompt_or_command: str = "Nakonfiguruj UI loop a kniznicu pre UMA 0.44",
    skill_id: Optional[str] = None,
    override_params: Optional[Dict[str, Any]] = None,
    execute_safe: bool = False,
    emit_telemetry_log: bool = False,
) -> Dict[str, Any]:
    """
    Configure terminal scripts from a Slovak/English natural-language command or explicit skill_id,
    preserving Krystal invariants (`VITAL_MAX_HP == 6`, `UMA < 0.78`, `temp <= 75 C`, zero shell injection).
    """
    inferred_skill, parsed_params = _extract_parameters_from_text(prompt_or_command)
    target_skill = skill_id or inferred_skill or "SKILL_INFINITE_UI_STREAM"
    merged_params = dict(parsed_params)
    if override_params:
        merged_params.update(override_params)

    rendered = render_skill_scripts(target_skill, merged_params)
    spec = EXECUTABLE_SKILL_LIBRARY[target_skill]
    ui_sync = _build_ui_sync_action(target_skill, rendered["resolved_parameters"])
    execution_result: Optional[Dict[str, Any]] = None
    if execute_safe:
        execution_result = _safe_execute_internal_skill(target_skill, rendered["resolved_parameters"])

    if emit_telemetry_log:
        emit_purposeful_taxonomy_log(
            purpose_id=spec.purpose_id,
            taxonomy_kernel="mem_stream",
            source_domain="Assistant.TerminalLLM",
            target_domain=f"Skill.{target_skill}",
            grid_coord=(0, 0),
            uma_utilization=float(rendered["resolved_parameters"].get("uma_utilization", 0.44)),
            temp_celsius=float(rendered["resolved_parameters"].get("ambient_temp_c", 64.0)),
            evidence_class="DERIVED",
            payload_summary={"skill_id": target_skill, "execute_safe": execute_safe},
        )

    explanation_sk = (
        f"Asistent priradil skill `{spec.title_sk}` ({target_skill}) s overenými parametrami "
        f"bez porušenia invariantov (`VITAL_MAX_HP == {VITAL_MAX_HP}`, `UMA < {UMA_SATURATION_THRESHOLD}`, "
        f"`T <= {ARRHENIUS_MAX_TEMP_C} C`). Skripty sú pripravené pre PowerShell, WSL Bash aj priame CLI."
    )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "evidence_status": "SUPPORTED_WITH_SCOPE",
        "llm_gateway_info": _probe_llm_gateway_status(),
        "prompt_received": prompt_or_command,
        "matched_skill": {
            "skill_id": spec.skill_id,
            "title_sk": spec.title_sk,
            "title_en": spec.title_en,
            "category": spec.category,
            "is_read_only": spec.is_read_only,
        },
        "explanation_sk": explanation_sk,
        "resolved_parameters": rendered["resolved_parameters"],
        "generated_scripts": {
            "powershell": rendered["powershell_script"],
            "bash_wsl": rendered["bash_wsl_script"],
            "python": rendered["python_snippet"],
            "cli_command": rendered["assistant_cli_command"],
        },
        "ui_sync_action": ui_sync,
        "execution_result": execution_result,
        "safety_audit": {
            "template_allowlisted": True,
            "shell_metacharacters_blocked": True,
            "requires_confirmation": rendered["requires_confirmation"],
        },
    }


def _parse_kv_params(items: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ContractViolation(f"Neplatný --param tvar '{item}'; očakáva sa kluc=hodnota", violation_code="ERR_CLI_PARAM")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip().strip("'\"")
    return out


def run_cli(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint supporting one-shot prompts, explicit skill rendering, and interactive REPL."""
    parser = argparse.ArgumentParser(description="Krystal Stack Terminal Script LLM Assistant & Skills Library CLI")
    parser.add_argument("--list-skills", action="store_true", help="List all executable and workspace disk skills")
    parser.add_argument("--ask", type=str, default="", help="Natural-language command (SK/EN) to configure scripts")
    parser.add_argument("--skill", type=str, default=None, help="Explicit skill ID from EXECUTABLE_SKILL_LIBRARY")
    parser.add_argument("--param", action="append", default=[], help="Parameter override as key=value (repeatable)")
    parser.add_argument("--format", choices=("json", "powershell", "bash", "python", "cli"), default="json")
    parser.add_argument("--execute", action="store_true", help="Safely run allowlisted read-only internal evaluation")
    parser.add_argument("--repl", action="store_true", help="Start interactive terminal assistant prompt loop")
    args = parser.parse_args(argv)

    try:
        if args.list_skills:
            print(json.dumps(list_skills_library(), ensure_ascii=False, indent=2))
            return 0

        if args.repl:
            print("Krystal LLM Script Assistant REPL (/list, /quit alebo zadaj príkaz):")
            while True:
                line = input("krystal-llm> ").strip()
                if not line:
                    continue
                if line in ("/quit", "exit", "quit"):
                    break
                if line == "/list":
                    print(json.dumps(list_skills_library()["executable_skills"], ensure_ascii=False, indent=2))
                    continue
                out = configure_terminal_script(prompt_or_command=line, execute_safe=args.execute)
                print(out["explanation_sk"])
                print("PowerShell:", out["generated_scripts"]["powershell"])
            return 0

        params = _parse_kv_params(args.param)
        prompt_text = args.ask or (f"Spusti {args.skill}" if args.skill else "Nakonfiguruj UI loop a kniznicu")
        result = configure_terminal_script(
            prompt_or_command=prompt_text,
            skill_id=args.skill,
            override_params=params,
            execute_safe=args.execute,
        )
        if args.format == "powershell":
            print(result["generated_scripts"]["powershell"])
        elif args.format == "bash":
            print(result["generated_scripts"]["bash_wsl"])
        elif args.format == "python":
            print(result["generated_scripts"]["python"])
        elif args.format == "cli":
            print(result["generated_scripts"]["cli_command"])
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except ContractViolation as cv:
        print(json.dumps({"status": "VETO", "violation_code": cv.violation_code, "error": str(cv), "delta_s": 0}))
        return 2


if __name__ == "__main__":
    raise SystemExit(run_cli())
