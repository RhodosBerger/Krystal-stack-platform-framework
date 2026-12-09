---
name: krystal-terminal-script-llm-assistant
description: Slovak/English LLM Assistant and Executable Skills Library (`skills_library.py` + `terminal_script_llm_assistant.py`) for safely configuring PowerShell, WSL Bash, and Python terminal scripts via natural language, CLI commands, or the localhost Studio UI (`VITAL_MAX_HP == 6`, `UMA < 0.78`, `Delta S == 0`).
---

# Krystal Terminal Script LLM Assistant & Skills Library

Use this skill when generating, parameterizing, or executing safe terminal scripts across Windows PowerShell 5.1, WSL2 Bash, and Python CLI/REPL interfaces synchronized with the Showcase UI.

## 1. CLI Commands (`terminal_script_llm_assistant.py`)

```powershell
# List all 6 executable skills + verified `.agents/skills/*/SKILL.md` disk skills
.\.venv\Scripts\python.exe -m projects.last_tribe_vulkan_hybrid_showcase.terminal_script_llm_assistant --list-skills

# Natural-language Slovak/English configuration + safe live execution
.\.venv\Scripts\python.exe -m projects.last_tribe_vulkan_hybrid_showcase.terminal_script_llm_assistant --ask "Nakonfiguruj timeline 1 -> 2 -> P speed=1.5" --execute

# Export PowerShell script directly from explicit skill ID & typed bounds
.\.venv\Scripts\python.exe -m projects.last_tribe_vulkan_hybrid_showcase.terminal_script_llm_assistant --skill SKILL_DISPLAY_ADAPT_CALIBRATOR --param uma_utilization=0.72 --format powershell

# Interactive REPL
.\.venv\Scripts\python.exe -m projects.last_tribe_vulkan_hybrid_showcase.terminal_script_llm_assistant --repl
```

## 2. Constitutional & Injection Safety Contracts

1. Every prompt/command undergoes `_DANGEROUS_SHELL_RE` screening (`ERR_SHELL_INJECTION_GUARD`, `Delta S = 0`).
2. Parameters are type-checked and bounded (`UMA < 0.78`, `temp_c <= 75.0 C`, `1 <= port <= 65535`).
3. Every response emits a `ui_sync_action` descriptor consumed by `/api/showcase/infinite_ui_architect` to keep terminal tooling and UI state in parity (`Render(S) != S`).
4. HTTP/GraphQL routes: `GET /api/showcase/skills_library`, `POST /api/showcase/terminal_llm_assistant`, GraphQL `terminalScriptAssistant` and `skillsLibrary`.
