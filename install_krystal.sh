#!/usr/bin/env bash
set -euo pipefail

# KRYSTAL-STACK PATH GAME // LINUX & WSL2 INTERACTIVE TERMINAL INSTALLER + PYTHON BOOTSTRAP
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_PY="$SCRIPT_DIR/.venv/bin/python"
if [[ -x "$VENV_PY" ]]; then
  PY_BIN="$VENV_PY"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
else
  echo "[BOOTSTRAP] python3 nenájdený. Spúšťam automatickú prípravu..."
  if [[ "${AUTO_INSTALL_PYTHON:-0}" == "1" ]]; then
    if command -v apt-get >/dev/null 2>&1; then
      sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip
    elif command -v dnf >/dev/null 2>&1; then
      sudo dnf install -y python3 python3-pip
    elif command -v pacman >/dev/null 2>&1; then
      sudo pacman -Sy --noconfirm python python-pip
    else
      echo "Nepodporovaný správca balíkov. Nainštaluj python3 + venv manuálne." >&2
      exit 1
    fi
    PY_BIN="python3"
  else
    echo "Nastav AUTO_INSTALL_PYTHON=1 pre automatickú inštaláciu python3." >&2
    exit 1
  fi
fi

PRESET="${1:-}"
COMPONENTS="${2:-core,showcase,godot,redis,nextcloud}"
EXTRA_FLAGS=()
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  EXTRA_FLAGS+=(--dry-run)
fi

if [[ -n "$PRESET" ]]; then
  exec "$PY_BIN" scripts/install_krystal_benchmark.py --preset "$PRESET" --components "$COMPONENTS" "${EXTRA_FLAGS[@]}"
else
  exec "$PY_BIN" scripts/install_krystal_benchmark.py --interactive "${EXTRA_FLAGS[@]}"
fi
