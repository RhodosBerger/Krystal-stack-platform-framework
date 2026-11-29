#!/usr/bin/env bash
set -euo pipefail

# Krystal Stack AAA Showcase — Pure Linux Release Builder (Fedora / Debian / Ubuntu)
DRY_RUN=0
if [[ "${1:-}" == "--check" ]]; then
  DRY_RUN=1
fi

DISTRO="unknown"
if [[ -r /etc/os-release ]]; then
  # shellcheck disable=SC1091
  source /etc/os-release
  DISTRO="${ID:-unknown}"
fi

echo "[Krystal Linux Build] Detected distro: ${DISTRO}"

case "${DISTRO}" in
  fedora)
    PKG_CMD="sudo dnf install -y python3 python3-pip python3-devel mesa-libGL-devel vulkan-loader-devel"
    ;;
  debian|ubuntu)
    PKG_CMD="sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip libgl1-mesa-dev libvulkan-dev"
    ;;
  *)
    PKG_CMD="echo '[INFO] Generic POSIX Linux fallback — verify python3 >= 3.10 and OpenGL/Vulkan dev libs manually.'"
    ;;
esac

echo "[Krystal Linux Build] Package command: ${PKG_CMD}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[Krystal Linux Build] Dry-run check OK (Fedora/Debian/Ubuntu targets configured)."
  exit 0
fi

eval "${PKG_CMD}"
python3 -m venv .venv-linux
# shellcheck disable=SC1091
source .venv-linux/bin/activate
pip install --upgrade pip
pip install numpy trimesh pytest
python3 scripts/generate_advanced_dota_geometry.py
python3 scripts/run_mvp_ci_gate.py
echo "[Krystal Linux Build] Release verification complete. Start hub with: PORT=8765 .venv-linux/bin/python krystal_web_hub/server.py"
