#!/bin/bash
# ==============================================================================
# KRYSTAL STACK - QUICK DEVELOPMENT SETUP
# ==============================================================================
# Minimal setup for local development (no system packages, no Docker)
# Uses: uv for Python, rustup for Rust, existing system tools
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_section() { echo -e "\n${BLUE}=== $* ===${NC}\n"; }

cd "${PROJECT_ROOT}"

# 1. Install uv (fast Python package manager)
log_section "INSTALLING UV"
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.cargo/bin:${PATH}"
fi
log_info "uv: $(uv --version)"

# 2. Create virtual environment with uv
log_section "CREATING VIRTUAL ENVIRONMENT"
if [[ ! -d ".venv" ]]; then
    uv venv .venv --python 3.12
fi
source .venv/bin/activate

# 3. Install Python dependencies with uv (uses lock file if available)
log_section "INSTALLING PYTHON DEPENDENCIES"
if [[ -f "requirements.lock" ]]; then
    uv pip install -r requirements.lock
else
    uv pip compile requirements.txt -o requirements.lock
    uv pip install -r requirements.lock
fi

if [[ -f "requirements-platform.txt" ]]; then
    uv pip compile requirements-platform.txt -o requirements-platform.lock 2>/dev/null || true
    uv pip install -r requirements-platform.lock 2>/dev/null || true
fi

log_info "Python: $(python --version)"
log_info "OpenVINO: $(python -c "import openvino; print(openvino.__version__)" 2>/dev/null || echo 'Not available')"
log_info "PyTorch: $(python -c "import torch; print(torch.__version__)" 2>/dev/null || echo 'Not available')"

# 4. Install Rust if not present
log_section "RUST SETUP"
if ! command -v cargo &> /dev/null; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    source "${HOME}/.cargo/env"
fi
export PATH="${HOME}/.cargo/bin:${PATH}"
log_info "Rust: $(rustc --version)"
log_info "Cargo: $(cargo --version)"

# 5. Build Rust workspace (fast incremental)
log_section "BUILDING RUST WORKSPACE"
cargo build --workspace 2>&1 | tail -20

# 6. Install pre-commit hooks
log_section "PRE-COMMIT HOOKS"
if command -v pre-commit &> /dev/null; then
    pre-commit install
    pre-commit install --hook-type commit-msg
else
    uv pip install pre-commit
    pre-commit install
fi

# 7. Verify Krystal Stack imports
log_section "VERIFYING KRYSTAL IMPORTS"
python3 -c "
import sys
sys.path.insert(0, '.')
try:
    from krystal_web_hub.server import state
    print('✓ krystal_web_hub.server')
except Exception as e:
    print(f'✗ krystal_web_hub.server: {e}')

try:
    from krystal_web_hub.economic_engine import VITAL_MAX_HP
    print(f'✓ economic_engine (VITAL_MAX_HP={VITAL_MAX_HP})')
except Exception as e:
    print(f'✗ economic_engine: {e}')

try:
    from openvino_oneapi_system.ovo.orchestrator import OVOOrchestrator
    print('✓ openvino_oneapi_system')
except Exception as e:
    print(f'✗ openvino_oneapi_system: {e}')

try:
    import openvino
    print(f'✓ openvino {openvino.__version__}')
except Exception as e:
    print(f'✗ openvino: {e}')
"

# 8. Run quick tests
log_section "QUICK TESTS"
python3 -m pytest tests/ -x -q --tb=short 2>/dev/null | head -30 || log_warn "Some tests failed or no tests found"

log_section "DEVELOPMENT SETUP COMPLETE"
echo
echo "To activate environment:"
echo "  source .venv/bin/activate"
echo
echo "To run Krystal Web Hub:"
echo "  python3 -m krystal_web_hub.server 8080"
echo
echo "To run OpenVINO orchestrator:"
echo "  python3 -m openvino_oneapi_system.main --cycles 5"
echo
echo "To build Docker:"
echo "  docker build -f Dockerfile.production -t krystal-stack:dev ."