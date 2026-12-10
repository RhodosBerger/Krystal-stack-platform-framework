#!/bin/bash
# ==============================================================================
# KRYSTAL STACK - COMPLETE DEPENDENCY SETUP SCRIPT
# ==============================================================================
# Installs: Conda, Rust, OpenVINO/oneAPI, Docker, Benchmarking tools
# Supports: Ubuntu 22.04+, Fedora 39+, Debian 12+
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }
log_section() { echo -e "\n${BLUE}=== $* ===${NC}\n"; }

# Detect OS
detect_os() {
    if [[ -f /etc/os-release ]]; then
        . /etc/os-release
        OS_ID="${ID}"
        OS_VERSION="${VERSION_ID}"
    else
        log_error "Cannot detect OS"
        exit 1
    fi
    log_info "Detected OS: ${OS_ID} ${OS_VERSION}"
}

# Check if running as root
check_root() {
    if [[ $EUID -eq 0 ]]; then
        log_warn "Running as root. Some operations may need non-root user."
    fi
}

# ==============================================================================
# 1. SYSTEM PACKAGE MANAGER SETUP
# ==============================================================================
setup_system_packages() {
    log_section "SYSTEM PACKAGES"

    case "${OS_ID}" in
        ubuntu|debian)
            export DEBIAN_FRONTEND=noninteractive
            apt-get update
            apt-get install -y --no-install-recommends \
                curl wget git ca-certificates gnupg lsb-release \
                build-essential pkg-config libssl-dev \
                python3 python3-pip python3-venv \
                vulkan-tools mesa-vulkan-drivers libvulkan1 \
                clinfo ocl-icd-libopencl1 \
                htop iotop jq bc stress-ng \
                software-properties-common
            ;;
        fedora|rhel|centos|rocky|almalinux)
            dnf update -y
            dnf install -y \
                curl wget git ca-certificates gnupg2 \
                gcc gcc-c++ make cmake pkgconfig openssl-devel \
                python3 python3-pip python3-devel \
                vulkan-tools vulkan-loader mesa-vulkan-drivers \
                clinfo ocl-icd \
                htop iotop jq bc stress-ng \
                dnf-plugins-core
            ;;
        *)
            log_warn "Unsupported OS: ${OS_ID}. Please install packages manually."
            ;;
    esac
}

# ==============================================================================
# 2. CONDA INSTALLATION
# ==============================================================================
install_conda() {
    log_section "CONDA INSTALLATION"

    if command -v conda &> /dev/null; then
        log_info "Conda already installed: $(conda --version)"
        return
    fi

    local CONDA_VERSION="py312_24.5.0-0"
    local CONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-${CONDA_VERSION}-Linux-x86_64.sh"
    local INSTALL_DIR="${HOME}/miniconda3"

    log_info "Downloading Miniconda..."
    curl -fsSL "${CONDA_URL}" -o /tmp/miniconda.sh

    log_info "Installing Miniconda to ${INSTALL_DIR}..."
    bash /tmp/miniconda.sh -b -p "${INSTALL_DIR}"

    # Initialize conda
    "${INSTALL_DIR}/bin/conda" init bash
    "${INSTALL_DIR}/bin/conda" init zsh 2>/dev/null || true

    # Add to PATH for current session
    export PATH="${INSTALL_DIR}/bin:${PATH}"

    # Configure conda
    conda config --set auto_activate_base false
    conda config --set channel_priority strict
    conda config --add channels conda-forge
    conda config --add channels nvidia
    conda config --add channels pytorch

    log_info "Conda installed: $(conda --version)"
}

# ==============================================================================
# 3. CREATE CONDA ENVIRONMENT
# ==============================================================================
create_conda_env() {
    log_section "CONDA ENVIRONMENT"

    if conda env list | grep -q "^krystal-stack "; then
        log_info "Environment 'krystal-stack' already exists. Updating..."
        conda env update -f "${PROJECT_ROOT}/environment.yml" --prune
    else
        log_info "Creating conda environment from environment.yml..."
        conda env create -f "${PROJECT_ROOT}/environment.yml"
    fi

    # Activate environment
    eval "$(conda shell.bash hook)"
    conda activate krystal-stack

    log_info "Environment ready. Python: $(python --version)"
    log_info "OpenVINO: $(python -c "import openvino; print(openvino.__version__)" 2>/dev/null || echo 'Not available')"
}

# ==============================================================================
# 4. RUST INSTALLATION
# ==============================================================================
install_rust() {
    log_section "RUST INSTALLATION"

    if command -v cargo &> /dev/null; then
        log_info "Rust already installed: $(rustc --version)"
        return
    fi

    log_info "Installing Rust via rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal

    source "${HOME}/.cargo/env"
    export PATH="${HOME}/.cargo/bin:${PATH}"

    # Add useful components
    rustup component add rustfmt clippy rust-analyzer
    rustup target add x86_64-unknown-linux-gnu

    log_info "Rust installed: $(rustc --version)"
    log_info "Cargo: $(cargo --version)"
}

# ==============================================================================
# 5. BUILD RUST WORKSPACE
# ==============================================================================
build_rust_workspace() {
    log_section "BUILD RUST WORKSPACE"

    cd "${PROJECT_ROOT}"

    if [[ ! -f Cargo.toml ]]; then
        log_warn "No Cargo.toml found at project root"
        return
    fi

    log_info "Building Rust workspace (release)..."
    cargo build --release --workspace --locked 2>&1 | tee /tmp/rust_build.log

    log_info "Rust build complete. Binaries in target/release/"
}

# ==============================================================================
# 6. OPENVINO / ONEAPI INSTALLATION (Intel GPU)
# ==============================================================================
install_openvino() {
    log_section "OPENVINO / ONEAPI SETUP"

    # Check for Intel GPU
    if ! lspci | grep -qi "intel.*graphics\|intel.*iris\|intel.*xe"; then
        log_warn "No Intel GPU detected. OpenVINO will run in CPU mode only."
    else
        log_info "Intel GPU detected: $(lspci | grep -i intel | head -1)"
    fi

    # OpenVINO is installed via conda/pip in environment.yml
    # System-level drivers needed for GPU acceleration:

    case "${OS_ID}" in
        ubuntu|debian)
            log_info "Installing Intel GPU drivers for Ubuntu/Debian..."

            # Add Intel GPU repository
            wget -qO - https://repositories.intel.com/graphics/intel-graphics.key | \
                gpg --dearmor -o /usr/share/keyrings/intel-graphics.gpg

            echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] \
                https://repositories.intel.com/graphics/ubuntu $(lsb_release -cs) main" | \
                tee /etc/apt/sources.list.d/intel-graphics.list

            apt-get update
            apt-get install -y \
                intel-opencl-icd \
                intel-level-zero-gpu \
                level-zero \
                intel-media-driver \
                libva-intel-driver \
                intel-gmmlib

            # Add user to video/render groups
            usermod -a -G video,render "${SUDO_USER:-$USER}" 2>/dev/null || true
            ;;
        fedora|rhel|centos|rocky|almalinux)
            log_info "Installing Intel GPU drivers for Fedora/RHEL..."

            # Enable RPM Fusion for Mesa drivers
            dnf install -y \
                https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm \
                https://mirrors.rpmfusion.org/nonfree/fedora/rpmfusion-nonfree-release-$(rpm -E %fedora).noarch.rpm

            dnf update -y
            dnf install -y \
                intel-media-driver \
                intel-gmmlib \
                libva-intel-driver \
                mesa-vulkan-drivers \
                vulkan-tools \
                clinfo

            usermod -a -G video,render "${SUDO_USER:-$USER}" 2>/dev/null || true
            ;;
    esac

    log_info "OpenVINO system dependencies installed."
    log_info "Run 'clinfo' to verify OpenCL ICD."
    log_info "Run 'vulkaninfo --summary' to verify Vulkan."
}

# ==============================================================================
# 7. DOCKER INSTALLATION
# ==============================================================================
install_docker() {
    log_section "DOCKER INSTALLATION"

    if command -v docker &> /dev/null; then
        log_info "Docker already installed: $(docker --version)"
        return
    fi

    case "${OS_ID}" in
        ubuntu|debian)
            # Install Docker using official script
            curl -fsSL https://get.docker.com | sh
            ;;
        fedora|rhel|centos|rocky|almalinux)
            dnf install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
            systemctl enable --now docker
            ;;
    esac

    # Add user to docker group
    usermod -a -G docker "${SUDO_USER:-$USER}" 2>/dev/null || true

    log_info "Docker installed. Log out and back in for group changes."
}

# ==============================================================================
# 8. BENCHMARKING TOOLS
# ==============================================================================
install_benchmarks() {
    log_section "BENCHMARKING TOOLS"

    # Sysbench (usually in system packages)
    if ! command -v sysbench &> /dev/null; then
        case "${OS_ID}" in
            ubuntu|debian) apt-get install -y sysbench ;;
            fedora|rhel|centos|rocky|almalinux) dnf install -y sysbench ;;
        esac
    fi

    # GLMark2
    if ! command -v glmark2 &> /dev/null; then
        case "${OS_ID}" in
            ubuntu|debian) apt-get install -y glmark2 ;;
            fedora|rhel|centos|rocky|almalinux) dnf install -y glmark2 ;;
        esac
    fi

    # Geekbench 6
    if ! command -v geekbench6 &> /dev/null; then
        log_info "Installing Geekbench 6..."
        cd /tmp
        local GB_VERSION="6.3.0"
        curl -fsSL "https://cdn.geekbench.com/Geekbench-${GB_VERSION}-Linux.tar.gz" -o geekbench.tar.gz
        tar -xzf geekbench.tar.gz
        mv "Geekbench-${GB_VERSION}-Linux" /opt/geekbench6
        ln -sf /opt/geekbench6/geekbench6 /usr/local/bin/geekbench6
        rm -f geekbench.tar.gz
    fi

    # vkcube (Vulkan test)
    if ! command -v vkcube &> /dev/null; then
        case "${OS_ID}" in
            ubuntu|debian) apt-get install -y vulkan-tools ;;
            fedora|rhel|centos|rocky|almalinux) dnf install -y vulkan-tools ;;
        esac
    fi

    log_info "Benchmarking tools installed."
}

# ==============================================================================
# 9. MESA DRIVER INSTALLATION (for Iris Xe)
# ==============================================================================
install_mesa_drivers() {
    log_section "MESA DRIVERS FOR INTEL IRIS XE"

    case "${OS_ID}" in
        ubuntu|debian)
            log_info "Installing latest Mesa from Kisak PPA (Ubuntu)..."
            add-apt-repository -y ppa:kisak/kisak-mesa
            apt-get update
            apt-get install -y \
                mesa-vulkan-drivers \
                mesa-vdpau-drivers \
                mesa-va-drivers \
                libgl1-mesa-dri \
                libglx-mesa0
            ;;
        fedora|rhel|centos|rocky|almalinux)
            log_info "Fedora uses Mesa from updates-testing for latest..."
            dnf update -y --enablerepo=updates-testing mesa-\*
            ;;
    esac

    # Verify Vulkan ICD
    log_info "Verifying Vulkan ICD for Intel..."
    vulkaninfo --summary 2>/dev/null | grep -i "intel\|iris\|xe" || log_warn "Intel Vulkan ICD not found"

    # Verify OpenCL
    log_info "Verifying OpenCL ICD..."
    clinfo 2>/dev/null | grep -i "intel\|iris\|xe" || log_warn "Intel OpenCL ICD not found"

    log_info "Mesa drivers updated. Reboot recommended."
}

# ==============================================================================
# 10. VERIFY INSTALLATION
# ==============================================================================
verify_installation() {
    log_section "VERIFICATION"

    echo "=== System ==="
    echo "OS: $(cat /etc/os-release | grep PRETTY_NAME | cut -d= -f2 | tr -d '\"')"
    echo "Kernel: $(uname -r)"
    echo "CPU: $(lscpu | grep "Model name" | cut -d: -f2 | xargs)"
    echo "GPU: $(lspci | grep -i vga | head -1 | cut -d: -f3- | xargs)"

    echo -e "\n=== Python/Conda ==="
    if command -v conda &> /dev/null; then
        echo "Conda: $(conda --version)"
        eval "$(conda shell.bash hook)"
        conda activate krystal-stack 2>/dev/null && echo "Environment: krystal-stack (active)" || echo "Environment: krystal-stack (not active)"
    fi
    if command -v python3 &> /dev/null; then
        echo "Python: $(python3 --version)"
        python3 -c "import numpy; print(f'NumPy: {numpy.__version__}')"
        python3 -c "import torch; print(f'PyTorch: {torch.__version__}')" 2>/dev/null || echo "PyTorch: Not available"
        python3 -c "import openvino; print(f'OpenVINO: {openvino.__version__}')" 2>/dev/null || echo "OpenVINO: Not available"
    fi

    echo -e "\n=== Rust ==="
    if command -v rustc &> /dev/null; then
        echo "Rust: $(rustc --version)"
        echo "Cargo: $(cargo --version)"
    fi

    echo -e "\n=== Docker ==="
    if command -v docker &> /dev/null; then
        echo "Docker: $(docker --version)"
        docker compose version 2>/dev/null || echo "Docker Compose: Not available"
    fi

    echo -e "\n=== GPU/Compute ==="
    echo "Vulkan:"
    vulkaninfo --summary 2>/dev/null | grep -E "deviceName|apiVersion|driverVersion" | head -5 || echo "  Not available"
    echo "OpenCL:"
    clinfo 2>/dev/null | grep -E "Platform Name|Device Name|Driver Version" | head -5 || echo "  Not available"

    echo -e "\n=== Benchmarks ==="
    command -v sysbench &> /dev/null && echo "sysbench: $(sysbench --version | head -1)" || echo "sysbench: Not installed"
    command -v glmark2 &> /dev/null && echo "glmark2: Installed" || echo "glmark2: Not installed"
    command -v geekbench6 &> /dev/null && echo "geekbench6: Installed" || echo "geekbench6: Not installed"
    command -v vkcube &> /dev/null && echo "vkcube: Installed" || echo "vkcube: Not installed"

    echo -e "\n=== Krystal Stack ==="
    if [[ -f "${PROJECT_ROOT}/Dockerfile.production" ]]; then
        echo "Dockerfile.production: ✓"
    fi
    if [[ -f "${PROJECT_ROOT}/docker-compose.production.yml" ]]; then
        echo "docker-compose.production.yml: ✓"
    fi
    if [[ -f "${PROJECT_ROOT}/environment.yml" ]]; then
        echo "environment.yml: ✓"
    fi
}

# ==============================================================================
# MAIN
# ==============================================================================
main() {
    log_info "Krystal Stack Dependency Setup"
    log_info "Project: ${PROJECT_ROOT}"

    detect_os
    check_root

    # Parse arguments
    SKIP_CONDA=false
    SKIP_RUST=false
    SKIP_OPENVINO=false
    SKIP_DOCKER=false
    SKIP_BENCHMARKS=false
    SKIP_MESA=false
    ONLY_VERIFY=false

    for arg in "$@"; do
        case $arg in
            --skip-conda) SKIP_CONDA=true ;;
            --skip-rust) SKIP_RUST=true ;;
            --skip-openvino) SKIP_OPENVINO=true ;;
            --skip-docker) SKIP_DOCKER=true ;;
            --skip-benchmarks) SKIP_BENCHMARKS=true ;;
            --skip-mesa) SKIP_MESA=true ;;
            --verify-only) ONLY_VERIFY=true ;;
            --help)
                echo "Usage: $0 [options]"
                echo "Options:"
                echo "  --skip-conda        Skip Conda installation"
                echo "  --skip-rust         Skip Rust installation"
                echo "  --skip-openvino     Skip OpenVINO system deps"
                echo "  --skip-docker       Skip Docker installation"
                echo "  --skip-benchmarks   Skip benchmark tools"
                echo "  --skip-mesa         Skip Mesa driver update"
                echo "  --verify-only       Only run verification"
                exit 0
                ;;
        esac
    done

    if [[ "${ONLY_VERIFY}" == "true" ]]; then
        verify_installation
        exit 0
    fi

    # Run installation steps
    setup_system_packages

    [[ "${SKIP_CONDA}" == "false" ]] && install_conda
    [[ "${SKIP_CONDA}" == "false" ]] && create_conda_env

    [[ "${SKIP_RUST}" == "false" ]] && install_rust
    [[ "${SKIP_RUST}" == "false" ]] && build_rust_workspace

    [[ "${SKIP_OPENVINO}" == "false" ]] && install_openvino

    [[ "${SKIP_DOCKER}" == "false" ]] && install_docker

    [[ "${SKIP_BENCHMARKS}" == "false" ]] && install_benchmarks

    [[ "${SKIP_MESA}" == "false" ]] && install_mesa_drivers

    verify_installation

    log_section "SETUP COMPLETE"
    log_info "Next steps:"
    echo "  1. Log out and back in (for docker/video/render groups)"
    echo "  2. Reboot (for Mesa driver updates)"
    echo "  3. Run benchmarks: ./scripts/run_benchmarks.sh"
    echo "  4. Build Docker images: docker compose -f docker-compose.production.yml build"
    echo "  5. Deploy: docker compose -f docker-compose.production.yml --env-file .env.production up -d"
}

main "$@"