#!/bin/bash
# ==============================================================================
# KRYSTAL STACK - COMPREHENSIVE BENCHMARK RUNNER
# ==============================================================================
# Runs: sysbench (CPU/Memory), Geekbench 6, GLMark2 (GPU), Custom Krystal Benchmarks
# Outputs: JSON results for analysis and comparison
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${PROJECT_ROOT}/benchmark-results/$(date -u +%Y%m%d_%H%M%S)"
HOSTNAME=$(hostname)
KERNEL=$(uname -r)
CPU_MODEL=$(lscpu | grep "Model name" | cut -d: -f2 | xargs)
GPU_INFO=$(lspci | grep -i vga | head -1 | cut -d: -f3- | xargs)

mkdir -p "${RESULTS_DIR}"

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

# System info capture
cat > "${RESULTS_DIR}/system_info.json" <<EOF
{
  "timestamp": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")",
  "hostname": "${HOSTNAME}",
  "kernel": "${KERNEL}",
  "cpu_model": "${CPU_MODEL}",
  "gpu_info": "${GPU_INFO}",
  "cpu_cores": $(nproc),
  "memory_gb": $(free -g | awk '/^Mem:/{print $2}'),
  "os": "$(cat /etc/os-release | grep PRETTY_NAME | cut -d= -f2 | tr -d '\"')",
  "mesa_version": "$(glxinfo | grep "OpenGL version" | head -1 | cut -d: -f2- | xargs 2>/dev/null || echo 'N/A')",
  "vulkan_version": "$(vulkaninfo --summary 2>/dev/null | grep "apiVersion" | head -1 | awk '{print $2}' || echo 'N/A')",
  "openvino_version": "$(python3 -c "import openvino; print(openvino.__version__)" 2>/dev/null || echo 'N/A')"
}
EOF

# ==============================================================================
# BENCHMARK 1: SYSBENCH CPU
# ==============================================================================
log_section "SYSBENCH CPU BENCHMARK"

run_sysbench_cpu() {
    local threads=$1
    local max_prime=$2
    local output_file="${RESULTS_DIR}/sysbench_cpu_t${threads}_p${max_prime}.json"

    log_info "Running sysbench CPU: threads=${threads}, max-prime=${max_prime}"

    sysbench cpu \
        --cpu-max-prime="${max_prime}" \
        --threads="${threads}" \
        --time=30 \
        --report-interval=5 \
        run 2>&1 | tee "${output_file}.log"

    # Parse results
    local events_per_sec=$(grep "events per second:" "${output_file}.log" | tail -1 | awk '{print $4}')
    local total_time=$(grep "total time:" "${output_file}.log" | tail -1 | awk '{print $3}')
    local latency_avg=$(grep "avg:" "${output_file}.log" | tail -1 | awk '{print $2}')
    local latency_p95=$(grep "95th percentile:" "${output_file}.log" | tail -1 | awk '{print $3}')

    cat > "${output_file}" <<EOF
{
  "benchmark": "sysbench_cpu",
  "parameters": {
    "threads": ${threads},
    "max_prime": ${max_prime},
    "duration_seconds": 30
  },
  "results": {
    "events_per_second": ${events_per_sec:-0},
    "total_time_seconds": ${total_time:-0},
    "latency_avg_ms": ${latency_avg:-0},
    "latency_p95_ms": ${latency_p95:-0}
  },
  "timestamp": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
}
EOF

    log_info "CPU Events/sec: ${events_per_sec:-N/A}"
}

# Run with different thread counts
for threads in 1 $(nproc); do
    run_sysbench_cpu "${threads}" 20000
done

# ==============================================================================
# BENCHMARK 2: SYSBENCH MEMORY
# ==============================================================================
log_section "SYSBENCH MEMORY BENCHMARK"

run_sysbench_memory() {
    local block_size=$1
    local total_size=$2
    local output_file="${RESULTS_DIR}/sysbench_mem_bs${block_size}_ts${total_size}.json"

    log_info "Running sysbench Memory: block-size=${block_size}, total-size=${total_size}"

    sysbench memory \
        --memory-block-size="${block_size}" \
        --memory-total-size="${total_size}" \
        --memory-oper=write \
        --threads=$(nproc) \
        run 2>&1 | tee "${output_file}.log"

    local throughput=$(grep "transferred" "${output_file}.log" | tail -1 | awk '{print $(NF-1), $NF}')
    local ops_per_sec=$(grep "Operations performed:" "${output_file}.log" | tail -1 | awk '{print $3}')

    cat > "${output_file}" <<EOF
{
  "benchmark": "sysbench_memory",
  "parameters": {
    "block_size": "${block_size}",
    "total_size": "${total_size}",
    "threads": $(nproc),
    "operation": "write"
  },
  "results": {
    "throughput": "${throughput:-N/A}",
    "operations_per_second": ${ops_per_sec:-0}
  },
  "timestamp": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
}
EOF

    log_info "Memory throughput: ${throughput:-N/A}"
}

run_sysbench_memory "1K" "10G"
run_sysbench_memory "4K" "10G"

# ==============================================================================
# BENCHMARK 3: GLMARK2 (GPU/OpenGL)
# ==============================================================================
log_section "GLMARK2 GPU BENCHMARK"

if command -v glmark2 &> /dev/null; then
    output_file="${RESULTS_DIR}/glmark2.json"

    log_info "Running GLMark2 (off-screen)..."

    # Run glmark2 off-screen for 30 seconds
    timeout 60 glmark2 --off-screen --run-forever 2>&1 | tee "${output_file}.log" || true

    # Parse score
    local score=$(grep "glmark2 Score:" "${output_file}.log" | tail -1 | awk '{print $3}')

    cat > "${output_file}" <<EOF
{
  "benchmark": "glmark2",
  "parameters": {
    "mode": "off-screen",
    "duration_seconds": 30
  },
  "results": {
    "score": ${score:-0}
  },
  "timestamp": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
}
EOF

    log_info "GLMark2 Score: ${score:-N/A}"
else
    log_warn "glmark2 not installed, skipping"
    echo '{"benchmark": "glmark2", "error": "not installed"}' > "${RESULTS_DIR}/glmark2.json"
fi

# ==============================================================================
# BENCHMARK 4: VULKAN (vkcube)
# ==============================================================================
log_section "VULKAN BENCHMARK"

if command -v vkcube &> /dev/null; then
    output_file="${RESULTS_DIR}/vulkan_vkcube.json"

    log_info "Running vkcube (Vulkan)..."

    timeout 30 vkcube --fps 2>&1 | tee "${output_file}.log" || true

    local fps=$(grep -i "fps" "${output_file}.log" | tail -1 | grep -oE '[0-9]+\.?[0-9]*' | head -1)

    cat > "${output_file}" <<EOF
{
  "benchmark": "vulkan_vkcube",
  "parameters": {
    "duration_seconds": 30
  },
  "results": {
    "avg_fps": ${fps:-0}
  },
  "timestamp": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
}
EOF

    log_info "Vulkan vkcube FPS: ${fps:-N/A}"
else
    log_warn "vkcube not installed, skipping"
    echo '{"benchmark": "vulkan_vkcube", "error": "not installed"}' > "${RESULTS_DIR}/vulkan_vkcube.json"
fi

# ==============================================================================
# BENCHMARK 5: GEEKBENCH 6
# ==============================================================================
log_section "GEEKBENCH 6"

if command -v geekbench6 &> /dev/null; then
    output_file="${RESULTS_DIR}/geekbench6.json"

    log_info "Running Geekbench 6 (this may take several minutes)..."

    # Run Geekbench 6 in batch mode, upload results
    geekbench6 --no-upload 2>&1 | tee "${output_file}.log" || true

    # Parse results (Geekbench outputs JSON to a file)
    local gb_json=$(find /tmp -name "Geekbench-*.json" -newer "${output_file}.log" 2>/dev/null | head -1)

    if [[ -f "${gb_json}" ]]; then
        cp "${gb_json}" "${output_file}"
        local single_core=$(jq -r '.singleCoreScore // 0' "${output_file}")
        local multi_core=$(jq -r '.multiCoreScore // 0' "${output_file}")
        log_info "Geekbench 6 Single-Core: ${single_core}"
        log_info "Geekbench 6 Multi-Core: ${multi_core}"
    else
        log_warn "Could not find Geekbench JSON output"
        echo '{"benchmark": "geekbench6", "error": "no json output"}' > "${output_file}"
    fi
else
    log_warn "Geekbench 6 not installed, skipping"
    echo '{"benchmark": "geekbench6", "error": "not installed"}' > "${RESULTS_DIR}/geekbench6.json"
fi

# ==============================================================================
# BENCHMARK 6: OPEN VINO / OPENCL (clinfo)
# ==============================================================================
log_section "OPENCL / OPENVINO INFO"

output_file="${RESULTS_DIR}/opencl_info.json"
clinfo 2>&1 | tee "${output_file}.log" || true

python3 -c "
import json
import subprocess
result = {}
try:
    import openvino
    result['openvino_version'] = openvino.__version__
    from openvino.runtime import Core
    core = Core()
    result['available_devices'] = core.available_devices
    for dev in core.available_devices:
        props = core.get_property(dev, 'FULL_DEVICE_NAME')
        result[f'{dev}_name'] = props
except Exception as e:
    result['error'] = str(e)
with open('${output_file}', 'w') as f:
    json.dump(result, f, indent=2)
"

log_info "OpenVINO devices: $(python3 -c "from openvino.runtime import Core; c=Core(); print(c.available_devices)" 2>/dev/null || echo 'N/A')"

# ==============================================================================
# BENCHMARK 7: KRYSTAL STACK CUSTOM BENCHMARKS
# ==============================================================================
log_section "KRYSTAL STACK CUSTOM BENCHMARKS"

# Start Krystal Web Hub in background
log_info "Starting Krystal Web Hub for benchmarking..."
cd "${PROJECT_ROOT}"
python3 -m krystal_web_hub.server 8080 > "${RESULTS_DIR}/krystal_hub.log" 2>&1 &
HUB_PID=$!

# Wait for hub to start
sleep 5

# Test health endpoint
if curl -sf http://localhost:8080/api/health > /dev/null; then
    log_info "Krystal Web Hub started (PID: ${HUB_PID})"

    # Run custom benchmarks
    output_file="${RESULTS_DIR}/krystal_custom.json"

    cat > "${output_file}" <<EOF
{
  "benchmark": "krystal_custom",
  "parameters": {
    "hub_port": 8080,
    "duration_seconds": 60
  },
  "results": {
    "health_check": "PASS",
    "entropy_test": {},
    "fps_test": {},
    "vulkan_test": {}
  },
  "timestamp": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
}
EOF

    # Entropy test - measure frame generation
    log_info "Testing Neural ASCII Engine entropy..."
    for mode in CYBERPUNK RAYMARCH_ANOMALY BLUEPRINT_EDGE HIGH_FIDELITY MATRIX_RAIN; do
        curl -sf "http://localhost:8080/api/mode/${mode}" > /dev/null 2>&1 || true
        sleep 2
        entropy=$(curl -sf http://localhost:8080/api/entropy | jq -r '.total_entropy // 0')
        echo "  Mode ${mode}: entropy=${entropy}"
    done

    # FPS test
    log_info "Measuring FPS..."
    sleep 10
    fps=$(curl -sf http://localhost:8080/api/fps | jq -r '.fps // 0')
    echo "  FPS: ${fps}"

    # Vulkan test
    if curl -sf "http://localhost:8080/api/vulkan/status" > /dev/null 2>&1; then
        vulkan_info=$(curl -sf http://localhost:8080/api/vulkan/status)
        echo "  Vulkan: ${vulkan_info}"
    fi

else
    log_error "Krystal Web Hub failed to start"
    echo '{"benchmark": "krystal_custom", "error": "hub failed to start"}' > "${RESULTS_DIR}/krystal_custom.json"
fi

# Stop hub
kill ${HUB_PID} 2>/dev/null || true
wait ${HUB_PID} 2>/dev/null || true

# ==============================================================================
# SUMMARY
# ==============================================================================
log_section "BENCHMARK SUMMARY"

cat > "${RESULTS_DIR}/summary.json" <<EOF
{
  "timestamp": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")",
  "system_info": "${RESULTS_DIR}/system_info.json",
  "benchmarks": [
    "sysbench_cpu",
    "sysbench_memory",
    "glmark2",
    "vulkan_vkcube",
    "geekbench6",
    "opencl_info",
    "krystal_custom"
  ],
  "results_directory": "${RESULTS_DIR}"
}
EOF

echo
log_info "All benchmarks completed!"
log_info "Results saved to: ${RESULTS_DIR}"
echo
ls -la "${RESULTS_DIR}"/*.json
echo
log_info "To compare with previous runs, use: scripts/compare_benchmarks.sh <dir1> <dir2>"