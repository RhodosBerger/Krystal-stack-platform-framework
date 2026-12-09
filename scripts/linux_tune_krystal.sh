#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# KRYSTAL STACK // PURE LINUX WHOLE-APP TUNE & RUNTIME FINE-TUNER
# ==============================================================================
# Modes:
#   --check         : Safe read-only probe of Linux kernel, THP, allocators & app env
#   --apply-user    : Export user-space GC/thread/UMA env & run runtime finetuner
#   --print-sysctl  : Print recommended sysctl tunings (no silent root mutation)
#
# Constitutional Invariants:
#   VITAL_MAX_HP=6 | UMA < 0.78 | TEMP <= 75.0 C | Delta S = 0 on veto
# ==============================================================================

MODE="${1:---check}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

KERNEL_REL="$(uname -srm 2>/dev/null || echo 'unknown')"
CPU_CORES="$(nproc 2>/dev/null || echo 4)"
MEM_TOTAL_KB="$(awk '/MemTotal/{print $2}' /proc/meminfo 2>/dev/null || echo 0)"
MEM_AVAIL_KB="$(awk '/MemAvailable/{print $2}' /proc/meminfo 2>/dev/null || echo 0)"
THP_STATE="unavailable"
if [[ -r /sys/kernel/mm/transparent_hugepage/enabled ]]; then
  THP_STATE="$(cat /sys/kernel/mm/transparent_hugepage/enabled)"
fi

GOV_STATE="unavailable"
if [[ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
  GOV_STATE="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
fi

THERMAL_C="unavailable"
for tz in /sys/class/thermal/thermal_zone*/temp; do
  if [[ -r "${tz}" ]]; then
    RAW_T="$(cat "${tz}" 2>/dev/null || echo 0)"
    if [[ "${RAW_T}" -gt 1000 ]]; then
      THERMAL_C="$(awk -v t="${RAW_T}" 'BEGIN{printf "%.1f", t/1000.0}')"
      break
    fi
  fi
done

# Cap BLAS/OpenMP threads to <= 4 to prevent UMA memory-bus saturation (< 0.78)
TUNED_THREADS=$(( CPU_CORES / 2 ))
if [[ "${TUNED_THREADS}" -lt 1 ]]; then TUNED_THREADS=1; fi
if [[ "${TUNED_THREADS}" -gt 4 ]]; then TUNED_THREADS=4; fi

ALLOCATOR_LIB="glibc_arena_capped"
PRELOAD_CANDIDATE=""
for cand in /usr/lib/x86_64-linux-gnu/libmimalloc.so.2 /usr/lib/libmimalloc.so /usr/lib/x86_64-linux-gnu/libjemalloc.so.2; do
  if [[ -r "${cand}" ]]; then
    PRELOAD_CANDIDATE="${cand}"
    ALLOCATOR_LIB="$(basename "${cand}")"
    break
  fi
done

echo "[Krystal Linux Tune] kernel=${KERNEL_REL} cores=${CPU_CORES} mem_total_kb=${MEM_TOTAL_KB} mem_avail_kb=${MEM_AVAIL_KB}"
echo "[Krystal Linux Tune] thp=${THP_STATE} governor=${GOV_STATE} thermal_c=${THERMAL_C} allocator=${ALLOCATOR_LIB} tuned_threads=${TUNED_THREADS}"

if [[ "${MODE}" == "--print-sysctl" ]]; then
  cat <<'EOF'
# Recommended Krystal Stack Pure Linux sysctl tunings (apply explicitly via sudo):
vm.swappiness=10
vm.dirty_ratio=12
vm.dirty_background_ratio=4
net.core.somaxconn=1024
kernel.sched_autogroup_enabled=1
EOF
  exit 0
fi

if [[ "${MODE}" == "--check" ]]; then
  echo "[Krystal Linux Tune] Check completed (read-only; VITAL_MAX_HP=6, UMA<0.78, T<=75.0C)."
  exit 0
fi

export PYTHONIOENCODING="utf-8"
export PYTHONUTF8="1"
export PYTHONUNBUFFERED="1"
export MALLOC_ARENA_MAX="2"
export OMP_NUM_THREADS="${TUNED_THREADS}"
export OPENBLAS_NUM_THREADS="${TUNED_THREADS}"
export MKL_NUM_THREADS="${TUNED_THREADS}"
export KRYSTAL_VITAL_MAX_HP="6"
export KRYSTAL_UMA_THRESHOLD="0.78"
export KRYSTAL_THERMAL_MAX_C="75.0"

if [[ -n "${PRELOAD_CANDIDATE}" ]]; then
  export LD_PRELOAD="${PRELOAD_CANDIDATE}"
fi

PY_BIN="python3"
if [[ -x "${REPO_ROOT}/.venv-linux/bin/python" ]]; then
  PY_BIN="${REPO_ROOT}/.venv-linux/bin/python"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY_BIN="${REPO_ROOT}/.venv/bin/python"
fi

echo "[Krystal Linux Tune] Executing whole-app Python runtime finetuner via ${PY_BIN}..."
taskset -c "0-$((TUNED_THREADS - 1))" "${PY_BIN}" -m projects.last_tribe_vulkan_hybrid_showcase.linux_runtime_tuner --apply --threads "${TUNED_THREADS}"
