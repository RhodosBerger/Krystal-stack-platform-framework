#!/bin/bash
# ==============================================================================
# KRYSTAL STACK - BENCHMARK COMPARISON TOOL
# ==============================================================================
# Compares two benchmark result directories and generates delta report
# ==============================================================================

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <baseline_dir> <candidate_dir>"
    echo "Example: $0 benchmark-results/20241210_100000 benchmark-results/20241210_110000"
    exit 1
fi

BASELINE_DIR="$1"
CANDIDATE_DIR="$2"

if [[ ! -d "${BASELINE_DIR}" ]]; then
    echo "Baseline directory not found: ${BASELINE_DIR}"
    exit 1
fi

if [[ ! -d "${CANDIDATE_DIR}" ]]; then
    echo "Candidate directory not found: ${CANDIDATE_DIR}"
    exit 1
fi

echo "=== Benchmark Comparison ==="
echo "Baseline: ${BASELINE_DIR}"
echo "Candidate: ${CANDIDATE_DIR}"
echo

compare_json() {
    local benchmark="$1"
    local baseline_file="${BASELINE_DIR}/${benchmark}.json"
    local candidate_file="${CANDIDATE_DIR}/${benchmark}.json"

    if [[ ! -f "${baseline_file}" ]]; then
        echo "  ${benchmark}: Baseline missing"
        return
    fi

    if [[ ! -f "${candidate_file}" ]]; then
        echo "  ${benchmark}: Candidate missing"
        return
    fi

    # Use jq to compare key metrics
    echo "  ${benchmark}:"
    jq -r '
        def compare($baseline; $candidate; $key; $label; $higher_is_better):
            ($baseline | .results[$key] // 0) as $b |
            ($candidate | .results[$key] // 0) as $c |
            if $b > 0 then
                (($c - $b) / $b * 100) as $pct |
                "\($label): \($b) -> \($c) (\(if $pct > 0 then "+" else "" end)\($pct | floor)%) \(if ($higher_is_better and $pct > 0) or (!$higher_is_better and $pct < 0) then "✓" else "✗" end)"
            else
                "\($label): baseline=\($b) candidate=\($c) (no baseline)"
            end;

        . as $candidate |
        input as $baseline |
        compare($baseline; $candidate; "events_per_second"; "Events/sec"; true),
        compare($baseline; $candidate; "score"; "Score"; true),
        compare($baseline; $candidate; "avg_fps"; "Avg FPS"; true),
        compare($baseline; $candidate; "singleCoreScore"; "Single-Core"; true),
        compare($baseline; $candidate; "multiCoreScore"; "Multi-Core"; true),
        compare($baseline; $candidate; "throughput"; "Throughput"; true),
        compare($baseline; $candidate; "operations_per_second"; "Ops/sec"; true)
    ' "${candidate_file}" "${baseline_file}" 2>/dev/null | sed 's/^/    /' || echo "    (parse error)"
}

# Compare each benchmark
for benchmark in sysbench_cpu_t1_p20000 sysbench_cpu_t$(nproc)_p20000 sysbench_mem_bs1K_ts10G sysbench_mem_bs4K_ts10G glmark2 vulkan_vkcube geekbench6; do
    compare_json "${benchmark}"
done

echo
echo "=== Comparison Complete ==="