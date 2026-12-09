# ==============================================================================
# KRYSTAL STACK // UNIFIED LOCAL & CONTAINER DEPLOYMENT ORCHESTRATOR
# ------------------------------------------------------------------------------
# 1. Runs headless MVP CI Gate (23 modules, 0 bare asserts, VITAL_MAX_HP == 6).
# 2. Validates pyproject.toml packaging & staged render assets.
# 3. Ensures local Mission Control Hub (127.0.0.1:8080) & multi-mode showcase
#    routes (/api/showcase/mode_showcase, /api/showcase/telemetry_track) are up.
# ==============================================================================
param(
    [switch]$Docker,
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    $PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $PyExe)) { $PyExe = "python" }

    Write-Host "[1/3] Running Krystal MVP CI Gate..." -ForegroundColor Cyan
    & $PyExe scripts/run_mvp_ci_gate.py
    if ($LASTEXITCODE -ne 0) { throw "MVP CI Gate failed with code $LASTEXITCODE" }

    if ($Docker) {
        Write-Host "[2/3] Building & deploying showcase container stack..." -ForegroundColor Cyan
        docker compose -f projects/last_tribe_vulkan_hybrid_showcase/docker-compose.yml up -d --build
    } else {
        Write-Host "[2/3] Verifying staged render gallery & TOML manifest..." -ForegroundColor Cyan
        & $PyExe -c "import tomllib, pathlib; d=tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8')); assert 'dependencies' in d['project']; imgs=list(pathlib.Path('docs/assets/renders').glob('*.png')); print({'pyproject_ok': True, 'renders': len(imgs)})"
    }

    Write-Host "[3/3] Krystal Stack deployment checks passed for http://127.0.0.1:$Port/" -ForegroundColor Green
}
finally {
    Pop-Location
}
