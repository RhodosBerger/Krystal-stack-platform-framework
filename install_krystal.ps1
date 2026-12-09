# KRYSTAL-STACK PATH GAME // WINDOWS POWERSHELL INTERACTIVE INSTALLER & PYTHON BOOTSTRAP
param(
    [string]$Preset = "",
    [string]$Components = "core,showcase,godot,redis,nextcloud",
    [switch]$AutoInstallPython,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"

Write-Host "=== Krystal-Stack Path Game Interactive Installer (Windows) ===" -ForegroundColor Cyan

if (Test-Path $VenvPy) {
    $BootstrapPy = $VenvPy
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $BootstrapPy = "python"
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $BootstrapPy = "py"
} else {
    Write-Host "[BOOTSTRAP] Python nebol nájdený v PATH." -ForegroundColor Yellow
    if ($AutoInstallPython) {
        if ($DryRun) {
            Write-Host "[DRY-RUN] winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements" -ForegroundColor Gray
            exit 0
        }
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            Write-Host "[BOOTSTRAP] Inštalujem Python 3.12 cez winget..." -ForegroundColor Cyan
            winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
            $BootstrapPy = "python"
        } else {
            throw "Python chýba a winget nie je dostupný. Nainštaluj Python 3.11+ manuálne alebo cez Microsoft Store."
        }
    } else {
        throw "Python nebol nájdený. Spusti so switchom -AutoInstallPython na automatickú inštaláciu cez winget."
    }
}

$ArgsList = @("scripts\install_krystal_benchmark.py", "--components", $Components)
if ($Preset -ne "") {
    $ArgsList += @("--preset", $Preset)
} else {
    $ArgsList += "--interactive"
}
if ($DryRun) {
    $ArgsList += "--dry-run"
}

& $BootstrapPy @ArgsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
