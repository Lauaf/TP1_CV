$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$venvPython = ".venv\\Scripts\\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "No existe .venv. Corriendo setup_windows.ps1..." -ForegroundColor Yellow
    & ".\\setup_windows.ps1"
    if ($LASTEXITCODE -ne 0) {
        throw "Fallo setup_windows.ps1"
    }
}

$venvVersion = & $venvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($LASTEXITCODE -ne 0) {
    throw "No se pudo verificar la version de la .venv"
}

if ($venvVersion.Trim() -ne "3.12") {
    Write-Host "La .venv actual usa Python $($venvVersion.Trim()). Recreando con setup_windows.ps1..." -ForegroundColor Yellow
    & ".\\setup_windows.ps1"
    if ($LASTEXITCODE -ne 0) {
        throw "Fallo setup_windows.ps1"
    }
}

& $venvPython -c "import uvicorn, fastapi, cv2, torch, facenet_pytorch" | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "La .venv existe pero le faltan dependencias. Corriendo setup_windows.ps1..." -ForegroundColor Yellow
    & ".\\setup_windows.ps1"
    if ($LASTEXITCODE -ne 0) {
        throw "Fallo setup_windows.ps1"
    }
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.local.example" ".env"
}

& $venvPython run.py
if ($LASTEXITCODE -ne 0) {
    throw "Fallo al iniciar la aplicacion"
}
