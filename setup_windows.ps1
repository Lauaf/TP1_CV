$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

function Invoke-CheckedCommand {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )

    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: $FilePath $($Arguments -join ' ')"
    }
}

function Get-VenvPythonVersion {
    param([string]$PythonPath)

    if (-not (Test-Path $PythonPath)) {
        return $null
    }

    $version = & $PythonPath -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo leer la version de $PythonPath"
    }
    return $version.Trim()
}

$desiredVersion = "3.12"
$venvPython = ".venv\\Scripts\\python.exe"
$currentVenvVersion = Get-VenvPythonVersion -PythonPath $venvPython

if ($currentVenvVersion -and $currentVenvVersion -ne $desiredVersion) {
    Write-Host "Se detecto una .venv con Python $currentVenvVersion. Recreando con Python $desiredVersion..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force ".venv"
    $currentVenvVersion = $null
}

if (-not $currentVenvVersion) {
    Write-Host "Creando entorno virtual con Python $desiredVersion..." -ForegroundColor Cyan
    Invoke-CheckedCommand -FilePath "py" -Arguments @("-$desiredVersion", "-m", "venv", ".venv")
}

Write-Host "Actualizando pip..." -ForegroundColor Cyan
Invoke-CheckedCommand -FilePath $venvPython -Arguments @("-m", "pip", "install", "--upgrade", "pip")

Write-Host "Instalando dependencias..." -ForegroundColor Cyan
Invoke-CheckedCommand -FilePath $venvPython -Arguments @("-m", "pip", "install", "-r", "requirements.txt")

if (-not (Test-Path ".env")) {
    Copy-Item ".env.local.example" ".env"
}

Write-Host ""
Write-Host "Entorno listo con Python $desiredVersion." -ForegroundColor Green
Write-Host "Para levantar la app:" -ForegroundColor Green
Write-Host ".\\.venv\\Scripts\\python.exe run.py"
