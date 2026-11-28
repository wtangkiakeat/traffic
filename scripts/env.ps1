# Sets SUMO_HOME and PATH for this project. Dot-source it: . .\scripts\env.ps1
$projectRoot = Split-Path -Parent $PSScriptRoot
$sumoHome = Join-Path $projectRoot ".venv\Lib\site-packages\sumo"

if (-not (Test-Path $sumoHome)) {
    Write-Error "SUMO not found at $sumoHome. Create the venv and install requirements.txt first."
    return
}

$env:SUMO_HOME = $sumoHome
$venvScripts = Join-Path $projectRoot ".venv\Scripts"
if ($env:PATH -notlike "*$venvScripts*") {
    $env:PATH = "$venvScripts;$env:PATH"
}

Write-Output "SUMO_HOME = $env:SUMO_HOME"
$versionLines = & (Join-Path $venvScripts "sumo.exe") --version
Write-Output $versionLines[0]
