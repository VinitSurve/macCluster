<#
.SYNOPSIS
  Start the MacCluster AI worker agent on Windows (foreground or background).
#>
[CmdletBinding()]
param(
    [string]$CoordinatorUrl = "",
    [string]$DataDir = (Join-Path $env:USERPROFILE ".maccluster\worker"),
    [string]$CaCert = "",
    [int]$MaxConcurrent = 2,
    [switch]$Background,
    [string]$RepoRoot = ""
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
}
$logDir = Join-Path $DataDir "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir "worker.log"
$errFile = Join-Path $logDir "worker.err.log"
$pidFile = Join-Path $DataDir "worker.pid"

$argsList = @(
    "run", "maccluster-worker",
    "--data-dir", $DataDir,
    "--max-concurrent", "$MaxConcurrent"
)
if ($CoordinatorUrl) { $argsList += @("--coordinator-url", $CoordinatorUrl.TrimEnd("/")) }
if ($CaCert) { $argsList += @("--ca-cert", $CaCert) }
$argsList += "run"

$venvExe = Join-Path $RepoRoot ".venv\Scripts\maccluster-worker.exe"
$workerExe = if (Test-Path $venvExe) { $venvExe } else { "uv" }
$workerArgs = if (Test-Path $venvExe) { $argsList | Select-Object -Skip 2 } else { $argsList }

if ($Background) {
    $proc = Start-Process -FilePath $workerExe -ArgumentList $workerArgs -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput $logFile -RedirectStandardError $errFile `
        -WindowStyle Hidden -PassThru
    Set-Content -Path $pidFile -Value $proc.Id
    Write-Host "Worker started in background (PID $($proc.Id)). Logs: $logFile" -ForegroundColor Green
}
else {
    Push-Location $RepoRoot
    try {
        & $workerExe @workerArgs
    }
    finally {
        Pop-Location
    }
}
