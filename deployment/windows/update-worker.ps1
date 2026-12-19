<#
.SYNOPSIS
  Update MacCluster AI worker code and dependencies on Windows.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
)

$ErrorActionPreference = "Stop"
Push-Location $RepoRoot
try {
    & git pull --ff-only
    & uv sync --no-dev
    Write-Host "Worker updated. Restart using stop-worker.ps1 then start-worker.ps1." -ForegroundColor Green
}
finally {
    Pop-Location
}
