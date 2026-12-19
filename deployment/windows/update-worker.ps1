<#
.SYNOPSIS
  Update MacCluster AI worker code and dependencies on Windows.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = ""
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
}
Push-Location $RepoRoot
try {
    & git pull --ff-only
    & uv sync --no-dev
    Write-Host "Worker updated. Restart using stop-worker.ps1 then start-worker.ps1." -ForegroundColor Green
}
finally {
    Pop-Location
}
