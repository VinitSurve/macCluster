<#
.SYNOPSIS
  Install MacCluster AI worker dependencies on Windows 10 or Windows 11.
.DESCRIPTION
  Runs in user space (does NOT require Administrator privileges and does NOT weaken
  Windows Firewall settings). Workers only initiate outbound connections to the coordinator.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = ""
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
}
Write-Host "=== MacCluster AI - Windows Worker Setup ===" -ForegroundColor Cyan
Write-Host "OS: $([Environment]::OSVersion.VersionString)"
Write-Host "Repo: $RepoRoot"

Push-Location $RepoRoot
try {
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $uvCmd) {
        Write-Host "uv not found. Installing uv in user space via winget or official installer..." -ForegroundColor Yellow
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if ($winget) {
            winget install --id=astral-sh.uv -e --accept-source-agreements --accept-package-agreements
        } else {
            Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        }
        $machinePath = [Environment]::GetEnvironmentVariable("PATH", "Machine")
        $userPath = [Environment]::GetEnvironmentVariable("PATH", "User")
        $env:PATH = "$env:USERPROFILE\.local\bin;$env:LOCALAPPDATA\Microsoft\WinGet\Links;$userPath;$machinePath"
    }

    Write-Host "Ensuring Python 3.13 environment and syncing dependencies..." -ForegroundColor Cyan
    & uv python install 3.13
    & uv sync --no-dev

    $dataDir = Join-Path $env:USERPROFILE ".maccluster\worker"
    New-Item -ItemType Directory -Force -Path (Join-Path $dataDir "logs") | Out-Null

    Write-Host "`nDetected hardware:" -ForegroundColor Green
    & uv run maccluster-worker --data-dir $dataDir discover

    Write-Host "`nSetup complete! Next step: run register-worker.ps1 with an enrollment token from the coordinator." -ForegroundColor Green
}
finally {
    Pop-Location
}
