<#
.SYNOPSIS
  Stop and remove MacCluster AI worker local state/cache (leaves repo intact).
#>
[CmdletBinding()]
param(
    [string]$DataDir = (Join-Path $env:USERPROFILE ".maccluster\worker"),
    [switch]$ConfirmRemove
)

$stopScript = Join-Path $PSScriptRoot "stop-worker.ps1"
if (Test-Path $stopScript) { & $stopScript -DataDir $DataDir }

if (-not $ConfirmRemove) {
    $ans = Read-Host "Delete worker credentials, cache, and logs at '$DataDir'? (yes/no)"
    if ($ans -ne "yes") {
        Write-Host "Aborted."
        exit 0
    }
}
if (Test-Path $DataDir) {
    Remove-Item -Path $DataDir -Recurse -Force
    Write-Host "Removed $DataDir." -ForegroundColor Green
}
