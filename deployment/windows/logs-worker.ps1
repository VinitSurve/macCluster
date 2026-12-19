<#
.SYNOPSIS
  View recent MacCluster AI worker logs on Windows.
#>
[CmdletBinding()]
param(
    [int]$Tail = 80,
    [switch]$Follow,
    [string]$DataDir = (Join-Path $env:USERPROFILE ".maccluster\worker")
)

$logFile = Join-Path $DataDir "logs\worker.log"
if (-not (Test-Path $logFile)) {
    Write-Host "No log file found at $logFile." -ForegroundColor Yellow
    exit 0
}
if ($Follow) {
    Get-Content -Path $logFile -Tail $Tail -Wait
} else {
    Get-Content -Path $logFile -Tail $Tail
}
