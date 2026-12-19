<#
.SYNOPSIS
  Stop a background MacCluster AI worker agent on Windows.
#>
[CmdletBinding()]
param(
    [string]$DataDir = (Join-Path $env:USERPROFILE ".maccluster\worker")
)

$pidFile = Join-Path $DataDir "worker.pid"
if (-not (Test-Path $pidFile)) {
    Write-Host "No worker.pid found at $pidFile." -ForegroundColor Yellow
    exit 0
}
$targetPid = [int](Get-Content $pidFile | Select-Object -First 1)
$proc = Get-Process -Id $targetPid -ErrorAction SilentlyContinue
if ($proc) {
    Stop-Process -Id $targetPid -Force
    Write-Host "Stopped worker PID $targetPid." -ForegroundColor Green
} else {
    Write-Host "Process $targetPid is not running." -ForegroundColor Yellow
}
Remove-Item -Path $pidFile -ErrorAction SilentlyContinue
