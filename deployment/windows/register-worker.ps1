<#
.SYNOPSIS
  Enroll this Windows computer as a MacCluster AI worker node.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$CoordinatorUrl,

    [string]$EnrollmentToken = $env:MACCLUSTER_ENROLLMENT_TOKEN,
    [string]$DisplayName = $env:COMPUTERNAME,
    [string]$DataDir = (Join-Path $env:USERPROFILE ".maccluster\worker"),
    [string]$CaCert = "",
    [int]$MaxConcurrent = 2,
    [string]$RepoRoot = ""
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
}

if ([string]::IsNullOrWhiteSpace($EnrollmentToken)) {
    $sec = Read-Host -Prompt "Enter MacCluster enrollment token" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
    try {
        $EnrollmentToken = [Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}

$argsList = @(
    "run", "maccluster-worker",
    "--coordinator-url", $CoordinatorUrl.TrimEnd("/"),
    "--data-dir", $DataDir,
    "--display-name", $DisplayName,
    "--max-concurrent", "$MaxConcurrent"
)
if ($CaCert) {
    $argsList += @("--ca-cert", $CaCert)
}
$argsList += "enroll"

Push-Location $RepoRoot
try {
    $env:MACCLUSTER_ENROLLMENT_TOKEN = $EnrollmentToken
    $venvExe = Join-Path $RepoRoot ".venv\Scripts\maccluster-worker.exe"
    if (Test-Path $venvExe) {
        $workerArgs = $argsList | Select-Object -Skip 2
        & $venvExe @workerArgs
    } else {
        & uv @argsList
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Worker enrollment failed (exit code $LASTEXITCODE)."
    }
    Write-Host "Enrolled '$DisplayName' with $CoordinatorUrl successfully." -ForegroundColor Green
}
finally {
    Remove-Item Env:\MACCLUSTER_ENROLLMENT_TOKEN -ErrorAction SilentlyContinue
    Pop-Location
}
