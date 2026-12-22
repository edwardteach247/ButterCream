<#
.SYNOPSIS
    Builds ButterCream's minimal freestanding no_std viper_bench.dll benchmark
    director (built on VIper Framework v0.3.12, GPL-3.0-or-later; retains
    KLVS and Z-ROX attributions) and stages it beside target\{release,diag,tracy,fast-rel,diag-fast}\viper\.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$benchDir = Join-Path $repoRoot "tools\viper-bench"

Push-Location $benchDir
try {
    Write-Host "Building viper_bench.dll (freestanding no_std, rust-lld)..."
    cargo build --release
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release failed in $benchDir (exit $LASTEXITCODE)"
    }
} finally {
    Pop-Location
}

$built = Join-Path $benchDir "target\x86_64-pc-windows-msvc\release\viper_bench.dll"
if (-not (Test-Path -LiteralPath $built)) {
    throw "Expected DLL not found: $built"
}

foreach ($prof in @("release", "diag", "tracy", "fast-rel", "diag-fast")) {
    $dstDir = Join-Path $repoRoot "target\$prof\viper"
    New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
    Copy-Item -LiteralPath $built -Destination (Join-Path $dstDir "viper_bench.dll") -Force
}

$info = Get-Item -LiteralPath $built
Write-Host ("Staged viper_bench.dll ({0:N0} bytes) into target\{{release,diag,tracy,fast-rel,diag-fast}}\viper\" -f $info.Length)
