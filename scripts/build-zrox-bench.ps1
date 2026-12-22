<#
.SYNOPSIS
    Builds ButterCream's minimal freestanding no_std zrox_bench.dll benchmark
    director (built on KLVS and Z-ROX, GPL-3.0-or-later) and stages it beside
    target\release\zrox\, target\diag\zrox\, and target\tracy\zrox\.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$benchDir = Join-Path $repoRoot "tools\zrox-bench"

Push-Location $benchDir
try {
    Write-Host "Building zrox_bench.dll (freestanding no_std, rust-lld)..."
    cargo build --release
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release failed in $benchDir (exit $LASTEXITCODE)"
    }
} finally {
    Pop-Location
}

$built = Join-Path $benchDir "target\x86_64-pc-windows-msvc\release\zrox_bench.dll"
if (-not (Test-Path -LiteralPath $built)) {
    throw "Expected DLL not found: $built"
}

foreach ($prof in @("release", "diag", "tracy", "fast-rel", "diag-fast")) {
    $dstDir = Join-Path $repoRoot "target\$prof\zrox"
    New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
    Copy-Item -LiteralPath $built -Destination (Join-Path $dstDir "zrox_bench.dll") -Force
}

$info = Get-Item -LiteralPath $built
Write-Host ("Staged zrox_bench.dll ({0:N0} bytes) into target\{{release,diag,tracy,fast-rel,diag-fast}}\zrox\" -f $info.Length)
