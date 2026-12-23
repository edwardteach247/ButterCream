<#
.SYNOPSIS
    Generates a single-boot combined `Tour-Explosion + 3x HighwayGlide` tour file from
    canonical `explosion.txt` and `highway_city_test.txt` (zero duplication / zero drift).
.DESCRIPTION
    Preserves the exact scene order needed for clean, cold asset-streaming coverage:
      1. `CURRENT` anchor scene (`keys_clear_noon`) FIRST so it stays in Leonida Keys.
      2. All `highway_city_test.txt` corridors NEXT (`vc_hwy_crosstown_30s`, `vc_hwy_beach_30s`,
         `vc_hwy_express_2x_30s`) so Vice City streams 100% cold before explosion chaos warms it.
      3. Remaining absolute-coord Vice City `explosion.txt` scenes LAST.
    Default output filename is `explosion_highway.txt` so `buttercream-bench.ps1` labels
    the run preset `tour-explosion_highway`.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutPath
)

$ErrorActionPreference = "Stop"
$toursDir = Join-Path $PSScriptRoot "tours"
$expPath = Join-Path $toursDir "explosion.txt"
$hwyPath = Join-Path $toursDir "highway_city_test.txt"

foreach ($p in @($expPath, $hwyPath)) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
        throw "Missing canonical tour file: $p"
    }
}

function Read-TourScenes([string]$Path) {
    @(Get-Content -LiteralPath $Path | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith("#") })
}

$expLines = Read-TourScenes $expPath
$hwyLines = Read-TourScenes $hwyPath
if ($expLines.Count -lt 2 -or $hwyLines.Count -lt 1) {
    throw "Unexpected tour contents: explosion=$($expLines.Count) lines, highway=$($hwyLines.Count) lines"
}

$anchor = @($expLines | Where-Object { ($_ -split "\|")[1].Trim().ToUpperInvariant() -eq "CURRENT" })
$expRest = @($expLines | Where-Object { ($_ -split "\|")[1].Trim().ToUpperInvariant() -ne "CURRENT" })
$ordered = @() + $anchor + $hwyLines + $expRest

$parent = Split-Path -Parent $OutPath
if ($parent) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }

$header = @(
    "# Auto-generated single-boot Tier 3 combined tour (scripts/bench/new-combined-tour.ps1)",
    "# Sources: explosion.txt ($($expLines.Count) scenes) + highway_city_test.txt ($($hwyLines.Count) scenes)",
    "# Order: CURRENT anchor -> cold HighwayGlide (3 speeds) -> Vice City explosion/glide scenes"
)
[IO.File]::WriteAllText($OutPath, (($header + $ordered) -join "`r`n") + "`r`n", [Text.UTF8Encoding]::new($false))
return (Resolve-Path -LiteralPath $OutPath).Path
