<#
.SYNOPSIS
    Tier 1 Fast Iteration Runner for ButterCream (~3-4 min per edit).
    Runs targeted crate unit tests, fast non-LTO incremental build (`fast-rel` and/or `diag-fast`),
    and the full `Tour-Explosion` stress test (`explosion.txt`: Keys + Vice City VIper bench car-spawn
    & explosion chaos + rain/night neon glide + Brickell glide + panorama) on the affected regime
    (+ optional CardTimes diagnostics & visual PNG capture).
    Never runs Fat-LTO or PGO (reserve those for Tier 2 / Tier 3 milestone gates).

.EXAMPLE
    # Quick CPU-bound Tour-Explosion stress test after a HLE / submission / lock edit:
    .\scripts\fast-iter.ps1 -Mode maxfps -Label submit-fix

    # Quick GPU-bound diagnostics + visual PNG capture on Tour-Explosion after a shader / RT / barrier edit:
    .\scripts\fast-iter.ps1 -Mode 1440p -Diag -CaptureWorld -Label rt-check

    # Compile + targeted crate unit tests only (no game launch, ~10-20s):
    .\scripts\fast-iter.ps1 -TestOnly

    # Quick Normal + Diag-Fast back-to-back check on Tour-Explosion:
    .\scripts\fast-iter.ps1 -Mode 1440p -Both -Label combo-check
#>
[CmdletBinding()]
param(
    [ValidateSet("maxfps", "1440p", "default")]
    [string]$Mode = "maxfps",

    [string]$Tour = "explosion",
    [string]$Label = "fast",
    [string[]]$Crates = @(),
    [switch]$Diag,
    [switch]$Both,
    [switch]$CaptureWorld,
    [switch]$FastPlay,
    [switch]$TestOnly,
    [switch]$AllTests,
    [switch]$SkipTests,
    [switch]$SkipBuild,
    [string]$CacheDir = "",
    [string]$OutRoot = $(if ($env:BUTTERCREAM_ROOT) { Join-Path $env:BUTTERCREAM_ROOT "runs\buttercream-fast-iter" } else { Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) "runs\buttercream-fast-iter" }),
    [hashtable]$ExtraEnv = @{}
)

$ErrorActionPreference = "Stop"
$swTotal = [System.Diagnostics.Stopwatch]::StartNew()
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Sync-FastRuntimeDlls([string]$ProfileName) {
    $seedSrc = Join-Path $repoRoot "target\release"
    $binDir = Join-Path $repoRoot ("target\" + $ProfileName)
    if (-not (Test-Path -LiteralPath $binDir -PathType Container)) { return }
    if (-not (Test-Path -LiteralPath $seedSrc -PathType Container)) { return }

    foreach ($sub in @("D3D12", "fsr", "viper")) {
        $srcSub = Join-Path $seedSrc $sub
        $dstSub = Join-Path $binDir $sub
        if ($srcSub -and (Test-Path -LiteralPath $srcSub -PathType Container)) {
            if ($sub -eq "viper" -or -not (Test-Path -LiteralPath $dstSub)) {
                Copy-Item -LiteralPath $srcSub -Destination $dstSub -Recurse -Force
            }
        }
    }
    $srTarget = Join-Path $repoRoot "target\shader-replace"
    $srDst = Join-Path $binDir "shader-replace"
    if (Test-Path -LiteralPath $srTarget -PathType Container) {
        $needLink = $true
        if (Test-Path -LiteralPath $srDst) {
            $item = Get-Item -LiteralPath $srDst -Force
            if ($item.LinkType -eq "Junction" -and ($item.Target -contains $srTarget)) {
                $needLink = $false
            } else {
                Remove-Item -LiteralPath $srDst -Recurse -Force
            }
        }
        if ($needLink) {
            cmd.exe /c "mklink /J `"$srDst`" `"$srTarget`"" | Out-Null
        }
    }
    foreach ($pat in @("nvngx_*.dll", "sl.*.dll", "dxcompiler.dll", "dxil.dll", "SDL3.dll")) {
        Get-ChildItem -LiteralPath $seedSrc -Filter $pat -File -ErrorAction SilentlyContinue | ForEach-Object {
            $dstDll = Join-Path $binDir $_.Name
            if (-not (Test-Path -LiteralPath $dstDll -PathType Leaf)) {
                Copy-Item -LiteralPath $_.FullName -Destination $dstDll -Force
            }
        }
    }
}

function Get-ChangedCrates {
    $detected = New-Object System.Collections.Generic.HashSet[string]
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $lines = & git -c safe.directory=* -C $repoRoot status --porcelain 2>$null
        foreach ($line in $lines) {
            if ($line -match '^\s*\S+\s+(.+)$') {
                $rel = $Matches[1].Trim().Trim('"')
                if ($rel -match '^crates/([^/]+)/') { [void]$detected.Add($Matches[1]) }
                elseif ($rel -match '^apps/([^/]+)/') { [void]$detected.Add($Matches[1]) }
            }
        }
    } catch {} finally {
        $ErrorActionPreference = $prevEap
    }
    return @($detected)
}

Push-Location -LiteralPath $repoRoot
try {
    $buildFastRel = (-not $Diag) -or $Both
    $buildDiagFast = $Diag -or $Both
    $profList = @()
    if ($buildFastRel) { $profList += "fast-rel" }
    if ($buildDiagFast) { $profList += "diag-fast" }

    Write-Host "======================================================================" -ForegroundColor Cyan
    Write-Host ("  ButterCream Tier 1 Fast Iteration  |  Mode=$Mode  Tour=$Tour") -ForegroundColor Cyan
    Write-Host ("  Profiles: $($profList -join ', ')  (no LTO, no PGO, incremental=true)") -ForegroundColor Gray
    Write-Host "======================================================================" -ForegroundColor Cyan

    # [1/3] Targeted unit tests
    if (-not $SkipTests) {
        $swTest = [System.Diagnostics.Stopwatch]::StartNew()
        if ($AllTests) {
            Write-Host "[1/3] Running full workspace unit tests (--lib)..." -ForegroundColor Cyan
            & cargo test --workspace --lib
            if ($LASTEXITCODE -ne 0) { throw "Workspace unit tests failed (exit $LASTEXITCODE)." }
        } else {
            $targetCrates = if ($Crates -and $Crates.Count -gt 0) {
                $Crates
            } else {
                $auto = Get-ChangedCrates
                if ($auto.Count -gt 0) { $auto } else { @("larp-gpu") }
            }
            Write-Host ("[1/3] Running targeted unit tests for: " + ($targetCrates -join ", ")) -ForegroundColor Cyan
            $testArgs = @("test", "--lib")
            foreach ($c in $targetCrates) { $testArgs += @("-p", $c) }
            & cargo @testArgs
            if ($LASTEXITCODE -ne 0) { throw "Targeted unit tests failed (exit $LASTEXITCODE)." }
        }
        Write-Host ("  [OK] Unit tests passed in {0:N1}s" -f $swTest.Elapsed.TotalSeconds) -ForegroundColor Green
    } else {
        Write-Host "[1/3] Skipping unit tests (-SkipTests)." -ForegroundColor DarkGray
    }

    # [2/3] Fast incremental non-LTO build(s)
    if (-not $SkipBuild) {
        $swBuild = [System.Diagnostics.Stopwatch]::StartNew()
        if ($buildFastRel) {
            Write-Host "[2/3] Building fast-rel (incremental, lto=false, cgu=16)..." -ForegroundColor Cyan
            & cargo build --profile fast-rel -p larp
            if ($LASTEXITCODE -ne 0) { throw "fast-rel build failed (exit $LASTEXITCODE)." }
            Sync-FastRuntimeDlls "fast-rel"
        }
        if ($buildDiagFast) {
            Write-Host "[2/3] Building diag-fast (incremental, lto=false, cgu=16, --features diagnostics)..." -ForegroundColor Cyan
            & cargo build --profile diag-fast -p larp --features diagnostics
            if ($LASTEXITCODE -ne 0) { throw "diag-fast build failed (exit $LASTEXITCODE)." }
            Sync-FastRuntimeDlls "diag-fast"
        }
        Write-Host ("  [OK] Fast build(s) ready in {0:N1}s" -f $swBuild.Elapsed.TotalSeconds) -ForegroundColor Green
    } else {
        foreach ($p in $profList) { Sync-FastRuntimeDlls $p }
        Write-Host "[2/3] Skipping build (-SkipBuild)." -ForegroundColor DarkGray
    }

    if ($TestOnly) {
        Write-Host ""
        Write-Host ("Tier 1 -TestOnly complete in {0:N1}s." -f $swTotal.Elapsed.TotalSeconds) -ForegroundColor Green
        exit 0
    }

    # [3/3] Quick single-regime live Tour-Explosion + optional diagnostics run
    New-Item -ItemType Directory -Path $OutRoot -Force | Out-Null
    $benchScript = Join-Path $repoRoot "scripts\bench\buttercreme-bench.ps1"
    $analyzerPy = Join-Path $repoRoot "scripts\profile\analyze_profile.py"
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCmd) { $pythonCmd = Get-Command py -ErrorAction SilentlyContinue }

    $runEnv = @{
        LARP_WARM = "used_only"
    }
    if (-not [string]::IsNullOrWhiteSpace($CacheDir)) {
        New-Item -ItemType Directory -Path $CacheDir -Force | Out-Null
        $runEnv["LARP_CACHE_DIR"] = $CacheDir
    }
    if ($FastPlay) {
        $runEnv["LARP_FAST_PLAY"] = "1"
        $runEnv["LARP_FAST_PLAY_BASE"] = "512"
    }
    foreach ($k in $ExtraEnv.Keys) { $runEnv[$k] = [string]$ExtraEnv[$k] }

    foreach ($prof in $profList) {
        $swRun = [System.Diagnostics.Stopwatch]::StartNew()
        $runLabel = "$Label-$prof"
        Write-Host ("[3/3] Running quick live test: profile=$prof mode=$Mode tour=$Tour label=$runLabel ...") -ForegroundColor Cyan
        $benchParams = @{
            Tour         = $Tour
            Profile      = $prof
            Mode         = $Mode
            Cycle        = 0
            Label        = $runLabel
            OutRoot      = $OutRoot
            ExtraEnv     = $runEnv
            CaptureWorld = [bool]$CaptureWorld
        }
        & $benchScript @benchParams
        if ($LASTEXITCODE -ne 0) { throw "Quick smoke run ($prof) failed with exit code $LASTEXITCODE." }

        $latestDir = Get-ChildItem -LiteralPath $OutRoot -Directory -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
        Write-Host ("  [OK] $prof smoke run finished in {0:N1}s -> $($latestDir.FullName)" -f $swRun.Elapsed.TotalSeconds) -ForegroundColor Green

        if ($prof -eq "diag-fast" -and $latestDir -and $pythonCmd -and (Test-Path -LiteralPath $analyzerPy -PathType Leaf)) {
            $stderrLog = Join-Path $latestDir.FullName "stderr.log"
            $diagSummary = Join-Path $latestDir.FullName "diag_cardtimes_summary.md"
            if (Test-Path -LiteralPath $stderrLog -PathType Leaf) {
                $prevEap = $ErrorActionPreference
                $ErrorActionPreference = "Continue"
                try {
                    & $pythonCmd.Source $analyzerPy --title "Tier1 $runLabel ($Mode)" --cardtimes-log $stderrLog --out $diagSummary | Out-Null
                    if (Test-Path -LiteralPath $diagSummary -PathType Leaf) {
                        Write-Host "  [OK] Diagnostics summary: $diagSummary" -ForegroundColor Yellow
                    }
                } catch {} finally {
                    $ErrorActionPreference = $prevEap
                }
            }
        }
    }

    Write-Host ""
    Write-Host "======================================================================" -ForegroundColor Green
    Write-Host ("  Tier 1 Fast Iteration PASSED in {0:N1}s!" -f $swTotal.Elapsed.TotalSeconds) -ForegroundColor Green
    Write-Host "  (Reserve Fat-LTO + PGO [scripts\build-pgo.ps1] for Tier 3 milestones.)" -ForegroundColor Gray
    Write-Host "======================================================================" -ForegroundColor Green
} finally {
    Pop-Location
}
