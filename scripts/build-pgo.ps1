<#
.SYNOPSIS
    2-Stage (or optional 3-Stage CS-PGO) LLVM Profile-Guided Optimization (PGO) + lld-link call-graph sort pipeline for ButterCream.
.DESCRIPTION
    Stage 1 compiles an instrumented release binary (`lto="thin"`, `codegen-units=16`, `--cfg larp_pgo_gen`)
    so cross-crate inlining and CFG hashes stay closely aligned with Stage 2 while keeping Stage 1
    parallel and fast, and `bench_ipc` explicitly flushes `__llvm_profile_write_file()` before
    `std::process::exit(0)` on Windows. Training runs execute `tour-explosion_highway` (single-boot 8 scenes:
    `keys_clear_noon` -> 3x cold `HighwayGlide` [`63.5 / 75.5 / 151.0 m/s`] -> 4x Vice City explosion chaos)
    across `maxfps144`, `1440p`, and `infgpu` (CPU-bound hot paths + full multi-biome city tour + high-speed
    asset streaming + viper_bench vehicle-spawn & explosion chaos) against an isolated `LARP_CACHE_DIR`. `llvm-profdata merge` combines all `.profraw` files
    into `merged.profdata`. Optional `-ContextSensitive` (`-CsPgo`) adds Stage 1b LLVM CS-PGO instrumentation
    via `lld-link` `/lto-cs-profile-generate` -> train -> `llvm-profdata merge` -> `/lto-cs-profile-file:<cs-merged.profdata>`.
    Stage 2 compiles the final PGO + `x86-64-v3` release binary (default `lto="thin"`, `codegen-units=16`,
    `-HotCallsiteThreshold 0` — proven V6/V7 uProf `inst_access` winner), linking with MSVC `link.exe` by
    default (`V7-A1` uProf `inst_access` proved `lld-link /call-graph-profile-sort` regressed `IC_MISSES`
    `43.40 -> 47.07 PTI` and `execute_indirect` OpCache miss `80.0% -> 90.0%`). Pass opt-in `-UseLld`
    (with optional `-ContextSensitive`) for `lld-link` / CS-PGO experiments; opt-in `-Stage2Lto fat`,
    `-Stage2Cgu <n>`, and `-HotCallsiteThreshold <n>` for LTO/inliner A/B.
.EXAMPLE
    .\scripts\build-pgo.ps1
.EXAMPLE
    .\scripts\build-pgo.ps1 -SkipTrain
.EXAMPLE
    .\scripts\build-pgo.ps1 -ContextSensitive
.EXAMPLE
    .\scripts\build-pgo.ps1 -SkipTrain -UseMsvcLink -Stage2Lto thin -Stage2Cgu 1 -HotCallsiteThreshold 750
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$PgoDir = '',
    [string]$TrainOutRoot = '',
    [string]$CacheDir = $(Join-Path $env:LOCALAPPDATA 'larp\cache'),
    [string]$WarmMode = 'used_only',
    [ValidateSet('fat', 'thin')]
    [string]$Stage2Lto = 'thin',
    [ValidateRange(1, 256)]
    [int]$Stage2Cgu = 16,
    [ValidateRange(0, 100000)]
    [int]$HotCallsiteThreshold = 0,
    [switch]$UseLld,
    [switch]$UseMsvcLink,
    [Alias('CsPgo')]
    [switch]$ContextSensitive,
    [switch]$SkipTrain,
    [switch]$NoPgoWarmReset,
    [switch]$AllowBgGfxPending,
    [ValidateRange(0.0, 100.0)]
    [double]$MaxPgoMismatchPct = 5.0,
    [switch]$AllowPgoMismatch,
    [string]$GuestExe = $(if ($env:LARP_GAME_DIR) { Join-Path $env:LARP_GAME_DIR 'game_scarlett_master.exe' } else { '' }),
    [string]$BoltOutExe = '',
    [switch]$BoltHostExe,
    [switch]$SkipGuestBolt,
    [string]$HostBoltOutExe = '',
    [string]$BoltUProfSessionDir = '',
    [string]$BoltEtlPath = '',
    [string[]]$BoltProfilePath = @(),
    [ValidateRange(1, 16)]
    [int]$BoltHotBudgetMb = 4,
    [ValidateRange(0, 16)]
    [int]$HostBoltHotBudgetMb = 0,
    [ValidateSet('auto', 'flat', 'etw-stackwalk', 'uprof-css')]
    [string]$BoltSource = 'auto',
    [switch]$SkipBolt,
    [switch]$RequireBolt,
    [switch]$AlsoBuildDiag,
    [switch]$AlsoBuildDiagAndTracy
)

$ErrorActionPreference = 'Stop'
$isWhatIf = [bool]$WhatIfPreference
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workspaceRoot = if ($env:BUTTERCREAM_ROOT) {
    $env:BUTTERCREAM_ROOT
} else {
    $p1 = Split-Path $repoRoot -Parent
    if ($p1 -and (Split-Path -Leaf $p1) -ieq 'worktrees') {
        $p2 = Split-Path $p1 -Parent
        if ($p2 -and (Split-Path -Leaf $p2) -ieq 'runs') { Split-Path $p2 -Parent } else { $p1 }
    } else {
        $p1
    }
}
if (-not $PgoDir) { $PgoDir = Join-Path $workspaceRoot 'runs\ButterCream\pgo-data' }
if (-not $TrainOutRoot) { $TrainOutRoot = Join-Path $workspaceRoot 'runs\ButterCream\pgo-train-runs' }
$sep = [char]0x1f
$prevDxc = [Environment]::GetEnvironmentVariable('DXC', 'Process')
$prevLto = [Environment]::GetEnvironmentVariable('CARGO_PROFILE_RELEASE_LTO', 'Process')
$prevCgu = [Environment]::GetEnvironmentVariable('CARGO_PROFILE_RELEASE_CODEGEN_UNITS', 'Process')
$prevRustcBootstrap = [Environment]::GetEnvironmentVariable('RUSTC_BOOTSTRAP', 'Process')
[Environment]::SetEnvironmentVariable('DXC', $null, 'Process')
# Clear RUSTC_BOOTSTRAP across all stages so crates like `anyhow` compile identically
# between Stage 1 and Stage 2 (`S-11`, `119-tempo ecb2fce`: mismatch drops PGO counts).
[Environment]::SetEnvironmentVariable('RUSTC_BOOTSTRAP', $null, 'Process')
$remapFlags = @(
    "--remap-path-prefix=$($env:USERPROFILE)=~",
    "--remap-path-prefix=$repoRoot=/src"
)

function Assert-PgoSymbolMatch {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [AllowEmptyCollection()]
        [string[]]$LogLines,
        [string]$ProfDataPath = '',
        [string]$ProfDataTool = '',
        [string[]]$HotPrefixes = @('larp_gpu', 'larp_hle', 'larp_shader'),
        [ValidateRange(0.0, 100.0)]
        [double]$MaxPgoMismatchPct = 5.0,
        [switch]$AllowPgoMismatch
    )

    $totalFuncs = 0
    $matchedFuncs = 0
    $mismatchedFuncs = 0
    $discardedFuncs = 0
    $sawAggregateMatch = $false
    $sawAggregateBad = $false
    $sawExplicitHotMatchLine = $false

    $hotMatched = @{}
    $hotBad = @{}
    $hotPatterns = @{}
    foreach ($prefix in $HotPrefixes) {
        $hotMatched[$prefix] = 0
        $hotBad[$prefix] = 0
        $escaped = [regex]::Escape($prefix) -replace '_', '[_-]?'
        $hotPatterns[$prefix] = "(?i)$escaped"
    }

    foreach ($raw in $LogLines) {
        if ($null -eq $raw) { continue }
        $line = [string]$raw
        if ([string]::IsNullOrWhiteSpace($line)) { continue }

        # Aggregate MSVC link.exe /USEPROFILE summary lines (check negative wording first
        # so "were not compiled with profile data" never registers as a positive match).
        if ($line -match '(?i)\b(\d+)\s+of\s+(\d+)\s+functions?\b.*\b(?:were\s+not\s+compiled|mismatched|discarded|ignored|no\s+profile)\b') {
            $b = [int]$Matches[1]
            $t = [int]$Matches[2]
            if ($t -gt $totalFuncs) { $totalFuncs = $t }
            if ($line -match '(?i)\b(?:discarded|no\s+profile|not\s+compiled)\b') {
                $discardedFuncs += $b
            } else {
                $mismatchedFuncs += $b
            }
            $sawAggregateBad = $true
        } elseif ($line -match '(?i)\b(\d+)\s+of\s+(\d+)\s+functions?\b.*\b(?:compiled\s+with\s+(?:profile|pgo)|matched|optimized)\b') {
            $m = [int]$Matches[1]
            $t = [int]$Matches[2]
            if ($t -gt $totalFuncs) { $totalFuncs = $t }
            if ($m -gt $matchedFuncs) { $matchedFuncs = $m }
            $sawAggregateMatch = $true
        }

        # Aggregate LLVM/rustc -C profile-use summary lines.
        if ($line -match '(?i)\bof\s+(\d+)\s+functions?,\s+(\d+)\s+have\s+(mismatched|no)\s+data\b') {
            $t = [int]$Matches[1]
            $b = [int]$Matches[2]
            if ($t -gt $totalFuncs) { $totalFuncs = $t }
            if ($Matches[3] -match '(?i)^no$') {
                $discardedFuncs += $b
            } else {
                $mismatchedFuncs += $b
            }
            $sawAggregateBad = $true
        }

        # Structured key=value or key: value lines (link wrappers / diagnostics).
        if ($line -match '(?i)\bmatched\s*[:=]\s*(\d+)\b') {
            $matchedFuncs = [Math]::Max($matchedFuncs, [int]$Matches[1])
            $sawAggregateMatch = $true
        }
        if ($line -match '(?i)\bmismatched\s*[:=]\s*(\d+)\b') {
            $mismatchedFuncs = [Math]::Max($mismatchedFuncs, [int]$Matches[1])
            $sawAggregateBad = $true
        }
        if ($line -match '(?i)\bdiscarded\s*[:=]\s*(\d+)\b') {
            $discardedFuncs = [Math]::Max($discardedFuncs, [int]$Matches[1])
            $sawAggregateBad = $true
        }
        if ($line -match '(?i)\btotal\s*[:=]\s*(\d+)\b') {
            $totalFuncs = [Math]::Max($totalFuncs, [int]$Matches[1])
        }

        # Function-level match / mismatch / discard records (especially hot crates).
        $isBadLine = $line -match '(?i)\b(?:mismatched|discarded|ignored|no\s+profile\s+data|does\s+not\s+match|hash\s+mismatch|cfg\s+mismatch|PG0188|PG0190)\b'
        $isMatchLine = (-not $isBadLine) -and ($line -match '(?i)\b(?:matched|applied|compiled\s+with\s+profile|profile\s+hit|useprofile.*using)\b')
        $isFuncSummary = $line -match '(?i)\bof\s+\d+\s+functions?\b|\bmatched\s*[:=]|\bmismatched\s*[:=]|\bdiscarded\s*[:=]'

        if ($isBadLine -and -not $isFuncSummary) {
            $sawBadHot = $false
            foreach ($prefix in $HotPrefixes) {
                if ($line -match $hotPatterns[$prefix]) {
                    $hotBad[$prefix]++
                    $sawBadHot = $true
                }
            }
            if (-not $sawAggregateBad -and ($sawBadHot -or $line -match '(?i)\bfunction\b|::|!')) {
                if ($line -match '(?i)\b(?:discarded|no\s+profile\s+data)\b') {
                    $discardedFuncs++
                } else {
                    $mismatchedFuncs++
                }
            }
        } elseif ($isMatchLine -and -not $isFuncSummary) {
            foreach ($prefix in $HotPrefixes) {
                if ($line -match $hotPatterns[$prefix]) {
                    $hotMatched[$prefix]++
                    $sawExplicitHotMatchLine = $true
                }
            }
        }
    }

    $badTotal = $mismatchedFuncs + $discardedFuncs
    $hotMatchedTotal = 0
    foreach ($prefix in $HotPrefixes) { $hotMatchedTotal += $hotMatched[$prefix] }

    # When link.exe /USEPROFILE or LLVM profile-use succeeds silently without printing
    # every matched symbol name (or emits only mismatch warnings without an aggregate
    # total), inspect `llvm-profdata show --topn=200` to obtain both the true total
    # function denominator (`Total functions: N`) and hot-crate coverage.
    $explicitZeroMatch = $sawAggregateMatch -and ($matchedFuncs -eq 0)
    $needProfShow = ($hotMatchedTotal -eq 0 -and -not $explicitZeroMatch -and -not $sawExplicitHotMatchLine) -or ($totalFuncs -eq 0 -and -not $sawAggregateMatch)
    if ($needProfShow -and $ProfDataPath -and $ProfDataTool) {
        if ((Test-Path -LiteralPath $ProfDataPath -PathType Leaf) -and (Test-Path -LiteralPath $ProfDataTool -PathType Leaf)) {
            $prevEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                $topLines = @(& $ProfDataTool show --topn=200 $ProfDataPath 2>&1 | ForEach-Object { [string]$_ })
                $topExit = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = $prevEap
            }
            if ($topExit -eq 0) {
                foreach ($tline in $topLines) {
                    if ($totalFuncs -eq 0 -and $tline -match '(?i)^\s*Total\s+functions\s*:\s*(\d+)\b') {
                        $totalFuncs = [int]$Matches[1]
                    }
                    if ($hotMatchedTotal -eq 0 -and -not $explicitZeroMatch -and -not $sawExplicitHotMatchLine) {
                        foreach ($prefix in $HotPrefixes) {
                            if ($tline -match $hotPatterns[$prefix]) {
                                $hotMatched[$prefix]++
                            }
                        }
                    }
                }
                if ($hotMatchedTotal -eq 0) {
                    foreach ($prefix in $HotPrefixes) { $hotMatchedTotal += $hotMatched[$prefix] }
                }
            }
        }
    }

    if ($totalFuncs -eq 0) {
        $totalFuncs = $matchedFuncs + $badTotal
    } elseif (-not $sawAggregateMatch -and $matchedFuncs -eq 0 -and $totalFuncs -ge $badTotal) {
        $matchedFuncs = $totalFuncs - $badTotal
    }

    $mismatchPct = if ($totalFuncs -gt 0) {
        [math]::Round((100.0 * $badTotal) / $totalFuncs, 3)
    } else {
        0.0
    }

    $breakdown = ($HotPrefixes | ForEach-Object { "${_}=$($hotMatched[$_])/$($hotBad[$_])" }) -join ', '
    Write-Host "[pgo-verify] total=$totalFuncs matched=$matchedFuncs mismatched=$mismatchedFuncs discarded=$discardedFuncs mismatch_pct=${mismatchPct}% max=${MaxPgoMismatchPct}% | hot(ok/bad): $breakdown"

    $failures = New-Object System.Collections.Generic.List[string]
    if ($totalFuncs -eq 0) {
        $failures.Add("PGO profile reported 0 total functions (empty/corrupt profdata or missing profile-use feedback).")
    }
    if ($explicitZeroMatch) {
        $failures.Add("PGO symbol match reported 0 matched functions (mismatched=$mismatchedFuncs, discarded=$discardedFuncs).")
    }
    if ($hotMatchedTotal -eq 0) {
        $failures.Add("0 hot functions matched across prefixes ($($HotPrefixes -join ', ')).")
    } else {
        foreach ($prefix in $HotPrefixes) {
            if ($hotMatched[$prefix] -eq 0) {
                Write-Warning "[pgo-verify] 0 hot functions matched for prefix '$prefix' (bad=$($hotBad[$prefix]))."
            }
        }
    }
    if ($mismatchPct -gt $MaxPgoMismatchPct) {
        $failures.Add("PGO mismatch ratio ${mismatchPct}% exceeds -MaxPgoMismatchPct ${MaxPgoMismatchPct}% (mismatched=$mismatchedFuncs, discarded=$discardedFuncs, total=$totalFuncs).")
    }

    $passed = ($failures.Count -eq 0)
    $result = [pscustomobject]@{
        Passed          = $passed
        TotalFuncs      = $totalFuncs
        MatchedFuncs    = $matchedFuncs
        MismatchedFuncs = $mismatchedFuncs
        DiscardedFuncs  = $discardedFuncs
        MismatchPct     = $mismatchPct
        MaxMismatchPct  = $MaxPgoMismatchPct
        HotMatchedTotal = $hotMatchedTotal
        HotMatched      = $hotMatched
        HotMismatched   = $hotBad
        Failures        = @($failures)
    }

    if (-not $passed) {
        $msg = "Assert-PgoSymbolMatch failed: $($failures -join ' | ')"
        if ($AllowPgoMismatch) {
            Write-Warning "$msg (continuing because -AllowPgoMismatch was specified)"
        } else {
            throw $msg
        }
    }
    return $result
}

function Ensure-ReleaseAgilitySdk {
    param([Parameter(Mandatory = $true)][string]$RepoRoot)
    $relD3d = Join-Path $RepoRoot 'target\release\D3D12'
    $relCore = Join-Path $relD3d 'D3D12Core.dll'
    if (Test-Path -LiteralPath $relCore -PathType Leaf) {
        return
    }
    $sources = @(
        (Join-Path $RepoRoot 'target\fast-rel\D3D12'),
        (Join-Path $RepoRoot 'target\diag-fast\D3D12'),
        (Join-Path $RepoRoot 'target\tracy\D3D12')
    )
    foreach ($src in $sources) {
        $srcCore = Join-Path $src 'D3D12Core.dll'
        if (Test-Path -LiteralPath $srcCore -PathType Leaf) {
            New-Item -ItemType Directory -Path $relD3d -Force | Out-Null
            Copy-Item -Path (Join-Path $src '*') -Destination $relD3d -Force
            Write-Host "[build-pgo] Staged Agility SDK D3D12\D3D12Core.dll into '$relD3d' from '$src'."
            return
        }
    }
    throw "Missing Agility SDK '$relCore' and no sibling target\*\D3D12\D3D12Core.dll found. Refusing to train/ship PGO on inbox Windows SDK 616 (byteviews=false)."
}

function Assert-PgoSteadyHoldReset {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][string]$TrainOutRoot,
        [Parameter(Mandatory = $true)][string]$StageTag,
        [bool]$WarmResetEnabled = $true,
        [datetime]$SinceUtc = [datetime]::MinValue,
        [int]$ExpectedRuns = 3,
        [bool]$RequireBgGfxZero = $true,
        [switch]$AllowRelaxed
    )

    $resetHits = 0
    $steadyHits = 0
    $bgBarrierRuns = 0
    $bgNonZeroRuns = New-Object System.Collections.Generic.List[string]
    $bgTimedOutRuns = New-Object System.Collections.Generic.List[string]
    $checkedDirs = New-Object System.Collections.Generic.List[string]

    if (Test-Path -LiteralPath $TrainOutRoot -PathType Container) {
        $runDirs = @(Get-ChildItem -LiteralPath $TrainOutRoot -Directory -ErrorAction SilentlyContinue |
            Where-Object {
                ($_.Name -like "*$StageTag*") -and
                ($SinceUtc -eq [datetime]::MinValue -or $_.LastWriteTimeUtc -ge $SinceUtc.AddSeconds(-2))
            } |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First ([Math]::Max($ExpectedRuns, 6)))
        foreach ($d in $runDirs) {
            $checkedDirs.Add($d.Name)
            $logs = @(Get-ChildItem -LiteralPath $d.FullName -File -Include 'stderr.log','buttercreme.log','larp.log','stdout.log' -ErrorAction SilentlyContinue)
            $dirSawReset = $false
            $dirSawSteady = $false
            $dirBgVal = $null
            $dirBgTimedOut = $false
            foreach ($lf in $logs) {
                $matchesReset = @(Select-String -LiteralPath $lf.FullName -Pattern 'pgo: reset LLVM profile counters' -ErrorAction SilentlyContinue)
                if ($matchesReset.Count -gt 0) { $dirSawReset = $true }
                $matchesSteady = @(Select-String -LiteralPath $lf.FullName -Pattern 'steady_hold.*pgo: reset LLVM profile counters|pgo: reset LLVM profile counters.*steady_hold|reason="steady_hold"' -ErrorAction SilentlyContinue)
                if ($matchesSteady.Count -gt 0) { $dirSawSteady = $true }
                $bgLines = @(Select-String -LiteralPath $lf.FullName -Pattern 'bg_gfx_pending_at_measure_start' -ErrorAction SilentlyContinue)
                foreach ($bgl in $bgLines) {
                    $cleanLine = [regex]::Replace([string]$bgl.Line, '\x1b\[[0-9;]*m', '')
                    if ($cleanLine -match 'bg_gfx_pending_at_measure_start=(\d+)') {
                        $dirBgVal = [int]$Matches[1]
                    }
                    if ($cleanLine -match 'timed_out=true') {
                        $dirBgTimedOut = $true
                    }
                }
            }
            if ($dirSawReset) { $resetHits++ }
            if ($dirSawSteady) { $steadyHits++ }
            if ($null -ne $dirBgVal) {
                $bgBarrierRuns++
                if ($dirBgVal -gt 0) {
                    $bgNonZeroRuns.Add("$($d.Name)(bg_gfx=$dirBgVal)")
                }
            }
            if ($dirBgTimedOut) {
                $bgTimedOutRuns.Add($d.Name)
            }
        }
    }

    Write-Host ("[pgo-verify] {0} SteadyHold+BG_GFX gate: runs={1}/{2} | reset_runs={3} (steady_hold={4}, enabled={5}) | bg_gfx_barrier_runs={6} non_zero={7} timed_out={8}" -f `
        $StageTag, $checkedDirs.Count, $ExpectedRuns, $resetHits, $steadyHits, $WarmResetEnabled, $bgBarrierRuns, $bgNonZeroRuns.Count, $bgTimedOutRuns.Count)

    $failures = New-Object System.Collections.Generic.List[string]
    if ($WarmResetEnabled -and $resetHits -lt $ExpectedRuns) {
        $failures.Add("${StageTag}: expected >=$ExpectedRuns training run(s) with 'pgo: reset LLVM profile counters' (got $resetHits across $($checkedDirs.Count) run(s); verify --cfg larp_pgo_gen + SteadyHold reached).")
    }
    if ($RequireBgGfxZero) {
        if ($bgNonZeroRuns.Count -gt 0) {
            $failures.Add("${StageTag}: BG_GFX != 0 at measure start in $($bgNonZeroRuns -join ', ') (LARP_BENCH_WAIT_BG_PSO=1 violated).")
        }
        if ($bgTimedOutRuns.Count -gt 0) {
            $failures.Add("${StageTag}: BG_GFX warmup barrier timed out in $($bgTimedOutRuns -join ', ').")
        }
        if ($checkedDirs.Count -gt 0 -and $bgBarrierRuns -eq 0) {
            $failures.Add("${StageTag}: no 'bg_gfx_pending_at_measure_start=0' barrier log found across $($checkedDirs.Count) training run(s).")
        }
    }

    $passed = ($failures.Count -eq 0)
    $result = [pscustomobject]@{
        Checked           = $true
        Passed            = $passed
        CheckedRuns       = $checkedDirs.Count
        ExpectedRuns      = $ExpectedRuns
        ResetHits         = $resetHits
        SteadyHoldHits    = $steadyHits
        BgGfxBarrierRuns  = $bgBarrierRuns
        BgGfxNonZeroRuns  = @($bgNonZeroRuns)
        BgGfxTimedOutRuns = @($bgTimedOutRuns)
        Failures          = @($failures)
    }

    if (-not $passed) {
        $msg = "Assert-PgoSteadyHoldReset failed: $($failures -join ' | ')"
        if ($AllowRelaxed) {
            Write-Warning "$msg (continuing because relaxation switch was specified)"
        } else {
            throw $msg
        }
    }
    return $result
}

function Invoke-PgoTrainTours {
    param(
        [Parameter(Mandatory = $true)][string]$StageTag,
        [Parameter(Mandatory = $true)][string]$BenchScript,
        [Parameter(Mandatory = $true)][string]$CombinedTour,
        [Parameter(Mandatory = $true)][string]$ProfPat,
        [Parameter(Mandatory = $true)][string]$CacheDir,
        [Parameter(Mandatory = $true)][string]$WarmMode,
        [Parameter(Mandatory = $true)][string]$TrainOutRoot,
        [bool]$WarmResetEnabled = $true,
        [bool]$RequireBgGfxZero = $true,
        [switch]$AllowRelaxed
    )

    $resetVal = if ($WarmResetEnabled) { '1' } else { '0' }
    $stageStartedUtc = (Get-Date).ToUniversalTime()
    Write-Host "[build-pgo] ${StageTag} Training 1/3: tour-explosion_highway maxfps (144 Hz, SteadyHold reset=$resetVal, BG_GFX wait=1)..."
    & $BenchScript -Tour $CombinedTour -Profile release -Mode maxfps -Cycle 0 -Label "$StageTag-explosion-hwy-maxfps144" -OutRoot $TrainOutRoot -ExtraEnv @{
        LARP_CACHE_DIR            = $CacheDir
        LARP_WARM                 = $WarmMode
        LARP_FRAME_RATE           = '144'
        LARP_PGO_RESET_AFTER_WARM = $resetVal
        LARP_BENCH_WAIT_BG_PSO    = '1'
        LLVM_PROFILE_FILE         = $ProfPat
    }
    if ($LASTEXITCODE -ne 0) { throw "$StageTag training tour 1 failed (exit $LASTEXITCODE)." }

    Write-Host "[build-pgo] ${StageTag} Training 2/3: tour-explosion_highway 1440p (SteadyHold reset=$resetVal, BG_GFX wait=1)..."
    & $BenchScript -Tour $CombinedTour -Profile release -Mode 1440p -Cycle 0 -Label "$StageTag-explosion-hwy-1440p" -OutRoot $TrainOutRoot -ExtraEnv @{
        LARP_CACHE_DIR            = $CacheDir
        LARP_WARM                 = $WarmMode
        LARP_PGO_RESET_AFTER_WARM = $resetVal
        LARP_BENCH_WAIT_BG_PSO    = '1'
        LLVM_PROFILE_FILE         = $ProfPat
    }
    if ($LASTEXITCODE -ne 0) { throw "$StageTag training tour 2 failed (exit $LASTEXITCODE)." }

    Write-Host "[build-pgo] ${StageTag} Training 3/3: tour-explosion_highway infgpu (CPU-bound + streaming, SteadyHold reset=$resetVal, BG_GFX wait=1)..."
    & $BenchScript -Tour $CombinedTour -Profile release -Mode infgpu -Cycle 0 -Label "$StageTag-explosion-hwy-infgpu" -OutRoot $TrainOutRoot -ExtraEnv @{
        LARP_CACHE_DIR            = $CacheDir
        LARP_WARM                 = $WarmMode
        LARP_PGO_RESET_AFTER_WARM = $resetVal
        LARP_BENCH_WAIT_BG_PSO    = '1'
        LLVM_PROFILE_FILE         = $ProfPat
    }
    if ($LASTEXITCODE -ne 0) { throw "$StageTag training tour 3 failed (exit $LASTEXITCODE)." }

    return (Assert-PgoSteadyHoldReset -TrainOutRoot $TrainOutRoot -StageTag $StageTag -WarmResetEnabled $WarmResetEnabled -SinceUtc $stageStartedUtc -ExpectedRuns 3 -RequireBgGfxZero $RequireBgGfxZero -AllowRelaxed:$AllowRelaxed)
}

Push-Location -LiteralPath $repoRoot
try {
    $sysroot = (& rustc --print sysroot).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $sysroot) {
        throw 'Failed to query rustc sysroot.'
    }
    $profdata = Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\bin\llvm-profdata.exe'
    if (-not (Test-Path -LiteralPath $profdata -PathType Leaf)) {
        throw "llvm-profdata.exe not found at '$profdata'. Run: rustup component add llvm-tools"
    }

    $lldLink = Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\bin\gcc-ld\lld-link.exe'
    $lldExplicitlyRequested = $PSBoundParameters.ContainsKey('UseLld') -and [bool]$UseLld
    if ($UseMsvcLink -or -not $UseLld) {
        $effectiveUseLld = $false
    } elseif (Test-Path -LiteralPath $lldLink -PathType Leaf) {
        $effectiveUseLld = $true
    } elseif ($lldExplicitlyRequested) {
        throw "lld-link.exe not found at '$lldLink'. Install rustup llvm-tools/toolchain or pass -UseMsvcLink / -UseLld:`$false."
    } else {
        Write-Warning "lld-link.exe not found at '$lldLink'; falling back to MSVC link.exe (no /call-graph-profile-sort or CS-PGO)."
        $effectiveUseLld = $false
    }

    if ($ContextSensitive -and -not $effectiveUseLld) {
        throw '-ContextSensitive (-CsPgo) requires rustup lld-link.exe (remove -UseMsvcLink / -UseLld:$false).'
    }

    if (-not $isWhatIf) {
        New-Item -ItemType Directory -Path $PgoDir -Force | Out-Null
    }
    $merged = Join-Path $PgoDir 'merged.profdata'
    $csMerged = Join-Path $PgoDir 'cs-merged.profdata'
    $symbolOrderPath = Join-Path $PgoDir 'symbol-order.txt'
    $benchScript = Join-Path $repoRoot 'scripts\bench\buttercream-bench.ps1'
    $combinedTourHelper = Join-Path $repoRoot 'scripts\bench\new-combined-tour.ps1'
    $larpExe = Join-Path $repoRoot 'target\release\larp.exe'
    $boltScript = Join-Path $repoRoot 'scripts\bolt\run-larp-bolt.ps1'
    $effHostBoltBudgetMb = if ($HostBoltHotBudgetMb -gt 0) { $HostBoltHotBudgetMb } else { $BoltHotBudgetMb }

    # Resolve BOLT profile inputs once up front so both -WhatIf and Stage 3 share identical discovery.
    $resolvedBoltProfiles = @($BoltProfilePath | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    $effUProfDir = $BoltUProfSessionDir
    $effEtlPath = $BoltEtlPath
    if ($resolvedBoltProfiles.Count -eq 0 -and -not $effUProfDir -and -not $effEtlPath) {
        if (Test-Path -LiteralPath $PgoDir -PathType Container) {
            $candUProf = Get-ChildItem -LiteralPath $PgoDir -Directory -Filter 'AMDuProf-*' -ErrorAction SilentlyContinue |
                Sort-Object LastWriteTime -Descending | Select-Object -First 1
            if (-not $candUProf) {
                $uprofNested = Join-Path $PgoDir 'uprof'
                if (Test-Path -LiteralPath $uprofNested -PathType Container) {
                    $candUProf = Get-ChildItem -LiteralPath $uprofNested -Directory -Filter 'AMDuProf-*' -ErrorAction SilentlyContinue |
                        Sort-Object LastWriteTime -Descending | Select-Object -First 1
                }
            }
            if ($candUProf) {
                $effUProfDir = $candUProf.FullName
            }
            $candEtl = Get-ChildItem -LiteralPath $PgoDir -File -Filter '*.etl' -ErrorAction SilentlyContinue |
                Sort-Object LastWriteTime -Descending | Select-Object -First 1
            if ($candEtl) {
                $effEtlPath = $candEtl.FullName
            }
            if (-not $effUProfDir -and -not $effEtlPath) {
                $candCsv = Get-ChildItem -LiteralPath $PgoDir -File -Filter 'report*.csv' -ErrorAction SilentlyContinue |
                    Sort-Object LastWriteTime -Descending | Select-Object -First 1
                if ($candCsv) {
                    $resolvedBoltProfiles = @($candCsv.FullName)
                }
            }
        }
    }
    $haveBoltProfile = ($resolvedBoltProfiles.Count -gt 0) -or [bool]$effUProfDir -or [bool]$effEtlPath

    if ($isWhatIf) {
        $stage2ProfPreview = if ($ContextSensitive) { $csMerged } else { $merged }
        $linkerLabel = if ($effectiveUseLld) { "lld-link ($lldLink)" } else { 'MSVC link.exe' }
        Write-Host '[build-pgo] [WhatIf] ButterCream 8.0 PGO + 2 MiB BOLT Dry-Run Plan:'
        Write-Host "  PgoDir          : $PgoDir"
        Write-Host "  TrainOutRoot    : $TrainOutRoot"
        Write-Host "  CacheDir        : $CacheDir (LARP_WARM=$WarmMode)"
        Write-Host "  llvm-profdata   : $profdata"
        Write-Host "  Stage 2 Config  : lto=$Stage2Lto cgu=$Stage2Cgu hot-callsite=$HotCallsiteThreshold linker=$linkerLabel cs_pgo=$ContextSensitive"
        Write-Host "  Gates           : Assert-PgoSteadyHoldReset(warm_reset=$(-not [bool]$NoPgoWarmReset), bg_gfx_zero=$(-not [bool]$AllowBgGfxPending)) + Assert-PgoSymbolMatch(max=${MaxPgoMismatchPct}%)"
        Write-Host "  OS Security     : Read-only (NEVER mutates SeLockMemoryPrivilege or kernel settings)"
        if (-not $SkipTrain) {
            Write-Host "  Stage 1         : cargo build --release -p larp -F larp-hle/pgo-generate (--cfg larp_pgo_gen, lto=thin, cgu=16)"
            Write-Host "  Stage 1 Prewarm : larp.exe precompile --used-only --if-needed --progress (discarded profraw)"
            Write-Host "  Stage 1 Train   : 3x tour-explosion_highway (maxfps144, 1440p, infgpu) with LARP_BENCH_WAIT_BG_PSO=1 + LARP_PGO_RESET_AFTER_WARM=$(if ($NoPgoWarmReset) { '0' } else { '1' })"
            Write-Host "  Stage 1 Merge   : llvm-profdata merge -> $merged"
            if ($ContextSensitive) {
                Write-Host "  Stage 1b CS-PGO : lld-link /lto-cs-profile-generate -> 3x tour-explosion_highway -> $csMerged"
            }
        } else {
            Write-Host "  Stage 1         : SKIPPED (-SkipTrain, reusing $stage2ProfPreview)"
        }
        Write-Host "  Stage 2         : cargo build --release -p larp (-C profile-use=$stage2ProfPreview) -> $larpExe + Assert-PgoSymbolMatch"
        if ($SkipBolt) {
            Write-Host "  Stage 3 BOLT    : SKIPPED (-SkipBolt)"
        } elseif ($haveBoltProfile) {
            if (-not $SkipGuestBolt) {
                $effBoltOutPreview = if ($BoltOutExe) { $BoltOutExe } else { Join-Path $PgoDir 'game_scarlett_master.bolt.exe' }
                Write-Host "  Stage 3a Guest  : run-larp-bolt.ps1 -TargetMode guest -Source $BoltSource -HotBudgetMb $BoltHotBudgetMb -> $effBoltOutPreview (cache copy -> $CacheDir\images)"
            } else {
                Write-Host "  Stage 3a Guest  : SKIPPED (-SkipGuestBolt)"
            }
            if ($BoltHostExe -or $HostBoltOutExe) {
                $effHostOutPreview = if ($HostBoltOutExe) { $HostBoltOutExe } else { Join-Path $repoRoot 'target\release\larp.bolt.exe' }
                Write-Host "  Stage 3b Host   : run-larp-bolt.ps1 -TargetMode host -TargetModule larp.exe -Source $BoltSource -HotBudgetMb $effHostBoltBudgetMb -> $effHostOutPreview"
            } else {
                Write-Host "  Stage 3b Host   : skipped (pass -BoltHostExe to emit larp.bolt.exe)"
            }
        } elseif ($RequireBolt) {
            throw "BOLT .texthot emission required (-RequireBolt), but no -BoltUProfSessionDir, -BoltEtlPath, -BoltProfilePath, or auto-discovered profile under '$PgoDir' was found."
        } else {
            Write-Host "  Stage 3 BOLT    : skipped (no uProf/ETW/CSV profile supplied or found under '$PgoDir')"
        }
        Write-Host '[build-pgo] [WhatIf] Dry-run OK (0 processes launched, 0 files written).'
        return
    }

    $stage1Verify = $null
    $stage1bVerify = $null
    $requireBgGfxZero = -not [bool]$AllowBgGfxPending
    $allowTrainRelaxed = [bool]$AllowPgoMismatch -or [bool]$AllowBgGfxPending

    if (-not $SkipTrain) {
        $busy = Get-Process -Name larp,nsys,wpr,tracy-capture,cargo,rustc,link,lld-link -ErrorAction SilentlyContinue
        if ($busy) {
            throw "Refusing to start PGO training while host is busy: $($busy.Name -join ', ')"
        }

        Remove-Item -Path (Join-Path $PgoDir '*.profraw') -ErrorAction SilentlyContinue
        Remove-Item -Path $merged -ErrorAction SilentlyContinue
        if ($ContextSensitive) {
            Remove-Item -Path $csMerged -ErrorAction SilentlyContinue
        }

        $stage1Lto = $Stage2Lto
        $stage1Cgu = $Stage2Cgu
        if ($stage1Cgu -ne $Stage2Cgu -or $stage1Lto -ne $Stage2Lto) {
            throw "PGO parity violation: Stage 1 (lto=$stage1Lto, cgu=$stage1Cgu) != Stage 2 (lto=$Stage2Lto, cgu=$Stage2Cgu)."
        }
        Write-Host "[build-pgo] Stage 1: building PGO-instrumented release binary (lto=$stage1Lto, cgu=$stage1Cgu, RUSTC_BOOTSTRAP cleared)..."
        # TODO(S-11 follow-up): drop `-F larp-hle/pgo-generate` and `--cfg larp_pgo_gen` once
        # `larp-gpu/src/bench_ipc.rs` and `larp-hle/src/modules/lifecycle.rs` switch to
        # `larp_core::pgo::{write_profile, reset_counters}` (and remove `pgo-generate` from
        # `larp-hle/Cargo.toml` and `larp_pgo_gen` check-cfg from `larp-gpu/build.rs`).
        [Environment]::SetEnvironmentVariable('RUSTC_BOOTSTRAP', $null, 'Process')
        $env:CARGO_ENCODED_RUSTFLAGS = ((@('-C', "profile-generate=$PgoDir", '-C', 'target-cpu=x86-64-v3', '-C', 'target-feature=+crt-static', '--cfg', 'larp_pgo_gen') + $remapFlags) -join $sep)
        $env:CARGO_PROFILE_RELEASE_LTO = $stage1Lto
        $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "$stage1Cgu"
        & cargo build --release -p larp -F larp-hle/pgo-generate
        if ($LASTEXITCODE -ne 0) { throw "Stage 1 build failed (exit $LASTEXITCODE)." }
        Ensure-ReleaseAgilitySdk -RepoRoot $repoRoot
        [Environment]::SetEnvironmentVariable('CARGO_PROFILE_RELEASE_LTO', $null, 'Process')
        [Environment]::SetEnvironmentVariable('CARGO_PROFILE_RELEASE_CODEGEN_UNITS', $null, 'Process')

        # Remove any build-script / proc-macro profraw files produced during cargo build.
        Remove-Item -Path (Join-Path $PgoDir '*.profraw') -ErrorAction SilentlyContinue

        $profPat = Join-Path $PgoDir 'larp-train-%p-%m.profraw'
        $combinedTour = & $combinedTourHelper -OutPath (Join-Path $PgoDir 'explosion_highway.txt')

        Write-Host "[build-pgo] Ensuring warm PSO cache in '$CacheDir' before training..."
        $prevCacheDir = [Environment]::GetEnvironmentVariable('LARP_CACHE_DIR', 'Process')
        $prevProfFile = [Environment]::GetEnvironmentVariable('LLVM_PROFILE_FILE', 'Process')
        try {
            $env:LARP_CACHE_DIR = $CacheDir
            # Route instrumented precompile profile output to a discarded temp pattern so
            # shader compilation counts never leak into `$PgoDir` or repo root.
            $env:LLVM_PROFILE_FILE = Join-Path $PgoDir 'precompile-discard-%p.profraw'
            & cmd.exe /c "`"$larpExe`" precompile --used-only --if-needed --progress 2>&1"
            $precompileExit = $LASTEXITCODE
        } finally {
            [Environment]::SetEnvironmentVariable('LARP_CACHE_DIR', $prevCacheDir, 'Process')
            [Environment]::SetEnvironmentVariable('LLVM_PROFILE_FILE', $prevProfFile, 'Process')
            Remove-Item -Path (Join-Path $PgoDir 'precompile-discard-*.profraw') -Force -ErrorAction SilentlyContinue
        }
        if ($precompileExit -ne 0) { throw "PGO precompile --if-needed failed (exit $precompileExit)." }

        $warmResetEnabled = -not [bool]$NoPgoWarmReset
        $stage1Verify = Invoke-PgoTrainTours -StageTag 'pgo-train' -BenchScript $benchScript -CombinedTour $combinedTour -ProfPat $profPat -CacheDir $CacheDir -WarmMode $WarmMode -TrainOutRoot $TrainOutRoot -WarmResetEnabled $warmResetEnabled -RequireBgGfxZero $requireBgGfxZero -AllowRelaxed:$allowTrainRelaxed

        $raws = @(Get-ChildItem -LiteralPath $PgoDir -Filter 'larp-train-*.profraw' | Where-Object { $_.Length -gt 1000000 })
        if ($raws.Count -eq 0) {
            throw "No valid >1MB .profraw files produced in '$PgoDir'."
        }

        Write-Host "[build-pgo] Merging $($raws.Count) .profraw files -> $merged..."
        & $profdata merge -o $merged ($raws | ForEach-Object { $_.FullName })
        if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge failed (exit $LASTEXITCODE)." }
        & $profdata show $merged
        & $profdata show --topn=100 $merged | Set-Content -LiteralPath (Join-Path $PgoDir 'top100.txt') -Encoding UTF8
        # Prune raw .profraw files after merge to preserve disk space
        Remove-Item -Path (Join-Path $PgoDir '*.profraw') -Force -ErrorAction SilentlyContinue

        if ($ContextSensitive) {
            Write-Host "[build-pgo] Stage 1b: building CS-PGO-instrumented release binary (lto=$Stage2Lto, cgu=$Stage2Cgu, lld-link /lto-cs-profile-generate)..."
            $csBuildFlags = @(
                '-C', "profile-use=$merged",
                '-C', 'target-cpu=x86-64-v3',
                '-C', 'target-feature=+crt-static',
                '--cfg', 'larp_pgo_gen',
                '-C', "linker=$lldLink",
                '-C', 'linker-flavor=msvc',
                '-C', 'link-arg=/lto-cs-profile-generate'
            )
            if ($HotCallsiteThreshold -gt 0) {
                $csBuildFlags += @('-C', "llvm-args=-hot-callsite-threshold=$HotCallsiteThreshold")
            }
            $csBuildFlags += $remapFlags
            [Environment]::SetEnvironmentVariable('RUSTC_BOOTSTRAP', $null, 'Process')
            $env:CARGO_ENCODED_RUSTFLAGS = ($csBuildFlags -join $sep)
            $env:CARGO_PROFILE_RELEASE_LTO = $Stage2Lto
            $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "$Stage2Cgu"
            & cargo build --release -p larp -F larp-hle/pgo-generate
            if ($LASTEXITCODE -ne 0) { throw "Stage 1b CS-PGO build failed (exit $LASTEXITCODE)." }
            [Environment]::SetEnvironmentVariable('CARGO_PROFILE_RELEASE_LTO', $null, 'Process')
            [Environment]::SetEnvironmentVariable('CARGO_PROFILE_RELEASE_CODEGEN_UNITS', $null, 'Process')

            Remove-Item -Path (Join-Path $PgoDir '*.profraw') -ErrorAction SilentlyContinue

            $csProfPat = Join-Path $PgoDir 'larp-cs-train-%p-%m.profraw'
            $stage1bVerify = Invoke-PgoTrainTours -StageTag 'pgo-cs-train' -BenchScript $benchScript -CombinedTour $combinedTour -ProfPat $csProfPat -CacheDir $CacheDir -WarmMode $WarmMode -TrainOutRoot $TrainOutRoot -WarmResetEnabled $warmResetEnabled -RequireBgGfxZero $requireBgGfxZero -AllowRelaxed:$allowTrainRelaxed

            $csRaws = @(Get-ChildItem -LiteralPath $PgoDir -Filter 'larp-cs-train-*.profraw' | Where-Object { $_.Length -gt 1000000 })
            if ($csRaws.Count -eq 0) {
                throw "No valid >1MB CS-PGO .profraw files produced in '$PgoDir'."
            }

            Write-Host "[build-pgo] Merging Stage 1 '$merged' + $($csRaws.Count) CS .profraw files -> $csMerged..."
            & $profdata merge -o $csMerged $merged ($csRaws | ForEach-Object { $_.FullName })
            if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge (CS-PGO) failed (exit $LASTEXITCODE)." }
            & $profdata show $csMerged
            & $profdata show --topn=100 $csMerged | Set-Content -LiteralPath (Join-Path $PgoDir 'cs-top100.txt') -Encoding UTF8
            Remove-Item -Path (Join-Path $PgoDir 'larp-cs-train-*.profraw') -Force -ErrorAction SilentlyContinue
        }
    } elseif ($ContextSensitive) {
        if (-not (Test-Path -LiteralPath $csMerged -PathType Leaf)) {
            throw "-ContextSensitive -SkipTrain requested, but '$csMerged' does not exist."
        }
    } elseif (-not (Test-Path -LiteralPath $merged -PathType Leaf)) {
        throw "-SkipTrain requested, but '$merged' does not exist."
    }

    $stage2ProfData = if ($ContextSensitive) { $csMerged } else { $merged }
    $stage2Rustflags = @('-C', "profile-use=$stage2ProfData", '-C', 'target-cpu=x86-64-v3', '-C', 'target-feature=+crt-static')
    if ($effectiveUseLld) {
        # Note: `-C linker-flavor=msvc` is required so rustc does not inject `-flavor link`
        # when invoking rustup's `gcc-ld\lld-link.exe` wrapper.
        $stage2Rustflags += @(
            '-C', "linker=$lldLink",
            '-C', 'linker-flavor=msvc',
            '-C', 'link-arg=/call-graph-profile-sort',
            '-C', "link-arg=/print-symbol-order:$symbolOrderPath"
        )
        if ($ContextSensitive) {
            $stage2Rustflags += @('-C', "link-arg=/lto-cs-profile-file:$csMerged")
        }
    }
    if ($HotCallsiteThreshold -gt 0) {
        $stage2Rustflags += @('-C', "llvm-args=-hot-callsite-threshold=$HotCallsiteThreshold")
    }
    $stage2Rustflags += $remapFlags

    $stage2CargoArgs = @('build', '--release', '-p', 'larp')
    [Environment]::SetEnvironmentVariable('RUSTC_BOOTSTRAP', $null, 'Process')
    $env:CARGO_PROFILE_RELEASE_LTO = $Stage2Lto
    $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "$Stage2Cgu"

    $linkerNote = if ($effectiveUseLld) {
        $csNote = if ($ContextSensitive) { ', cs-pgo' } else { '' }
        ", lld-link /call-graph-profile-sort$csNote"
    } else {
        ', msvc link.exe'
    }
    $threshNote = if ($HotCallsiteThreshold -gt 0) { ", hot-callsite-threshold=$HotCallsiteThreshold" } else { '' }
    Write-Host "[build-pgo] Stage 2: building final PGO release binary (lto=$Stage2Lto, cgu=$Stage2Cgu$linkerNote$threshNote) using $stage2ProfData..."
    if ($effectiveUseLld) {
        Write-Host "[build-pgo] Linker: $lldLink (symbol order -> $symbolOrderPath)"
    }
    $env:CARGO_ENCODED_RUSTFLAGS = ($stage2Rustflags -join $sep)
    $stage2BuildLines = New-Object System.Collections.Generic.List[string]
    $prevBuildEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & cargo @stage2CargoArgs 2>&1 | ForEach-Object {
            $s = [string]$_
            $stage2BuildLines.Add($s)
            Write-Host $s
        }
        $stage2Exit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevBuildEap
    }
    if ($stage2Exit -ne 0) { throw "Stage 2 PGO release build failed (exit $stage2Exit)." }
    Ensure-ReleaseAgilitySdk -RepoRoot $repoRoot
    $pgoSymbolVerify = Assert-PgoSymbolMatch -LogLines @($stage2BuildLines) -ProfDataPath $stage2ProfData -ProfDataTool $profdata -MaxPgoMismatchPct $MaxPgoMismatchPct -AllowPgoMismatch:$AllowPgoMismatch
    [Environment]::SetEnvironmentVariable('CARGO_PROFILE_RELEASE_LTO', $null, 'Process')
    [Environment]::SetEnvironmentVariable('CARGO_PROFILE_RELEASE_CODEGEN_UNITS', $null, 'Process')

    $guestBoltMeta = ''
    $hostBoltMeta = ''
    if ($SkipBolt) {
        Write-Host '[build-pgo] Skipping .texthot BOLT emission (-SkipBolt).'
    } else {
        if ($haveBoltProfile) {
            if (-not (Test-Path -LiteralPath $boltScript -PathType Leaf)) {
                throw "BOLT helper script not found: '$boltScript'."
            }
            if (-not $SkipGuestBolt) {
                if (-not $GuestExe -or -not (Test-Path -LiteralPath $GuestExe -PathType Leaf)) {
                    throw "Guest executable not found for BOLT .texthot emission: '$GuestExe' (set -GuestExe or LARP_GAME_DIR, pass -SkipGuestBolt for host-only BOLT, or pass -SkipBolt)."
                }
                $effBoltOut = if ($BoltOutExe) { $BoltOutExe } else { Join-Path $PgoDir 'game_scarlett_master.bolt.exe' }
                $guestBoltMeta = Join-Path $PgoDir 'bolt-guest-meta.json'
                $boltArgs = @{
                    TargetMode       = 'guest'
                    InputExe         = $GuestExe
                    OutputExe        = $effBoltOut
                    Source           = $BoltSource
                    HotBudgetMb      = $BoltHotBudgetMb
                    BuildProfile     = 'release'
                    WorkDir          = (Join-Path $PgoDir 'bolt-work\guest')
                    CopyToCacheDir   = $CacheDir
                    MetadataJsonPath = $guestBoltMeta
                }
                if ($RequireBolt) { $boltArgs['RequireMoved'] = $true }
                if ($effUProfDir) { $boltArgs['UProfSessionDir'] = $effUProfDir }
                if ($effEtlPath) { $boltArgs['EtlPath'] = $effEtlPath }
                if ($resolvedBoltProfiles.Count -gt 0) { $boltArgs['ProfilePath'] = $resolvedBoltProfiles }
                Write-Host "[build-pgo] Stage 3a (NS3-4.1): emitting guest 2 MiB .texthot PE via larp-bolt (source=$BoltSource, budget=${BoltHotBudgetMb}MiB) -> $effBoltOut..."
                & $boltScript @boltArgs
                if ($LASTEXITCODE -ne 0) { throw "Guest .texthot BOLT emission failed (exit $LASTEXITCODE)." }
            } else {
                Write-Host '[build-pgo] Stage 3a guest .texthot BOLT skipped (-SkipGuestBolt).'
            }

            if ($BoltHostExe -or $HostBoltOutExe) {
                $effHostBoltOut = if ($HostBoltOutExe) { $HostBoltOutExe } else { Join-Path $repoRoot 'target\release\larp.bolt.exe' }
                $hostBoltMeta = Join-Path $PgoDir 'bolt-host-meta.json'
                $hostBoltArgs = @{
                    TargetMode       = 'host'
                    TargetModule     = 'larp.exe'
                    InputExe         = $larpExe
                    OutputExe        = $effHostBoltOut
                    Source           = $BoltSource
                    HotBudgetMb      = $effHostBoltBudgetMb
                    BuildProfile     = 'release'
                    WorkDir          = (Join-Path $PgoDir 'bolt-work\host')
                    SkipScanSrc      = $true
                    MetadataJsonPath = $hostBoltMeta
                }
                if ($RequireBolt) { $hostBoltArgs['RequireMoved'] = $true }
                if ($effUProfDir) { $hostBoltArgs['UProfSessionDir'] = $effUProfDir }
                if ($effEtlPath) { $hostBoltArgs['EtlPath'] = $effEtlPath }
                if ($resolvedBoltProfiles.Count -gt 0) { $hostBoltArgs['ProfilePath'] = $resolvedBoltProfiles }
                Write-Host "[build-pgo] Stage 3b (NS3-4.1): emitting host larp.exe 2 MiB .texthot PE via larp-bolt (source=$BoltSource, budget=${effHostBoltBudgetMb}MiB) -> $effHostBoltOut..."
                & $boltScript @hostBoltArgs
                if ($LASTEXITCODE -ne 0) { throw "Host larp.exe .texthot BOLT emission failed (exit $LASTEXITCODE)." }
            }
        } elseif ($RequireBolt) {
            throw "BOLT .texthot emission required (-RequireBolt), but no -BoltUProfSessionDir, -BoltEtlPath, -BoltProfilePath, or auto-discovered profile under '$PgoDir' was found."
        } else {
            Write-Host "[build-pgo] Guest/Host .texthot BOLT skipped (no -BoltUProfSessionDir/-BoltEtlPath/-BoltProfilePath supplied or found under '$PgoDir')."
        }
    }

    $pgoVerifyPath = Join-Path $PgoDir 'pgo-verify.json'
    $releaseSha = if (Test-Path -LiteralPath $larpExe -PathType Leaf) {
        (Get-FileHash -LiteralPath $larpExe -Algorithm SHA256).Hash.ToLowerInvariant()
    } else {
        ''
    }
    $verifySummary = [ordered]@{
        generated_utc    = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
        release_exe      = $larpExe
        release_sha256   = $releaseSha
        stage2_lto       = $Stage2Lto
        stage2_cgu       = $Stage2Cgu
        hot_callsite     = $HotCallsiteThreshold
        linker           = if ($effectiveUseLld) { 'lld-link' } else { 'msvc-link' }
        context_sensitive = [bool]$ContextSensitive
        stage1_train     = $stage1Verify
        stage1b_cs_train = $stage1bVerify
        symbol_match     = $pgoSymbolVerify
        bolt_guest_meta  = $guestBoltMeta
        bolt_host_meta   = $hostBoltMeta
    }
    $verifySummary | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $pgoVerifyPath -Encoding UTF8
    Write-Host "[build-pgo] Verification summary written -> $pgoVerifyPath"

    if ($AlsoBuildDiag -or $AlsoBuildDiagAndTracy) {
        $env:CARGO_ENCODED_RUSTFLAGS = ((@('-C', 'target-cpu=x86-64-v3', '-C', 'target-feature=+crt-static') + $remapFlags) -join $sep)
        Write-Host '[build-pgo] Building Fat-LTO diag binary...'
        & cargo build --profile diag -p larp --features diagnostics
        if ($LASTEXITCODE -ne 0) { throw "diag build failed (exit $LASTEXITCODE)." }
    }

    if ($AlsoBuildDiagAndTracy) {
        $env:CARGO_ENCODED_RUSTFLAGS = ((@('-C', 'target-cpu=x86-64-v3', '-C', 'target-feature=+crt-static') + $remapFlags) -join $sep)
        Write-Host '[build-pgo] Building Fat-LTO tracy binary...'
        & cargo build --profile tracy -p larp --features tracy
        if ($LASTEXITCODE -ne 0) { throw "tracy build failed (exit $LASTEXITCODE)." }
    }

    Write-Host '[build-pgo] Done!'
} finally {
    [Environment]::SetEnvironmentVariable('CARGO_ENCODED_RUSTFLAGS', $null, 'Process')
    [Environment]::SetEnvironmentVariable('CARGO_PROFILE_RELEASE_LTO', $prevLto, 'Process')
    [Environment]::SetEnvironmentVariable('CARGO_PROFILE_RELEASE_CODEGEN_UNITS', $prevCgu, 'Process')
    [Environment]::SetEnvironmentVariable('DXC', $prevDxc, 'Process')
    [Environment]::SetEnvironmentVariable('RUSTC_BOOTSTRAP', $prevRustcBootstrap, 'Process')
    Pop-Location
}
