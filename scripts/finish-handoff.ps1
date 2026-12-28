<#
.SYNOPSIS
    Automated End-of-Handoff / Port Closeout Gate for ButterCream.
    Runs once after all phases in a larger handoff .md / port are completed via Tier 1:
      1. Full workspace unit tests + clippy lints
      2. Tier 2 (Fat-LTO release) OR Tier 3 (2-stage LLVM PGO ThinLTO cgu=16 hot-callsite=0 + optional 2 MiB BOLT release; NO diag/PDBs in public releases)
      3. Live Tour-Explosion (+ 3x HighwayGlide for Tier 3) benchmarks (BG_GFX == 0) + fresh Tier 2 (ngfx + Tracy) or Tier 3 (11/11 single-binary suite incl. PIX timing + Release xray .wpix, 100% IndFlip, VG_PENDING == 0) + Baseline -> After delta table
      4. Clean git commit (if needed) + annotated semver git tag
      5. Slim release packaging via $env:BUTTERCREAM_ROOT\Package-ButterCream-Release.bat
         (Buttercream-Win11.zip + ButterCreme-Launcher.zip + manifest.json + HANDOFF-DELTAS.md + RELEASE-NOTES.md; 0 diag/PDB zip leaks)
      6. Push branch + tag to origin + mirror and publish GitHub + Forgejo Releases

.EXAMPLE
    # Standard full Tier 3 closeout (PGO + 2 MiB BOLT + tri-regime explosion_highway + 11/11 single-binary suite + slim release):
    .\scripts\finish-handoff.ps1 -Tag 8.0.0 -HandoffName "NORTHSTAR_V3_8_0" -BoltHostExe -BoltUProfSessionDir "<uprof_dir>" -BoltEtlPath "<trace.etl>" -RequireBolt -Themes "NorthStar V3 single-path engine; 2 MiB BOLT + PGO" -Highlights "Native Release PIX .wpix; 11/11 fresh ship gate" -Credits "repoA/authorA"

    # Faster Tier 2 closeout (Fat-LTO without PGO + Tour-Explosion/smoke + live ngfx/Tracy + commit + patch tag + package + push):
    .\scripts\finish-handoff.ps1 -Tier 2 -Bump patch -HandoffName "Shader-Opt-Pass" -Themes "Faster frame submission in Vice City"

    # Dry-run preview (shows exact tag, commands, 11/11 gate plan, gh path, and RELEASE-NOTES.md preview without modifying anything):
    .\scripts\finish-handoff.ps1 -Tag 8.0.0 -HandoffName "Preview" -BoltHostExe -Themes "Smoother 1% lows in city chaos" -Credits "example/repo" -DryRun
#>
[CmdletBinding()]
param(
    [ValidateSet(2, 3)]
    [int]$Tier = 3,

    [string]$Tag = "",

    [ValidateSet("minor", "patch")]
    [string]$Bump = "minor",

    [string]$HandoffName = "Handoff Closeout",
    [string]$Notes = "",

    [string[]]$Themes = @(),
    [string[]]$Highlights = @(),
    [string[]]$Credits = @(),
    [string]$ReleaseBodyFile = "",

    [string]$GameRepo = "edwardteach247/ButterCream",
    [string]$LauncherRepo = "edwardteach247/ButterCream-Launcher",
    [string]$MirrorRemote = "backup-gtahub",
    [string]$MirrorGameRepoUrl = "https://git.gtahub.st/edwearteach247/ButterCream",
    [string]$MirrorLauncherRepoUrl = "https://git.gtahub.st/edwearteach247/ButterCream_Launcher",

    [ValidateSet("maxfps", "1440p")]
    [string]$PrimaryMode = "1440p",

    [int]$Cycle = 0,
    [string]$BaselineMaxFpsDir = "",
    [string]$Baseline1440pDir = "",
    [string]$BaselineInfGpuDir = "",
    [string]$BenchOutRoot = "",
    [switch]$BoltHostExe,
    [string]$BoltUProfSessionDir = "",
    [string]$BoltEtlPath = "",
    [string[]]$BoltProfilePath = @(),
    [ValidateRange(1, 16)]
    [int]$BoltHotBudgetMb = 3,
    [ValidateRange(0, 16)]
    [int]$HostBoltHotBudgetMb = 0,
    [ValidateSet("auto", "flat", "etw-stackwalk", "uprof-css")]
    [string]$BoltSource = "auto",
    [switch]$RequireBolt,
    [switch]$SkipBolt,
    [int]$PixXrayFrame = 0,
    [switch]$SkipTests,
    [switch]$SkipClippy,
    [switch]$SkipBuild,
    [switch]$SkipBench,
    [switch]$SkipProfilers,
    [switch]$SkipVisualGuard,
    [switch]$SkipViperFreshnessCheck,
    [string]$ViperRootDir = "",
    [switch]$AllowComposedFlip,
    [switch]$AllowPartialSuite,
    [switch]$SkipCommit,
    [switch]$SkipTag,
    [switch]$SkipPackage,
    [switch]$SkipPublish,
    [switch]$SkipMirror,
    [switch]$IncludeDiag,
    [switch]$IncludeSymbols,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$swTotal = [System.Diagnostics.Stopwatch]::StartNew()
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$workspaceRoot = if ($env:BUTTERCREAM_ROOT) {
    $env:BUTTERCREAM_ROOT
} else {
    $p1 = Split-Path -Parent $repoRoot
    if ($p1 -and (Split-Path -Leaf $p1) -ieq "worktrees") {
        $p2 = Split-Path -Parent $p1
        if ($p2 -and (Split-Path -Leaf $p2) -ieq "runs") { Split-Path -Parent $p2 } else { $p1 }
    } else {
        $p1
    }
}
$packagerBat = Join-Path $workspaceRoot "Package-ButterCream-Release.bat"
$mirrorPublishPs1 = Join-Path $workspaceRoot "ButterCream-Launcher\Publish-ForgejoRelease.ps1"
$visualGuardScript = Join-Path $workspaceRoot "visual-guard\run-visual-guard.ps1"
$visualGuardLedger = Join-Path $workspaceRoot "runs\visual-guard\ledger.md"
$pgoScript = Join-Path $repoRoot "scripts\build-pgo.ps1"
$benchScript = Join-Path $repoRoot "scripts\bench\buttercream-bench.ps1"
$profileScript = Join-Path $repoRoot "scripts\profile\buttercream-profile.ps1"
$combinedTourHelper = Join-Path $repoRoot "scripts\bench\new-combined-tour.ps1"
if ([string]::IsNullOrWhiteSpace($BenchOutRoot)) {
    $BenchOutRoot = Join-Path $workspaceRoot "runs\buttercreme-bench"
}
$deltaLedgerPath = Join-Path $BenchOutRoot "handoff_deltas.md"

function Get-PrimaryGpuVendor {
    $vendor = "Unknown"
    try {
        $gpus = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue
        foreach ($g in $gpus) {
            if ($g.Name -match "NVIDIA") { return "NVIDIA" }
            if ($g.Name -match "AMD|Radeon") { $vendor = "AMD"; continue }
            if ($g.Name -match "Intel" -and $vendor -eq "Unknown") { $vendor = "Intel" }
        }
    } catch {}
    return $vendor
}

function Get-PrimaryCpuVendor {
    try {
        $cpu = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cpu) {
            $id = "$($cpu.Manufacturer) $($cpu.Name)"
            if ($id -match "AMD|Ryzen|EPYC|Threadripper") { return "AMD" }
            if ($id -match "Intel|Core|Xeon") { return "Intel" }
        }
    } catch {}
    return "Unknown"
}

function Assert-NoStaleProfilerPlaceholders {
    param(
        [Parameter(Mandatory = $true)][AllowEmptyString()][string]$Content,
        [Parameter(Mandatory = $true)][string]$SourceLabel
    )
    if ([string]::IsNullOrWhiteSpace($Content)) { return }
    $badPatterns = @(
        @{ Name = "stale retained-version placeholder"; Regex = '(?i)retained\s+from\s+\d+\.\d+(?:\.\d+)?' },
        @{ Name = "stale carried-forward placeholder";  Regex = '(?i)carried\s+forward\s+from\s+\d+\.\d+(?:\.\d+)?' },
        @{ Name = "stale version placeholder";          Regex = '(?i)placeholder\s+from\s+\d+\.\d+(?:\.\d+)?' }
    )
    $hits = New-Object System.Collections.Generic.List[string]
    foreach ($p in $badPatterns) {
        $m = [regex]::Match($Content, $p.Regex)
        if ($m.Success) {
            $hits.Add("$($p.Name) ('$($m.Value)')")
        }
    }
    if ($hits.Count -gt 0) {
        throw "Ship-gate hygiene FAILED on ${SourceLabel}: $($hits -join '; '). Fresh single-binary captures only!"
    }
}

function Assert-BgGfxZero {
    param(
        [Parameter(Mandatory = $true)][string]$RunDir,
        [Parameter(Mandatory = $true)][string]$RunLabel,
        [switch]$RequireLogPresent
    )
    $logFound = $false
    $bgVal = $null
    $timedOut = $false
    $logs = @(
        (Join-Path $RunDir "stderr.log"),
        (Join-Path $RunDir "buttercreme.log")
    ) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf }
    foreach ($lf in $logs) {
        $matches = @(Select-String -LiteralPath $lf -Pattern 'bg_gfx_pending_at_measure_start=(\d+)' -ErrorAction SilentlyContinue)
        foreach ($m in $matches) {
            $logFound = $true
            if ($m.Line -match 'bg_gfx_pending_at_measure_start=(\d+)') {
                $bgVal = [int]$Matches[1]
            }
            if ($m.Line -match 'timed_out=true') {
                $timedOut = $true
            }
        }
        if ($logFound) { break }
    }
    if ($RequireLogPresent -and -not $logFound) {
        throw "BG_GFX gate FAILED for '$RunLabel' ($RunDir): missing 'bg_gfx_pending_at_measure_start=0' barrier log."
    }
    if ($logFound -and ($bgVal -gt 0 -or $timedOut)) {
        throw "BG_GFX gate FAILED for '$RunLabel' ($RunDir): bg_gfx_pending_at_measure_start=$bgVal timed_out=$timedOut (expected 0 with LARP_BENCH_WAIT_BG_PSO=1)."
    }
    return [PSCustomObject]@{
        Passed   = $true
        LogFound = $logFound
        Value    = if ($null -ne $bgVal) { $bgVal } else { 0 }
        TimedOut = $timedOut
    }
}

function Assert-PresentMonIndFlip {
    param(
        [Parameter(Mandatory = $true)][string]$CsvPath,
        [switch]$AllowComposed
    )
    if (-not (Test-Path -LiteralPath $CsvPath -PathType Leaf)) {
        throw "PresentMon IndFlip gate FAILED: missing CSV '$CsvPath'."
    }
    $rows = @(Import-Csv -LiteralPath $CsvPath -ErrorAction Stop)
    if ($rows.Count -eq 0) {
        throw "PresentMon IndFlip gate FAILED: 0 data rows in '$CsvPath'."
    }
    $modeCounts = @{}
    $total = 0
    $indFlip = 0
    $composed = 0
    foreach ($row in $rows) {
        $pm = [string]$row.PresentMode
        if ([string]::IsNullOrWhiteSpace($pm)) { continue }
        $pm = $pm.Trim()
        $total++
        if (-not $modeCounts.ContainsKey($pm)) { $modeCounts[$pm] = 0 }
        $modeCounts[$pm]++
        if ($pm -eq "Hardware: Independent Flip") {
            $indFlip++
        }
        if ($pm -match "(?i)composed") {
            $composed++
        }
    }
    if ($total -eq 0) {
        throw "PresentMon IndFlip gate FAILED: PresentMode column empty in '$CsvPath'."
    }
    $indFlipPct = [Math]::Round((100.0 * $indFlip) / $total, 2)
    $summary = (($modeCounts.Keys | Sort-Object | ForEach-Object { "$_=$($modeCounts[$_])" }) -join ", ")
    if (-not $AllowComposed -and ($composed -gt 0 -or $indFlipPct -lt 100.0)) {
        throw "PresentMon IndFlip gate FAILED ($CsvPath): IndFlip=${indFlipPct}% ($indFlip/$total), Composed=$composed [$summary]. Re-run with unoccluded foreground focus (or pass -AllowComposedFlip on legacy Maxwell only)."
    }
    return [PSCustomObject]@{
        Passed       = $true
        TotalRows    = $total
        IndFlipRows  = $indFlip
        ComposedRows = $composed
        IndFlipPct   = $indFlipPct
        ModesSummary = $summary
    }
}

function Compare-BcSemVerSimple([string]$A, [string]$B) {
    $parse = {
        param([string]$v)
        $clean = ($v -replace '^[vV]', '').Split('-')[0]
        $parts = @($clean.Split('.') | ForEach-Object { $n = 0; if ([int]::TryParse($_, [ref]$n)) { $n } else { 0 } })
        while ($parts.Count -lt 3) { $parts += 0 }
        return $parts[0..2]
    }
    $pa = & $parse $A
    $pb = & $parse $B
    for ($i = 0; $i -lt 3; $i++) {
        if ($pa[$i] -ne $pb[$i]) { return [Math]::Sign($pa[$i] - $pb[$i]) }
    }
    return 0
}

# Pre-release VIper Freshness Gate (R-2; mirrors ButterCream-Launcher/launcher/bin/mods.ps1)
function Test-ViperFreshnessGate {
    param(
        [Parameter(Mandatory = $true)][string]$RootDir,
        [int]$MaxAgeDays = 90,
        [string]$MinNativeCompatVer = "0.3.13"
    )
    $warnings = New-Object System.Collections.Generic.List[string]
    $errors = New-Object System.Collections.Generic.List[string]
    $legacyMods = New-Object System.Collections.Generic.List[string]
    $coreDll = Join-Path $RootDir "viper\core\viper_core.dll"
    $coreAsi = Join-Path $RootDir "viper\core\viper_asi.dll"
    $stagedAsi = Join-Path $RootDir "mods\viper_asi.dll"
    $viperModsDir = Join-Path $RootDir "viper\mods"
    $viseDir = Join-Path $RootDir "viper\vise"
    $stateFile = Join-Path $RootDir "viper\.bc-viper-state.json"

    $installed = (Test-Path -LiteralPath $coreDll -PathType Leaf) -and (Test-Path -LiteralPath $coreAsi -PathType Leaf)
    $enabled = $false
    $coreVer = ""
    if (Test-Path -LiteralPath $stateFile -PathType Leaf) {
        try {
            $st = Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($st.version) { $coreVer = [string]$st.version }
            if ($null -ne $st.enabled) { $enabled = [bool]$st.enabled }
        } catch {
            $warnings.Add("Unable to parse VIper state JSON: $stateFile")
        }
    }
    $enabled = $installed -and ($enabled -or (Test-Path -LiteralPath $stagedAsi -PathType Leaf))

    $ageDays = -1
    if ($installed) {
        try {
            $ageDays = [int][Math]::Floor(([DateTime]::UtcNow - (Get-Item -LiteralPath $coreDll).LastWriteTimeUtc).TotalDays)
            if ($MaxAgeDays -gt 0 -and $ageDays -gt $MaxAgeDays) {
                $warnings.Add("VIper core DLL is $ageDays day(s) old (threshold: $MaxAgeDays days).")
            }
        } catch {}
    }

    $needsCompatEnv = $false
    if ($installed -and ($coreVer -eq "" -or (Compare-BcSemVerSimple $coreVer $MinNativeCompatVer) -lt 0)) {
        $needsCompatEnv = $true
        $warnings.Add("VIper v$coreVer is older than native compat baseline v$MinNativeCompatVer.")
    }

    $enabledViperDlls = @()
    if (Test-Path -LiteralPath $viperModsDir -PathType Container) {
        $enabledViperDlls = @(Get-ChildItem -LiteralPath $viperModsDir -Filter "*.dll" -File -ErrorAction SilentlyContinue)
        $enc = [System.Text.Encoding]::GetEncoding(28591)
        foreach ($f in $enabledViperDlls) {
            if ($f.Length -lt 16 -or $f.Length -gt 32MB) { continue }
            try {
                $text = [System.IO.File]::ReadAllText($f.FullName, $enc)
                $hasHomeDir = ($text.IndexOf("VIPER_HOME_DIR", [System.StringComparison]::Ordinal) -ge 0)
                $hasPadHost = ($text.IndexOf("pad_host", [System.StringComparison]::Ordinal) -ge 0) -or ($text.IndexOf("pad menu:", [System.StringComparison]::Ordinal) -ge 0)
                if (-not $hasHomeDir -and $hasPadHost) {
                    $legacyMods.Add($f.Name)
                }
            } catch {}
        }
    }
    if ($legacyMods.Count -gt 0) {
        $errors.Add("Legacy VIper pad_host mod(s) detected: " + ($legacyMods -join ", "))
    }

    $enabledViseCount = 0
    $viseModsDir = Join-Path $viseDir "mods"
    if (Test-Path -LiteralPath $viseModsDir -PathType Container) {
        $enabledViseCount = @(Get-ChildItem -LiteralPath $viseModsDir -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in @(".dll", ".asi") }).Count
    }
    $orphanViperMods = (-not $enabled) -and (($enabledViperDlls.Count + $enabledViseCount) -gt 0)
    if ($orphanViperMods) {
        $warnings.Add("Enabled VIper/VISE mods exist while VIper Framework is disabled.")
    }

    return [PSCustomObject]@{
        Ok               = ($errors.Count -eq 0)
        Installed        = $installed
        CoreVersion      = $coreVer
        NeedsCompatEnv   = $needsCompatEnv
        HasLegacyPadHost = ($legacyMods.Count -gt 0)
        LegacyMods       = @($legacyMods.ToArray())
        AgeDays          = $ageDays
        Warnings         = @($warnings.ToArray())
        Errors           = @($errors.ToArray())
    }
}

function Assert-VisualGuardLedgerClean {
    param([Parameter(Mandatory = $true)][string]$LedgerPath)
    if (-not (Test-Path -LiteralPath $LedgerPath -PathType Leaf)) {
        return [PSCustomObject]@{
            Passed       = $true
            LedgerExists = $false
            PendingCount = 0
            PendingIds   = @()
        }
    }
    $lines = [System.IO.File]::ReadAllLines($LedgerPath)
    $headerPending = 0
    $pendingIds = New-Object System.Collections.Generic.List[string]
    foreach ($ln in $lines) {
        if ($ln -match 'Pending triage:\*\*\s*(\d+)') {
            $headerPending = [int]$Matches[1]
        }
        if ($ln -match '^\|\s*`([^`]+)`\s*\|.*\|\s*`pending`\s*\|') {
            $pendingIds.Add($Matches[1])
        }
    }
    $effectivePending = [Math]::Max($headerPending, $pendingIds.Count)
    if ($effectivePending -gt 0) {
        $idHint = if ($pendingIds.Count -gt 0) { " ($($pendingIds -join ', '))" } else { "" }
        throw "Visual-Guard gate FAILED: VG_PENDING=$effectivePending in '$LedgerPath'$idHint. Inspect crops and tag every pending run via visual-guard\run-visual-guard.ps1 -Action verdict before shipping."
    }
    return [PSCustomObject]@{
        Passed       = $true
        LedgerExists = $true
        PendingCount = 0
        PendingIds   = @()
    }
}

function Assert-ReleasePackageHygiene {
    param(
        [Parameter(Mandatory = $true)][string]$ReleaseDir,
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][string[]]$AssetPaths,
        [switch]$ForPublish
    )
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $violations = New-Object System.Collections.Generic.List[string]
    $checkedZips = 0
    $checkedEntries = 0

    foreach ($fp in $AssetPaths) {
        $leaf = Split-Path -Leaf $fp
        if ($ForPublish -and ($leaf -match '(?i)diag|symbols|\.pdb$')) {
            $violations.Add("Forbidden public release asset: '$leaf' (NO diag or PDB zips in public releases)")
        }
        if ($leaf -like "*.zip" -and (Test-Path -LiteralPath $fp -PathType Leaf)) {
            $checkedZips++
            $isSlimPublicZip = ($leaf -ieq "Buttercream-Win11.zip") -or ($leaf -ieq "ButterCreme-Launcher.zip")
            $zip = [System.IO.Compression.ZipFile]::OpenRead($fp)
            try {
                foreach ($entry in $zip.Entries) {
                    $checkedEntries++
                    $en = $entry.FullName
                    if ($en -match '(?i)\.pdb$') {
                        $violations.Add("PDB leaked inside ${leaf}: '$en'")
                    }
                    if ($isSlimPublicZip -and ($en -match '(?i)(?:^|[\\/])(?:larp-diag|ButterCream-diag)\.exe$|(?:^|[\\/])diag-version\.txt$')) {
                        $violations.Add("Diag artifact leaked inside ${leaf}: '$en'")
                    }
                }
            } finally {
                $zip.Dispose()
            }
        }
    }

    if ($violations.Count -gt 0) {
        throw ("Release package hygiene audit FAILED for '$ReleaseDir':`n  - " + ($violations -join "`n  - "))
    }
    return [PSCustomObject]@{
        Passed         = $true
        CheckedZips    = $checkedZips
        CheckedEntries = $checkedEntries
    }
}

function Get-FileSha256Short([string]$Path) {
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { return "" }
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Find-TracyCaptureExe {
    $roots = @()
    if ($env:LARP_TRACY_DIR) { $roots += $env:LARP_TRACY_DIR }
    $roots += @(
        (Join-Path $repoRoot "bin"),
        "C:\Tools\Tracy*",
        "C:\Program Files\Tracy*",
        "$workspaceRoot\tools\tracy*",
        "$env:USERPROFILE\Downloads\tracy*"
    )
    $cmd = Get-Command "tracy-capture.exe" -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { return $cmd.Source }
    foreach ($r in $roots) {
        $hit = Get-Item -Path (Join-Path $r "tracy-capture.exe") -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

function Find-NewestProfileRunAfter([string]$OutRoot, [string]$LabelSubstr, [datetime]$SinceUtc) {
    if (-not (Test-Path -LiteralPath $OutRoot -PathType Container)) { return $null }
    return (Get-ChildItem -LiteralPath $OutRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTimeUtc -ge $SinceUtc.AddSeconds(-2) -and $_.Name -like "*$LabelSubstr*" } |
        Sort-Object LastWriteTimeUtc -Descending |
        Select-Object -First 1)
}

function Build-ProfilerArtifactsMarkdown([int]$TierNum, [array]$Artifacts, [string]$SingleBinarySha = "", [string]$GateSummary = "") {
    if (-not $Artifacts -or $Artifacts.Count -eq 0) { return "" }
    $sb = New-Object System.Text.StringBuilder
    $hdr = if ($TierNum -eq 3) {
        "### Fresh Tier 3 Single-Binary 11-Tool Ship Gate Captures"
    } else {
        "### Live Tier $TierNum Profiler Captures"
    }
    [void]$sb.AppendLine($hdr)
    [void]$sb.AppendLine("")
    if ($SingleBinarySha) {
        [void]$sb.AppendLine("- **Release Single-Binary SHA256:** ``$SingleBinarySha``")
    }
    if ($GateSummary) {
        [void]$sb.AppendLine("- **Gate Checks:** $GateSummary")
    }
    if ($SingleBinarySha -or $GateSummary) {
        [void]$sb.AppendLine("")
    }
    [void]$sb.AppendLine("| # | Tool | Mode | Binary | Status | Artifact |")
    [void]$sb.AppendLine("| ---: | --- | --- | --- | --- | --- |")
    $idx = 0
    foreach ($a in $Artifacts) {
        $idx++
        $binCol = if ($null -ne $a.PSObject.Properties['Binary'] -and $a.Binary) { [string]$a.Binary } else { "release" }
        [void]$sb.AppendLine("| $idx | ``$($a.Tool)`` | ``$($a.Mode)`` | ``$binCol`` | $($a.Status) | ``$($a.Path)`` |")
    }
    [void]$sb.AppendLine("")
    return $sb.ToString()
}

function Find-LatestBaselineRun([string]$OutRoot, [string]$ModeName, [string]$PreferredPreset) {
    if (-not (Test-Path -LiteralPath $OutRoot -PathType Container)) { return $null }
    $dirs = Get-ChildItem -LiteralPath $OutRoot -Directory -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending
    $fallback = $null
    foreach ($d in $dirs) {
        $sp = Join-Path $d.FullName "summary.json"
        if (-not (Test-Path -LiteralPath $sp -PathType Leaf)) { continue }
        try {
            $j = Get-Content -LiteralPath $sp -Raw -Encoding UTF8 | ConvertFrom-Json
        } catch { continue }
        if ($j.profile -ne "release" -or $j.mode -ne $ModeName) { continue }
        if ($j.combined -and ([double]$j.combined.frames -le 0)) { continue }
        if ($j.preset -eq $PreferredPreset) {
            return [PSCustomObject]@{ Path = $d.FullName; Name = $d.Name; Preset = $j.preset; GitHead = $j.git_head; Exact = $true }
        }
        if (-not $fallback -and ($j.schema -eq "tour-v1")) {
            $fallback = [PSCustomObject]@{ Path = $d.FullName; Name = $d.Name; Preset = $j.preset; GitHead = $j.git_head; Exact = $false }
        }
    }
    return $fallback
}

function Find-NewestRunAfter([string]$OutRoot, [string]$LabelSubstr, [datetime]$SinceUtc) {
    if (-not (Test-Path -LiteralPath $OutRoot -PathType Container)) { return $null }
    $cand = Get-ChildItem -LiteralPath $OutRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTimeUtc -ge $SinceUtc.AddSeconds(-2) -and $_.Name -like "*$LabelSubstr*" } |
        Sort-Object LastWriteTimeUtc -Descending |
        Select-Object -First 1
    if ($cand -and (Test-Path -LiteralPath (Join-Path $cand.FullName "summary.json") -PathType Leaf)) {
        return $cand.FullName
    }
    return $null
}

function Format-Signed([double]$Val, [string]$Fmt = "F1", [string]$Suffix = "") {
    $sign = if ($Val -ge 0) { "+" } else { "" }
    return ("{0}{1}{2}" -f $sign, $Val.ToString($Fmt, [System.Globalization.CultureInfo]::InvariantCulture), $Suffix)
}

function Build-HandoffDeltaMarkdown([string]$HandoffTitle, [string]$ReleaseTag, [string]$CommitSha, [string]$Branch, [int]$TierNum, [string]$SummaryNotes, [array]$Runs) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm")
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine("## $HandoffTitle — Tag ``$ReleaseTag`` (Tier $TierNum | ``$CommitSha`` on ``$Branch`` | $ts)")
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("> $SummaryNotes")
    [void]$sb.AppendLine("")

    foreach ($r in $Runs) {
        $cur = Get-Content -LiteralPath (Join-Path $r.AfterDir "summary.json") -Raw -Encoding UTF8 | ConvertFrom-Json
        $base = $null
        if ($r.BaseDir -and (Test-Path -LiteralPath (Join-Path $r.BaseDir "summary.json") -PathType Leaf)) {
            $base = Get-Content -LiteralPath (Join-Path $r.BaseDir "summary.json") -Raw -Encoding UTF8 | ConvertFrom-Json
        }
        $modeLabel = $r.Mode.ToUpperInvariant()
        if ($base) {
            $exactNote = if ($base.preset -ne $cur.preset) { " *(cross-preset fallback: ``$($base.preset)`` vs ``$($cur.preset)``)*" } else { "" }
            [void]$sb.AppendLine("### $modeLabel (``$($cur.preset)``) — Baseline ``$($base.run_name)`` (``$($base.git_head)``) -> After ``$($cur.run_name)`` (``$($cur.git_head)``)$exactNote")
            [void]$sb.AppendLine("")
            [void]$sb.AppendLine("| Metric | Baseline | After | Delta |")
            [void]$sb.AppendLine("| --- | ---: | ---: | ---: |")
            foreach ($pair in @(
                @{ Key = "combined"; Name = "Overall Tour Avg FPS"; Field = "avg_fps"; Unit = " FPS"; Pct = $true },
                @{ Key = "combined"; Name = "Overall Tour 1% Low"; Field = "true_1pct_low_fps"; Unit = " FPS"; Pct = $false },
                @{ Key = "combined"; Name = "Overall Tour 0.1% Low"; Field = "true_01pct_low_fps"; Unit = " FPS"; Pct = $false },
                @{ Key = "standing"; Name = "Steady Hold Avg FPS"; Field = "avg_fps"; Unit = " FPS"; Pct = $true },
                @{ Key = "standing"; Name = "Steady Hold 1% Low"; Field = "true_1pct_low_fps"; Unit = " FPS"; Pct = $false },
                @{ Key = "motion"; Name = "Camera Pan Avg FPS"; Field = "avg_fps"; Unit = " FPS"; Pct = $true },
                @{ Key = "motion"; Name = "Camera Pan 1% Low"; Field = "true_1pct_low_fps"; Unit = " FPS"; Pct = $false },
                @{ Key = "combined"; Name = "Overall p99 Frame Time"; Field = "p99_ms"; Unit = " ms"; Pct = $false },
                @{ Key = "combined"; Name = "Overall Worst Frame Time"; Field = "worst_ms"; Unit = " ms"; Pct = $false },
                @{ Key = "combined"; Name = "Hitches >=33 ms"; Field = "hitches_33ms"; Unit = ""; Pct = $false; Int = $true },
                @{ Key = "combined"; Name = "Hitches >=100 ms"; Field = "hitches_100ms"; Unit = ""; Pct = $false; Int = $true }
            )) {
                $bSec = $base.($pair.Key)
                $cSec = $cur.($pair.Key)
                if (-not $bSec -or -not $cSec) { continue }
                if ($null -eq $bSec.PSObject.Properties[$pair.Field] -or $null -eq $cSec.PSObject.Properties[$pair.Field]) { continue }
                $bv = [double]$bSec.($pair.Field)
                $cv = [double]$cSec.($pair.Field)
                $dv = $cv - $bv
                if ($pair.Int) {
                    $dStr = if ($dv -ge 0) { "+$([int]$dv)" } else { "$([int]$dv)" }
                    [void]$sb.AppendLine("| $($pair.Name) | $([int]$bv) | **$([int]$cv)** | ``$dStr`` |")
                } else {
                    $dFmt = Format-Signed $dv "F1" $pair.Unit
                    if ($pair.Pct -and $bv -gt 0) {
                        $pctStr = Format-Signed (($dv / $bv) * 100.0) "F1" "%"
                        $dFmt = "$dFmt ($pctStr)"
                    }
                    [void]$sb.AppendLine(("| {0} | {1:F1}{2} | **{3:F1}{2}** | ``{4}`` |" -f $pair.Name, $bv, $pair.Unit, $cv, $dFmt))
                }
            }
            $bPrep = [double]$base.cpu_prep_avg_ms; $cPrep = [double]$cur.cpu_prep_avg_ms
            $bVram = [double]$base.gpu_combined.peak_vram_mb; $cVram = [double]$cur.gpu_combined.peak_vram_mb
            $bRam = [double]$base.ram_private_peak_mb; $cRam = [double]$cur.ram_private_peak_mb
            [void]$sb.AppendLine(("| CPU Prep Avg | {0:F2} ms | **{1:F2} ms** | ``{2}`` |" -f $bPrep, $cPrep, (Format-Signed ($cPrep - $bPrep) "F2" " ms")))
            [void]$sb.AppendLine(("| Peak VRAM | {0:F0} MiB | **{1:F0} MiB** | ``{2}`` |" -f $bVram, $cVram, (Format-Signed ($cVram - $bVram) "F0" " MiB")))
            [void]$sb.AppendLine(("| Peak Private RAM | {0:F0} MB | **{1:F0} MB** | ``{2}`` |" -f $bRam, $cRam, (Format-Signed ($cRam - $bRam) "F0" " MB")))
            [void]$sb.AppendLine("")

            if ($cur.scenes -and $base.scenes) {
                $baseMap = @{}
                foreach ($bs in $base.scenes) { $baseMap[$bs.scene_id] = $bs }
                if (@($cur.scenes).Count -gt 0) {
                    [void]$sb.AppendLine("| Scene | Steady Avg (Delta) | Steady 1% Low (Delta) | Pan Avg (Delta) | Pan 1% Low (Delta) |")
                    [void]$sb.AppendLine("| --- | ---: | ---: | ---: | ---: |")
                    foreach ($cs in $cur.scenes) {
                        if ($baseMap.ContainsKey($cs.scene_id)) {
                            $bs = $baseMap[$cs.scene_id]
                            $dsAvg = [double]$cs.steady_hold.avg_fps - [double]$bs.steady_hold.avg_fps
                            $ds1p = [double]$cs.steady_hold.true_1pct_low_fps - [double]$bs.steady_hold.true_1pct_low_fps
                            $dpAvg = [double]$cs.camera_pan.avg_fps - [double]$bs.camera_pan.avg_fps
                            $dp1p = [double]$cs.camera_pan.true_1pct_low_fps - [double]$bs.camera_pan.true_1pct_low_fps
                            [void]$sb.AppendLine(("| ``{0}`` | {1:F1} (``{2}``) | {3:F1} (``{4}``) | {5:F1} (``{6}``) | {7:F1} (``{8}``) |" -f `
                                $cs.scene_id,
                                [double]$cs.steady_hold.avg_fps, (Format-Signed $dsAvg "F1"),
                                [double]$cs.steady_hold.true_1pct_low_fps, (Format-Signed $ds1p "F1"),
                                [double]$cs.camera_pan.avg_fps, (Format-Signed $dpAvg "F1"),
                                [double]$cs.camera_pan.true_1pct_low_fps, (Format-Signed $dp1p "F1")))
                        } else {
                            [void]$sb.AppendLine(("| ``{0}`` | {1:F1} (``new``) | {2:F1} (``new``) | {3:F1} (``new``) | {4:F1} (``new``) |" -f `
                                $cs.scene_id,
                                [double]$cs.steady_hold.avg_fps,
                                [double]$cs.steady_hold.true_1pct_low_fps,
                                [double]$cs.camera_pan.avg_fps,
                                [double]$cs.camera_pan.true_1pct_low_fps))
                        }
                    }
                    [void]$sb.AppendLine("")
                }
            }
        } else {
            [void]$sb.AppendLine("### $modeLabel (``$($cur.preset)``) — First Baseline Captured: ``$($cur.run_name)`` (``$($cur.git_head)``)")
            [void]$sb.AppendLine("")
            [void]$sb.AppendLine(('- Overall Tour: Avg **{0:F1} FPS** | 1% Low **{1:F1} FPS** | 0.1% Low **{2:F1} FPS** | p99 `{3:F1} ms` | >=33ms `{4}` | >=100ms `{5}`' -f `
                [double]$cur.combined.avg_fps, [double]$cur.combined.true_1pct_low_fps, [double]$cur.combined.true_01pct_low_fps, `
                [double]$cur.combined.p99_ms, [int]$cur.combined.hitches_33ms, [int]$cur.combined.hitches_100ms))
            [void]$sb.AppendLine(('- Subsystems: CPU Prep `{0:F2} ms` | Peak VRAM `{1:F0} MiB` | Peak Private RAM `{2:F0} MB`' -f `
                [double]$cur.cpu_prep_avg_ms, [double]$cur.gpu_combined.peak_vram_mb, [double]$cur.ram_private_peak_mb))
            if ($cur.scenes -and @($cur.scenes).Count -gt 0) {
                [void]$sb.AppendLine("")
                [void]$sb.AppendLine("| Scene | Steady Avg | Steady 1% Low | Pan Avg | Pan 1% Low |")
                [void]$sb.AppendLine("| --- | ---: | ---: | ---: | ---: |")
                foreach ($cs in $cur.scenes) {
                    [void]$sb.AppendLine(("| ``{0}`` | {1:F1} | {2:F1} | {3:F1} | {4:F1} |" -f `
                        $cs.scene_id,
                        [double]$cs.steady_hold.avg_fps,
                        [double]$cs.steady_hold.true_1pct_low_fps,
                        [double]$cs.camera_pan.avg_fps,
                        [double]$cs.camera_pan.true_1pct_low_fps))
                }
            }
            [void]$sb.AppendLine("")
        }
        [void]$sb.AppendLine("- Full report: ``$(Join-Path $r.AfterDir 'report.md')``")
        [void]$sb.AppendLine("")
    }
    [void]$sb.AppendLine("---")
    [void]$sb.AppendLine("")
    return $sb.ToString()
}

function Get-NextSemverTag([string]$BumpKind) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $tags = @()
    try {
        $tags = @(& git -c safe.directory=* -C $repoRoot tag --sort=-v:refname 2>$null)
    } finally {
        $ErrorActionPreference = $prevEap
    }
    $best = $null
    foreach ($t in $tags) {
        $clean = $t.Trim()
        if ($clean -match '^(\d+)\.(\d+)\.(\d+)$') {
            $best = [PSCustomObject]@{
                Major = [int]$Matches[1]
                Minor = [int]$Matches[2]
                Patch = [int]$Matches[3]
            }
            break
        }
    }
    if (-not $best) { return "1.0.0" }
    if ($BumpKind -eq "patch") {
        return ("{0}.{1}.{2}" -f $best.Major, $best.Minor, ($best.Patch + 1))
    }
    return ("{0}.{1}.0" -f $best.Major, ($best.Minor + 1))
}

function Test-TagExists([string]$TagName) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $hit = & git -c safe.directory=* -C $repoRoot tag -l $TagName 2>$null
        return (-not [string]::IsNullOrWhiteSpace(($hit -join "")))
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Find-GitHubCli {
    $cmd = Get-Command gh -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { return $cmd.Source }
    $candidates = @(
        "C:\Program Files\GitHub CLI\gh.exe",
        "C:\Program Files (x86)\GitHub CLI\gh.exe"
    )
    if ($env:LOCALAPPDATA) {
        $candidates += (Join-Path $env:LOCALAPPDATA "Programs\GitHub CLI\gh.exe")
    }
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            return $candidate
        }
    }
    return $null
}

function Expand-ListArg([string[]]$Items, [switch]$SplitComma) {
    $out = New-Object System.Collections.Generic.List[string]
    $sepPattern = if ($SplitComma) { '[;|,]' } else { '[;|]' }
    foreach ($raw in $Items) {
        if ([string]::IsNullOrWhiteSpace($raw)) { continue }
        foreach ($piece in ($raw -split $sepPattern)) {
            $trimmed = $piece.Trim()
            if (-not [string]::IsNullOrWhiteSpace($trimmed)) {
                [void]$out.Add($trimmed)
            }
        }
    }
    return $out.ToArray()
}

function Format-ModeDisplayName([string]$ModeName) {
    switch ($ModeName.ToLowerInvariant()) {
        "maxfps" { return "Max FPS" }
        "1440p"  { return "1440p" }
        "infgpu" { return "InfGPU (CPU)" }
        default  { return $ModeName }
    }
}

function Build-ReleaseNotesMarkdown(
    [string]$ReleaseTag,
    [string]$SummaryNotes,
    [string[]]$ThemeList,
    [string[]]$HighlightList,
    [string[]]$CreditList,
    [string]$LauncherRepoSlug,
    [array]$Runs
) {
    $sb = New-Object System.Text.StringBuilder

    # 1. Performance-repo disclaimer (mandatory at top)
    [void]$sb.AppendLine('> **Heads up:** ButterCream is a **performance-focused** repo, not a visual-accuracy repo — expect graphical glitches.')
    [void]$sb.AppendLine('')

    # 2. Overarching themes & user-facing highlights (results-focused, minimal technical jargon)
    [void]$sb.AppendLine(('## What''s New in {0}' -f $ReleaseTag))
    [void]$sb.AppendLine('')
    if ($ThemeList -and $ThemeList.Count -gt 0) {
        foreach ($t in $ThemeList) {
            [void]$sb.AppendLine(('- {0}' -f $t))
        }
    } else {
        [void]$sb.AppendLine(('- {0}' -f $SummaryNotes))
    }
    [void]$sb.AppendLine('')

    if ($HighlightList -and $HighlightList.Count -gt 0) {
        [void]$sb.AppendLine('### Highlights & Fixes')
        [void]$sb.AppendLine('')
        foreach ($h in $HighlightList) {
            [void]$sb.AppendLine(('- {0}' -f $h))
        }
        [void]$sb.AppendLine('')
    }

    # 3. Performance increases (Baseline -> After Tour-Explosion / + 3x HighwayGlide results)
    if ($Runs -and $Runs.Count -gt 0) {
        $hasHwy = $false
        foreach ($r in $Runs) {
            $cp = Join-Path $r.AfterDir "summary.json"
            if (Test-Path -LiteralPath $cp -PathType Leaf) {
                try {
                    $cj = Get-Content -LiteralPath $cp -Raw -Encoding UTF8 | ConvertFrom-Json
                    if ($cj.preset -eq "tour-explosion_highway") { $hasHwy = $true; break }
                } catch {}
            }
        }
        $perfHeading = if ($hasHwy) { '## Performance Results (`Tour-Explosion + 3x HighwayGlide`)' } else { '## Performance Results (`Tour-Explosion`)' }
        [void]$sb.AppendLine($perfHeading)
        [void]$sb.AppendLine('')
        [void]$sb.AppendLine('| Preset | Avg FPS | 1% Low | Steady Avg | Hitches (>=33ms) | Peak VRAM |')
        [void]$sb.AppendLine('| --- | ---: | ---: | ---: | ---: | ---: |')

        foreach ($r in $Runs) {
            $curPath = Join-Path $r.AfterDir "summary.json"
            if (-not (Test-Path -LiteralPath $curPath -PathType Leaf)) { continue }
            $cur = Get-Content -LiteralPath $curPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $base = $null
            if ($r.BaseDir -and (Test-Path -LiteralPath (Join-Path $r.BaseDir "summary.json") -PathType Leaf)) {
                $base = Get-Content -LiteralPath (Join-Path $r.BaseDir "summary.json") -Raw -Encoding UTF8 | ConvertFrom-Json
            }

            $presetLabel = Format-ModeDisplayName $r.Mode
            $cAvg = [double]$cur.combined.avg_fps
            $c1p = [double]$cur.combined.true_1pct_low_fps
            $cStd = [double]$cur.standing.avg_fps
            $cHasHit = ($null -ne $cur.combined.PSObject.Properties['hitches_33ms'])
            $cHit = if ($cHasHit) { [int]$cur.combined.hitches_33ms } else { 0 }
            $cVram = [double]$cur.gpu_combined.peak_vram_mb

            if ($base) {
                $bAvg = [double]$base.combined.avg_fps
                $b1p = [double]$base.combined.true_1pct_low_fps
                $bStd = [double]$base.standing.avg_fps
                $bHasHit = ($null -ne $base.combined.PSObject.Properties['hitches_33ms'])
                $bHit = if ($bHasHit) { [int]$base.combined.hitches_33ms } else { 0 }
                $bVram = [double]$base.gpu_combined.peak_vram_mb

                $dAvg = $cAvg - $bAvg
                $dAvgPct = if ($bAvg -gt 0) { Format-Signed (($dAvg / $bAvg) * 100.0) "F1" "%" } else { "+0.0%" }
                $avgCell = '**{0:F1} FPS** (`{1}` / `{2}`)' -f $cAvg, (Format-Signed $dAvg "F1" " FPS"), $dAvgPct
                $lowCell = '**{0:F1} FPS** (`{1}`)' -f $c1p, (Format-Signed ($c1p - $b1p) "F1" " FPS")
                $stdCell = '**{0:F1} FPS** (`{1}`)' -f $cStd, (Format-Signed ($cStd - $bStd) "F1" " FPS")
                if ($cHasHit -and $bHasHit) {
                    $dHit = $cHit - $bHit
                    $dHitStr = if ($dHit -ge 0) { "+$dHit" } else { "$dHit" }
                    $hitCell = '**{0}** (`{1}`)' -f $cHit, $dHitStr
                } elseif ($cHasHit) {
                    $hitCell = '**{0}**' -f $cHit
                } else {
                    $hitCell = 'n/a'
                }
                $vramCell = '**{0:F0} MiB** (`{1}`)' -f $cVram, (Format-Signed ($cVram - $bVram) "F0" " MiB")
            } else {
                $avgCell = '**{0:F1} FPS**' -f $cAvg
                $lowCell = '**{0:F1} FPS**' -f $c1p
                $stdCell = '**{0:F1} FPS**' -f $cStd
                $hitCell = '**{0}**' -f $cHit
                $vramCell = '**{0:F0} MiB**' -f $cVram
            }

            [void]$sb.AppendLine(('| **{0}** | {1} | {2} | {3} | {4} | {5} |' -f $presetLabel, $avgCell, $lowCell, $stdCell, $hitCell, $vramCell))
        }
        [void]$sb.AppendLine('')
        [void]$sb.AppendLine('_Full scene-by-scene numbers are in the attached `HANDOFF-DELTAS.md`._')
        [void]$sb.AppendLine('')
    }

    # 4. Quickest way to get started (always included -> portable launcher)
    $launcherLatestUrl = 'https://github.com/{0}/releases/latest' -f $LauncherRepoSlug
    [void]$sb.AppendLine('## Quickest Way to Get Started')
    [void]$sb.AppendLine('')
    [void]$sb.AppendLine(('1. Download **`ButterCreme-Launcher.zip`** from the [ButterCream Launcher Releases]({0}) page (or from the assets below).' -f $launcherLatestUrl))
    [void]$sb.AppendLine('2. Extract it anywhere and run **`ButterCream-Launcher.bat`** (or legacy `ButterCreme-Launcher.bat`).')
    [void]$sb.AppendLine(('3. Select **`{0}`** in the version picker and click **Install Normal Build**.' -f $ReleaseTag))
    [void]$sb.AppendLine('4. Point the launcher to your v1.0.2.1 game files, click **Download DLLs** if prompted, pick your preset (**Max FPS**, **Series X**, or **1440p -> 4K**), and hit **Launch**.')
    if (-not [string]::IsNullOrWhiteSpace($MirrorGameRepoUrl)) {
        $mlPart = if (-not [string]::IsNullOrWhiteSpace($MirrorLauncherRepoUrl)) { (' | Launcher mirror: [{0}]({0}/releases)' -f $MirrorLauncherRepoUrl.TrimEnd('/')) } else { '' }
        [void]$sb.AppendLine(('- **Backup mirror:** [{0}]({0}/releases){1}' -f $MirrorGameRepoUrl.TrimEnd('/'), $mlPart))
    }
    [void]$sb.AppendLine('')

    # 5. Credits (ONLY names or repos ported in THIS tag — NO technical explanations)
    if ($CreditList -and $CreditList.Count -gt 0) {
        [void]$sb.AppendLine('## Credits')
        [void]$sb.AppendLine('')
        foreach ($c in $CreditList) {
            [void]$sb.AppendLine(('- {0}' -f $c))
        }
        [void]$sb.AppendLine('')
    }

    return $sb.ToString()
}

Push-Location -LiteralPath $repoRoot
try {
    if ([string]::IsNullOrWhiteSpace($Tag)) {
        $Tag = Get-NextSemverTag $Bump
    }
    if (-not $SkipTag -and (Test-TagExists $Tag)) {
        throw "Git tag '$Tag' already exists! Pass an explicit unused -Tag <X.Y.Z>."
    }

    $themeList = Expand-ListArg $Themes
    $highlightList = Expand-ListArg $Highlights
    $creditList = Expand-ListArg $Credits -SplitComma
    $ghExe = Find-GitHubCli

    if (-not [string]::IsNullOrWhiteSpace($ReleaseBodyFile)) {
        if (-not (Test-Path -LiteralPath $ReleaseBodyFile -PathType Leaf)) {
            throw "ReleaseBodyFile not found: $ReleaseBodyFile"
        }
    }

    $summaryNotes = if (-not [string]::IsNullOrWhiteSpace($Notes)) {
        $Notes.Trim()
    } elseif ($themeList.Count -gt 0) {
        ($themeList -join "; ")
    } else {
        "Completed $HandoffName (Tier $Tier verified build)."
    }

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $branchName = ((& git -c safe.directory=* -C $repoRoot rev-parse --abbrev-ref HEAD 2>$null) | Select-Object -First 1)
    if ($branchName) { $branchName = $branchName.ToString().Trim() } else { $branchName = "unknown" }
    $dirtyLines = @(& git -c safe.directory=* -C $repoRoot status --porcelain 2>$null)
    $ErrorActionPreference = $prevEap

    if (-not $SkipPublish -and ($IncludeDiag -or $IncludeSymbols)) {
        throw "Refusing to publish public release with -IncludeDiag or -IncludeSymbols (NO diag/PDB zips in public releases; pass -SkipPublish for local-only diagnostics packaging)."
    }

    $preferredBenchPreset = if ($Tier -eq 3) { "tour-explosion_highway" } else { "tour-explosion" }
    $resolvedBaseMaxFps = $BaselineMaxFpsDir
    $resolvedBase1440p = $Baseline1440pDir
    $resolvedBaseInfGpu = $BaselineInfGpuDir
    if (-not $SkipBench) {
        if ([string]::IsNullOrWhiteSpace($resolvedBaseMaxFps)) {
            $autoMax = Find-LatestBaselineRun $BenchOutRoot "maxfps" $preferredBenchPreset
            if ($autoMax) { $resolvedBaseMaxFps = $autoMax.Path }
        }
        if ([string]::IsNullOrWhiteSpace($resolvedBase1440p)) {
            $auto1440 = Find-LatestBaselineRun $BenchOutRoot "1440p" $preferredBenchPreset
            if ($auto1440) { $resolvedBase1440p = $auto1440.Path }
        }
        if ($Tier -eq 3 -and [string]::IsNullOrWhiteSpace($resolvedBaseInfGpu)) {
            $autoInf = Find-LatestBaselineRun $BenchOutRoot "infgpu" $preferredBenchPreset
            if ($autoInf) { $resolvedBaseInfGpu = $autoInf.Path }
        }
    }

    Write-Host "======================================================================" -ForegroundColor Cyan
    Write-Host ("  ButterCream Handoff Closeout Gate (Tier $Tier)" + $(if ($DryRun) { " [DRY-RUN]" } else { "" })) -ForegroundColor Cyan
    Write-Host "======================================================================" -ForegroundColor Cyan
    Write-Host "  Handoff    : $HandoffName" -ForegroundColor White
    Write-Host "  Branch     : $branchName  (uncommitted paths: $($dirtyLines.Count))" -ForegroundColor Gray
    Write-Host "  Target Tag : $Tag" -ForegroundColor White
    Write-Host "  Notes      : $summaryNotes" -ForegroundColor Gray
    Write-Host "  Themes     : $(if ($themeList.Count -gt 0) { $themeList -join ' | ' } else { '(default from -Notes)' })" -ForegroundColor Gray
    if ($highlightList.Count -gt 0) {
        Write-Host "  Highlights : $($highlightList -join ' | ')" -ForegroundColor Gray
    }
    Write-Host "  Credits    : $(if ($creditList.Count -gt 0) { $creditList -join ', ' } else { '(none — pass -Credits if porting from other repos in this tag)' })" -ForegroundColor Gray
    Write-Host "  Base MaxFPS: $(if ($resolvedBaseMaxFps) { $resolvedBaseMaxFps } else { '(none found — will establish new baseline)' })" -ForegroundColor Gray
    Write-Host "  Base 1440p : $(if ($resolvedBase1440p) { $resolvedBase1440p } else { '(none found — will establish new baseline)' })" -ForegroundColor Gray
    if ($Tier -eq 3) {
        Write-Host "  Base InfGPU: $(if ($resolvedBaseInfGpu) { $resolvedBaseInfGpu } else { '(none found — will establish new baseline)' })" -ForegroundColor Gray
    }
    Write-Host "  Delta Log  : $deltaLedgerPath" -ForegroundColor Gray
    Write-Host "  Packager   : $packagerBat" -ForegroundColor Gray
    Write-Host "  GitHub Repo: $GameRepo  (publish: $(if ($SkipPublish) { 'SKIPPED' } else { 'YES (--latest)' }))" -ForegroundColor White
    Write-Host "  GitHub CLI : $(if ($ghExe) { $ghExe } else { '(NOT FOUND — install GitHub CLI or pass -SkipPublish)' })" -ForegroundColor $(if ($ghExe -or $SkipPublish) { "Gray" } else { "Yellow" })
    Write-Host ""

    if ($DryRun) {
        $gpuPreview = Get-PrimaryGpuVendor
        $cpuPreview = Get-PrimaryCpuVendor
        $vgPreview = Assert-VisualGuardLedgerClean -LedgerPath $visualGuardLedger
        Write-Host "[DRY-RUN] Planned Steps:" -ForegroundColor Yellow
        if (-not $SkipTests) { Write-Host "  1.  cargo test --workspace --lib" }
        if (-not $SkipClippy) { Write-Host "  1b. cargo clippy --workspace --all-targets" }
        if (-not $SkipBuild) {
            if ($Tier -eq 3) {
                $boltNote = if ($SkipBolt) { "SkipBolt" } else { "2 MiB BOLT (guest$(if ($BoltHostExe) { ' + host larp.bolt.exe' } else { '' }), source=$BoltSource, budget=${BoltHotBudgetMb}MiB)" }
                $pgoLine = ".\scripts\build-pgo.ps1  (2-stage MSVC LLVM PGO ThinLTO cgu=16 hot-callsite=0 + $boltNote; SteadyHold reset + BG_GFX==0 + SymbolMatch; NO diag/PDBs in public releases)"
                Write-Host "  2.  $pgoLine"
            } else {
                $t2Line = if ($IncludeDiag) { "cargo build --release -p larp; cargo build --profile diag -p larp --features diagnostics" } else { "cargo build --release -p larp  (Fat-LTO release only; no diag build)" }
                Write-Host "  2.  $t2Line"
            }
        }
        if (-not $SkipBench) {
            if ($Tier -eq 3) {
                Write-Host "  3.  buttercream-bench.ps1 -Tour explosion_highway.txt (8 scenes: keys_clear_noon -> 3x cold HighwayGlide -> 4x Vice City explosion) -Profile release across maxfps, 1440p, AND infgpu (enforcing BG_GFX == 0 on every run)"
            } else {
                $secMode = if ($PrimaryMode -eq "1440p") { "maxfps" } else { "1440p" }
                Write-Host "  3.  buttercream-bench.ps1 -Tour explosion -Profile release -Mode $PrimaryMode -CaptureWorld (-BaselineDir) AND -Tour smoke -Mode $secMode"
            }
        }
        if (-not $SkipProfilers) {
            $profTourPreview = if ($Tier -eq 3) { "explosion_highway.txt" } else { "explosion" }
            if ($Tier -eq 3 -and -not $AllowPartialSuite) {
                $pixXrayNote = if ($PixXrayFrame -gt 0) { "-XrayFrame $PixXrayFrame" } else { "in-world Ctrl+Alt+F12" }
                Write-Host "  3p. Fresh 11/11 Single-Binary Tier 3 Ship Gate (0 stale retained placeholders; single release SHA256 verified before & after):"
                Write-Host "      [1/11] etw        : release infgpu ($profTourPreview, 20s) + BG_GFX == 0"
                Write-Host "      [2/11] presentmon : release 1440p ($profTourPreview, 20s) + 100% Hardware: Independent Flip + BG_GFX == 0"
                Write-Host "      [3/11] uprof      : $(if ($cpuPreview -eq 'AMD') { "release infgpu assess + inst_access + data_access ($profTourPreview, 20s) + BG_GFX == 0" } else { "SKIP (non-AMD CPU: $cpuPreview)" })"
                Write-Host "      [4/11] tracy      : tracy infgpu ($profTourPreview, 30s, -Build) + BG_GFX == 0"
                Write-Host "      [5/11] f11        : release maxfps ($profTourPreview) + BG_GFX == 0"
                Write-Host "      [6/11] cardtimes  : diag-fast 1440p ($profTourPreview, 30s, -Build; local-only, never shipped)"
                Write-Host "      [7/11] nsys       : $(if ($gpuPreview -eq 'NVIDIA') { 'release maxfps (12s, injection-free --trace=wddm --gpu-metrics-devices=all)' } else { "SKIP (non-NVIDIA GPU: $gpuPreview)" })"
                Write-Host "      [8/11] ngfx       : $(if ($gpuPreview -eq 'NVIDIA') { "release 1440p ($profTourPreview, 55s delay, 1-frame GPU Trace)" } else { "SKIP (non-NVIDIA GPU: $gpuPreview)" })"
                Write-Host "      [9/11] pix        : release 1440p timing (5s pixtool.exe) AND unattended Release .wpix GPU capture (LARP_PIX=1 + xray.rs CaptureNextFrame, $pixXrayNote)"
                Write-Host "      [10/11] renderdoc : release 1440p single-frame .rdc (-CaptureAfterFrames 90)"
                Write-Host "      [11/11] vis-guard : $(if ($SkipVisualGuard) { 'SKIP (-SkipVisualGuard)' } else { "default + sx2k golden check + burst + ledger gate (currently VG_PENDING=$($vgPreview.PendingCount))" })"
            } else {
                $ngfxPreview = if ($gpuPreview -eq "NVIDIA") { "buttercream-profile.ps1 -Tool ngfx -Profile release -Mode 1440p -Tour $profTourPreview" } else { "SKIP (non-NVIDIA GPU: $gpuPreview)" }
                Write-Host "  3p. Live profiler captures (0 stale retained placeholders): $ngfxPreview  AND  buttercream-profile.ps1 -Tool tracy -Profile tracy -Mode infgpu -Tour $profTourPreview -DurationSeconds 30 -Build"
            }
        }
        if (-not $SkipBench) {
            Write-Host "  3b. Print Baseline -> After delta table, verify 0 stale placeholders & VG_PENDING == 0, and append to $deltaLedgerPath"
        }
        if (-not $SkipViperFreshnessCheck) {
            $vpDirPreview = if (-not [string]::IsNullOrWhiteSpace($ViperRootDir)) { $ViperRootDir } elseif ($env:LARP_VIPER_ROOT) { $env:LARP_VIPER_ROOT } else { $workspaceRoot }
            Write-Host "  3c. VIper freshness gate (R-2, root=$vpDirPreview; fail-closed on Tier 3 legacy pad_host mods)"
        }
        if (-not $SkipCommit) { Write-Host "  4a. git add -A; git commit (if working tree dirty)" }
        if (-not $SkipTag) { Write-Host "  4b. git tag -a $Tag -m `"$HandoffName : $summaryNotes`"" }
        if (-not $SkipPackage) {
            $pkgFlags = ""
            if ($IncludeDiag) { $pkgFlags += " -IncludeDiag" }
            if ($IncludeSymbols) { $pkgFlags += " -IncludeSymbols" }
            Write-Host "  5.  `"$packagerBat`" -Tag $Tag -Notes `"$summaryNotes`"$pkgFlags -NoPause  (slim assets + Assert-ReleasePackageHygiene: 0 diag/PDB leaks)"
        }
        if (-not $SkipPublish -and -not $SkipTag -and -not $SkipPackage) {
            $pushPreview = if ($branchName -eq "HEAD" -or $branchName -eq "unknown") { "git push origin refs/tags/$Tag" } else { "git push origin $branchName --follow-tags" }
            Write-Host "  6a. $pushPreview (+ mirror '$MirrorRemote')"
            Write-Host "  6b. gh release create $Tag Buttercream-Win11.zip ButterCreme-Launcher.zip manifest.json HANDOFF-DELTAS.md --repo $GameRepo --title `"ButterCream $Tag`" --notes-file RELEASE-NOTES.md --latest"
            if (-not $SkipMirror) {
                Write-Host "  6c. Publish-ForgejoRelease.ps1 -> $MirrorGameRepoUrl (-VerifyLatestDownload)"
            }
        } elseif ($SkipPublish) {
            Write-Host "  6.  (GitHub + mirror push & release publish skipped via -SkipPublish)"
        }
        Write-Host ""
        Write-Host "[DRY-RUN] Preview of RELEASE-NOTES.md (performance table populates after Step 3 benchmarks):" -ForegroundColor Yellow
        Write-Host "----------------------------------------------------------------------" -ForegroundColor DarkGray
        $previewNotes = if (-not [string]::IsNullOrWhiteSpace($ReleaseBodyFile)) {
            Get-Content -LiteralPath $ReleaseBodyFile -Raw -Encoding UTF8
        } else {
            Build-ReleaseNotesMarkdown -ReleaseTag $Tag -SummaryNotes $summaryNotes -ThemeList $themeList -HighlightList $highlightList -CreditList $creditList -LauncherRepoSlug $LauncherRepo -Runs @()
        }
        Assert-NoStaleProfilerPlaceholders -Content $previewNotes -SourceLabel "RELEASE-NOTES.md preview"
        Write-Host $previewNotes
        Write-Host "----------------------------------------------------------------------" -ForegroundColor DarkGray
        Write-Host "DRY-RUN OK." -ForegroundColor Green
        exit 0
    }

    $gateCheckBadges = New-Object System.Collections.Generic.List[string]

    # Automated pre-release VIper freshness gate (R-2; fail-fast before tests/build/bench, fail-closed on Tier 3 unless -SkipViperFreshnessCheck)
    if (-not $SkipViperFreshnessCheck) {
        $effectiveViperRoot = if (-not [string]::IsNullOrWhiteSpace($ViperRootDir)) {
            $ViperRootDir
        } elseif ($env:LARP_VIPER_ROOT) {
            $env:LARP_VIPER_ROOT
        } else {
            $workspaceRoot
        }
        $viperGate = Test-ViperFreshnessGate -RootDir $effectiveViperRoot
        foreach ($vw in $viperGate.Warnings) {
            Write-Warning "[R-2 VIper freshness] $vw"
        }
        if (-not $viperGate.Ok) {
            $errText = $viperGate.Errors -join "; "
            if ($Tier -eq 3) {
                throw "Pre-release VIper freshness gate (R-2) FAILED (Tier 3 fail-closed): $errText (pass -SkipViperFreshnessCheck to override)."
            }
            Write-Warning "[R-2 VIper freshness] $errText"
        } else {
            $vBadge = if ($viperGate.Installed) { "VIper=OK(v$($viperGate.CoreVersion))" } else { "VIper=absent(OK)" }
            $gateCheckBadges.Add($vBadge)
            Write-Host "  [R-2] VIper freshness gate PASS ($vBadge, warnings=$($viperGate.Warnings.Count))" -ForegroundColor Green
        }
    }

    # [1/6] Full workspace tests & clippy
    if (-not $SkipTests) {
        Write-Host "[1/6] Running full workspace unit tests..." -ForegroundColor Cyan
        & cargo test --workspace --lib
        if ($LASTEXITCODE -ne 0) { throw "Workspace unit tests failed (exit $LASTEXITCODE)." }
    }
    if (-not $SkipClippy) {
        Write-Host "[1b/6] Running cargo clippy..." -ForegroundColor Cyan
        & cargo clippy --workspace --all-targets
        if ($LASTEXITCODE -ne 0) { throw "cargo clippy failed (exit $LASTEXITCODE)." }
    }

    # [2/6] Release Build Gate (Tier 3 = 2-stage MSVC LLVM PGO ThinLTO cgu=16 hot-callsite=0 + optional 2 MiB BOLT; Tier 2 = Fat-LTO release; NO diag/PDBs in public releases)
    if (-not $SkipBuild) {
        $prevBcVersion = [Environment]::GetEnvironmentVariable("BC_VERSION", "Process")
        if (-not [string]::IsNullOrWhiteSpace($Tag)) {
            [Environment]::SetEnvironmentVariable("BC_VERSION", $Tag.Trim(), "Process")
        }
        try {
        if ($Tier -eq 3) {
            $pgoArgs = @{
                BoltHotBudgetMb = $BoltHotBudgetMb
                BoltSource      = $BoltSource
            }
            if ($HostBoltHotBudgetMb -gt 0) { $pgoArgs['HostBoltHotBudgetMb'] = $HostBoltHotBudgetMb }
            if ($BoltHostExe) { $pgoArgs['BoltHostExe'] = $true }
            if ($BoltUProfSessionDir) { $pgoArgs['BoltUProfSessionDir'] = $BoltUProfSessionDir }
            if ($BoltEtlPath) { $pgoArgs['BoltEtlPath'] = $BoltEtlPath }
            if ($BoltProfilePath -and $BoltProfilePath.Count -gt 0) { $pgoArgs['BoltProfilePath'] = $BoltProfilePath }
            if ($RequireBolt) { $pgoArgs['RequireBolt'] = $true }
            if ($SkipBolt) { $pgoArgs['SkipBolt'] = $true }
            if ($IncludeDiag) { $pgoArgs['AlsoBuildDiag'] = $true }
            Write-Host "[2/6] Running Tier 3 build: 2-stage MSVC LLVM PGO (ThinLTO cgu=16 hot-callsite=0) + 2 MiB BOLT..." -ForegroundColor Cyan
            & $pgoScript @pgoArgs
            if ($LASTEXITCODE -ne 0) { throw "build-pgo.ps1 failed (exit $LASTEXITCODE)." }
        } else {
            Write-Host "[2/6] Running Tier 2 build: Fat-LTO release (no PGO; no diag build for GitHub release)..." -ForegroundColor Cyan
            $sep = [char]0x1f
            $prevRustflags = [Environment]::GetEnvironmentVariable("CARGO_ENCODED_RUSTFLAGS", "Process")
            $baseFlags = @(
                "-C", "target-cpu=x86-64-v3",
                "-C", "target-feature=+crt-static"
            )
            $remapFlags = @(
                "--remap-path-prefix=$($env:USERPROFILE)=~",
                "--remap-path-prefix=$repoRoot=/src"
            )
            $combinedFlags = if ($prevRustflags) {
                @($prevRustflags) + $remapFlags
            } else {
                $baseFlags + $remapFlags
            }
            [Environment]::SetEnvironmentVariable("CARGO_ENCODED_RUSTFLAGS", ($combinedFlags -join $sep), "Process")
            try {
                & cargo build --release -p larp
                if ($LASTEXITCODE -ne 0) { throw "Fat-LTO release build failed (exit $LASTEXITCODE)." }
                if ($IncludeDiag) {
                    & cargo build --profile diag -p larp --features diagnostics
                    if ($LASTEXITCODE -ne 0) { throw "Fat-LTO diag build failed (exit $LASTEXITCODE)." }
                }
            } finally {
                [Environment]::SetEnvironmentVariable("CARGO_ENCODED_RUSTFLAGS", $prevRustflags, "Process")
            }
        }
        } finally {
            [Environment]::SetEnvironmentVariable("BC_VERSION", $prevBcVersion, "Process")
        }
    }

    # [3/6] Benchmarks + Fresh Single-Binary Profiler Gate (Tier 3 = 11/11 Suite) + Baseline -> After Deltas
    $safeSlug = ($HandoffName -replace '[^a-zA-Z0-9._-]', '_')
    $recordedRuns = @()
    $profilerArtifacts = @()
    $deltaMarkdown = ""
    $releaseExePath = Join-Path $repoRoot "target\release\larp.exe"
    $singleBinarySha = Get-FileSha256Short $releaseExePath
    $profilerTour = if ($Tier -eq 3) { & $combinedTourHelper -OutPath (Join-Path $BenchOutRoot "explosion_highway.txt") } else { "explosion" }

    if (-not $SkipBench) {
        Write-Host "[3/6] Running Tier $Tier verification benchmarks..." -ForegroundColor Cyan
        if ($Tier -eq 3) {
            $combinedTour = $profilerTour
            Write-Host "[3/6] Running Tier 3 tri-regime Tour-Explosion + 3x HighwayGlide (8 scenes, single boot; BG_GFX == 0 enforced)..." -ForegroundColor Cyan

            $lblMax = "$safeSlug-$Tag-maxfps"
            $t0 = (Get-Date).ToUniversalTime()
            $benchArgs = @{ Tour = $combinedTour; Profile = "release"; Mode = "maxfps"; Cycle = $Cycle; Label = $lblMax; OutRoot = $BenchOutRoot }
            if ($resolvedBaseMaxFps) { $benchArgs.BaselineDir = $resolvedBaseMaxFps }
            & $benchScript @benchArgs
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 maxfps Tour-Explosion + 3x HighwayGlide failed (exit $LASTEXITCODE)." }
            $afterMax = Find-NewestRunAfter $BenchOutRoot $lblMax $t0
            if ($afterMax) {
                $null = Assert-BgGfxZero -RunDir $afterMax -RunLabel $lblMax -RequireLogPresent
                $recordedRuns += [PSCustomObject]@{ Mode = "maxfps"; AfterDir = $afterMax; BaseDir = $resolvedBaseMaxFps }
            }

            $lbl1440 = "$safeSlug-$Tag-1440p"
            $t1 = (Get-Date).ToUniversalTime()
            $benchArgs2 = @{ Tour = $combinedTour; Profile = "release"; Mode = "1440p"; Cycle = $Cycle; Label = $lbl1440; OutRoot = $BenchOutRoot }
            if ($resolvedBase1440p) { $benchArgs2.BaselineDir = $resolvedBase1440p }
            & $benchScript @benchArgs2
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 1440p Tour-Explosion + 3x HighwayGlide failed (exit $LASTEXITCODE)." }
            $after1440 = Find-NewestRunAfter $BenchOutRoot $lbl1440 $t1
            if ($after1440) {
                $null = Assert-BgGfxZero -RunDir $after1440 -RunLabel $lbl1440 -RequireLogPresent
                $recordedRuns += [PSCustomObject]@{ Mode = "1440p"; AfterDir = $after1440; BaseDir = $resolvedBase1440p }
            }

            $lblInf = "$safeSlug-$Tag-infgpu"
            $t2 = (Get-Date).ToUniversalTime()
            $benchArgs3 = @{ Tour = $combinedTour; Profile = "release"; Mode = "infgpu"; Cycle = $Cycle; Label = $lblInf; OutRoot = $BenchOutRoot }
            if ($resolvedBaseInfGpu) { $benchArgs3.BaselineDir = $resolvedBaseInfGpu }
            & $benchScript @benchArgs3
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 infgpu Tour-Explosion + 3x HighwayGlide failed (exit $LASTEXITCODE)." }
            $afterInf = Find-NewestRunAfter $BenchOutRoot $lblInf $t2
            if ($afterInf) {
                $null = Assert-BgGfxZero -RunDir $afterInf -RunLabel $lblInf -RequireLogPresent
                $recordedRuns += [PSCustomObject]@{ Mode = "infgpu"; AfterDir = $afterInf; BaseDir = $resolvedBaseInfGpu }
            }
            $gateCheckBadges.Add("Tri-Regime Bench BG_GFX=0")

            $lblVis = "$safeSlug-$Tag-1440p-visual"
            & $benchScript -Tour smoke -Profile release -Mode 1440p -Cycle $Cycle -Label $lblVis -OutRoot $BenchOutRoot -CaptureWorld
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 1440p visual smoke failed (exit $LASTEXITCODE)." }
        } else {
            $secMode = if ($PrimaryMode -eq "1440p") { "maxfps" } else { "1440p" }
            $primaryBase = if ($PrimaryMode -eq "1440p") { $resolvedBase1440p } else { $resolvedBaseMaxFps }
            $lblPri = "$safeSlug-$Tag-$PrimaryMode"
            $t0 = (Get-Date).ToUniversalTime()
            $benchArgs = @{ Tour = "explosion"; Profile = "release"; Mode = $PrimaryMode; Cycle = $Cycle; Label = $lblPri; OutRoot = $BenchOutRoot; CaptureWorld = $true }
            if ($primaryBase) { $benchArgs.BaselineDir = $primaryBase }
            & $benchScript @benchArgs
            if ($LASTEXITCODE -ne 0) { throw "Tier 2 primary Tour-Explosion failed (exit $LASTEXITCODE)." }
            $afterPri = Find-NewestRunAfter $BenchOutRoot $lblPri $t0
            if ($afterPri) {
                $null = Assert-BgGfxZero -RunDir $afterPri -RunLabel $lblPri
                $recordedRuns += [PSCustomObject]@{ Mode = $PrimaryMode; AfterDir = $afterPri; BaseDir = $primaryBase }
            }

            $lblSec = "$safeSlug-$Tag-$secMode-smoke"
            & $benchScript -Tour smoke -Profile release -Mode $secMode -Cycle $Cycle -Label $lblSec -OutRoot $BenchOutRoot
            if ($LASTEXITCODE -ne 0) { throw "Tier 2 secondary smoke failed (exit $LASTEXITCODE)." }
        }
    }

    if (-not $SkipProfilers) {
        if (-not (Test-Path -LiteralPath $profileScript -PathType Leaf)) {
            throw "Missing profiler harness: $profileScript (refusing stale profiler reuse)."
        }
        if (-not $singleBinarySha) {
            throw "Missing release binary '$releaseExePath' for single-binary profiler gate."
        }
        $profileOutRoot = Join-Path $workspaceRoot "runs\buttercreme-profiles\release-gates\$Tag-tier$Tier"
        New-Item -ItemType Directory -Path $profileOutRoot -Force | Out-Null
        $gpuVendor = Get-PrimaryGpuVendor
        $cpuVendor = Get-PrimaryCpuVendor

        if ($Tier -eq 3 -and -not $AllowPartialSuite) {
            Write-Host ""
            Write-Host "=========== FRESH TIER 3 SINGLE-BINARY 11/11 SHIP GATE ===========" -ForegroundColor Cyan
            Write-Host "  Output Root : $profileOutRoot" -ForegroundColor Gray
            Write-Host "  Release SHA : $singleBinarySha" -ForegroundColor Gray
            Write-Host "  CPU / GPU   : $cpuVendor / $gpuVendor" -ForegroundColor Gray
            Write-Host "  Policy      : 11/11 fresh captures, 100% IndFlip, BG_GFX == 0, VG_PENDING == 0, 0 stale placeholders." -ForegroundColor Yellow

            # [1/11] Windows ETW (wpr CPU+GPU + xperf symbolication + offline PresentMon)
            $lblEtw = "$safeSlug-$Tag-etw-infgpu"
            $tStep = (Get-Date).ToUniversalTime()
            Write-Host "[3p 1/11] Capturing Windows ETW (-Tool etw -Profile release -Mode infgpu, 20s)..." -ForegroundColor Cyan
            & $profileScript -Tool etw -Profile release -Mode infgpu -Tour $profilerTour -DurationSeconds 20 -Label $lblEtw -OutRoot $profileOutRoot
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 [1/11] ETW capture failed (exit $LASTEXITCODE)." }
            $etwDir = Find-NewestProfileRunAfter $profileOutRoot $lblEtw $tStep
            $etwEtl = if ($etwDir) { Join-Path $etwDir.FullName "trace.etl" } else { "" }
            if (-not $etwDir -or -not (Test-Path -LiteralPath $etwEtl -PathType Leaf) -or ((Get-Item -LiteralPath $etwEtl).Length -le 0)) {
                throw "Tier 3 [1/11] ETW produced no non-empty trace.etl under '$profileOutRoot'."
            }
            $null = Assert-BgGfxZero -RunDir $etwDir.FullName -RunLabel $lblEtw
            $profilerArtifacts += [PSCustomObject]@{ Tool = "etw"; Mode = "infgpu"; Binary = "release"; Status = "CAPTURED (BG_GFX=0)"; Path = $etwEtl }

            # [2/11] Live borderless Intel PresentMon v2.6 (100% Hardware: Independent Flip enforced)
            $lblPm = "$safeSlug-$Tag-presentmon-1440p"
            $tStep = (Get-Date).ToUniversalTime()
            Write-Host "[3p 2/11] Capturing live PresentMon v2.6 (-Tool presentmon -Profile release -Mode 1440p, 20s)..." -ForegroundColor Cyan
            & $profileScript -Tool presentmon -Profile release -Mode 1440p -Tour $profilerTour -DurationSeconds 20 -Label $lblPm -OutRoot $profileOutRoot
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 [2/11] PresentMon capture failed (exit $LASTEXITCODE)." }
            $pmDir = Find-NewestProfileRunAfter $profileOutRoot $lblPm $tStep
            $pmCsv = if ($pmDir) { Join-Path $pmDir.FullName "presentmon.csv" } else { "" }
            $pmCheck = Assert-PresentMonIndFlip -CsvPath $pmCsv -AllowComposed:$AllowComposedFlip
            $null = Assert-BgGfxZero -RunDir $pmDir.FullName -RunLabel $lblPm
            $gateCheckBadges.Add("PresentMon IndFlip=$($pmCheck.IndFlipPct)% ($($pmCheck.IndFlipRows)/$($pmCheck.TotalRows))")
            $profilerArtifacts += [PSCustomObject]@{ Tool = "presentmon"; Mode = "1440p"; Binary = "release"; Status = "CAPTURED (IndFlip=$($pmCheck.IndFlipPct)%, BG_GFX=0)"; Path = $pmCsv }

            # [3/11] AMD uProf 6.0 (assess + inst_access + data_access on AMD CPU)
            if ($cpuVendor -ne "AMD") {
                Write-Warning "[3p 3/11] CPU vendor is '$cpuVendor' (non-AMD): gracefully skipping AMD uProf PMCs."
                $profilerArtifacts += [PSCustomObject]@{ Tool = "uprof"; Mode = "infgpu"; Binary = "release"; Status = "SKIPPED (non-AMD CPU: $cpuVendor)"; Path = "n/a" }
            } else {
                $uprofPaths = New-Object System.Collections.Generic.List[string]
                foreach ($uCfg in @("assess", "inst_access", "data_access")) {
                    $lblUp = "$safeSlug-$Tag-uprof-$uCfg-infgpu"
                    $tStep = (Get-Date).ToUniversalTime()
                    Write-Host "[3p 3/11] Capturing AMD uProf ($uCfg, -Profile release -Mode infgpu, 20s)..." -ForegroundColor Cyan
                    & $profileScript -Tool uprof -UProfConfig $uCfg -Profile release -Mode infgpu -Tour $profilerTour -DurationSeconds 20 -Label $lblUp -OutRoot $profileOutRoot
                    if ($LASTEXITCODE -ne 0) { throw "Tier 3 [3/11] AMD uProf ($uCfg) capture failed (exit $LASTEXITCODE)." }
                    $upDir = Find-NewestProfileRunAfter $profileOutRoot $lblUp $tStep
                    $upCsv = if ($upDir) { Join-Path $upDir.FullName "uprof\report.csv" } else { "" }
                    if (-not $upDir -or -not (Test-Path -LiteralPath $upCsv -PathType Leaf) -or ((Get-Item -LiteralPath $upCsv).Length -le 0)) {
                        throw "Tier 3 [3/11] AMD uProf ($uCfg) produced no non-empty uprof\report.csv under '$profileOutRoot'."
                    }
                    $null = Assert-BgGfxZero -RunDir $upDir.FullName -RunLabel $lblUp
                    $uprofPaths.Add($upCsv)
                }
                $profilerArtifacts += [PSCustomObject]@{ Tool = "uprof (assess+inst+data)"; Mode = "infgpu"; Binary = "release"; Status = "CAPTURED (3/3 configs, BG_GFX=0)"; Path = ($uprofPaths -join "; ") }
            }

            # [4/11] Tracy 0.14.1 (infgpu 30s)
            $tracyCapExe = Find-TracyCaptureExe
            if (-not $tracyCapExe) {
                throw "Tier 3 [4/11] Tracy gate failed: tracy-capture.exe not found."
            }
            $tracyBin = Join-Path $repoRoot "target\tracy\larp.exe"
            if (-not (Test-Path -LiteralPath $tracyBin -PathType Leaf)) {
                Write-Host "[3p 4/11] Building target\tracy\larp.exe (--profile tracy --features tracy)..." -ForegroundColor Cyan
                & cargo build --profile tracy -p larp --features tracy
                if ($LASTEXITCODE -ne 0) { throw "Tier 3 [4/11] Tracy binary build failed (exit $LASTEXITCODE)." }
            }
            $lblTracy = "$safeSlug-$Tag-tracy-infgpu"
            $tStep = (Get-Date).ToUniversalTime()
            Write-Host "[3p 4/11] Capturing Tracy timeline (-Tool tracy -Profile tracy -Mode infgpu, 30s)..." -ForegroundColor Cyan
            & $profileScript -Tool tracy -Profile tracy -Mode infgpu -Tour $profilerTour -DurationSeconds 30 -Build -Label $lblTracy -OutRoot $profileOutRoot
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 [4/11] Tracy capture failed (exit $LASTEXITCODE)." }
            $tracyDir = Find-NewestProfileRunAfter $profileOutRoot $lblTracy $tStep
            $tracyTrace = if ($tracyDir) { Join-Path $tracyDir.FullName "trace.tracy" } else { "" }
            if (-not $tracyDir -or -not (Test-Path -LiteralPath $tracyTrace -PathType Leaf) -or ((Get-Item -LiteralPath $tracyTrace).Length -le 0)) {
                throw "Tier 3 [4/11] Tracy produced no non-empty trace.tracy under '$profileOutRoot'."
            }
            $null = Assert-BgGfxZero -RunDir $tracyDir.FullName -RunLabel $lblTracy
            $profilerArtifacts += [PSCustomObject]@{ Tool = "tracy"; Mode = "infgpu"; Binary = "tracy"; Status = "CAPTURED (BG_GFX=0)"; Path = $tracyTrace }

            # [5/11] Built-in Auto F11 (Release)
            $lblF11 = "$safeSlug-$Tag-f11-maxfps"
            $tStep = (Get-Date).ToUniversalTime()
            Write-Host "[3p 5/11] Capturing built-in Shift+F11 (-Tool f11 -Profile release -Mode maxfps)..." -ForegroundColor Cyan
            & $profileScript -Tool f11 -Profile release -Mode maxfps -Tour $profilerTour -Label $lblF11 -OutRoot $profileOutRoot
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 [5/11] F11 capture failed (exit $LASTEXITCODE)." }
            $f11Dir = Find-NewestProfileRunAfter $profileOutRoot $lblF11 $tStep
            $f11Md = if ($f11Dir) { Get-ChildItem -LiteralPath $f11Dir.FullName -Filter "profile-*.md" -File -ErrorAction SilentlyContinue | Where-Object { $_.Length -gt 0 } | Select-Object -First 1 } else { $null }
            if (-not $f11Dir -or -not $f11Md) {
                throw "Tier 3 [5/11] F11 produced no non-empty profile-*.md under '$profileOutRoot'."
            }
            $null = Assert-BgGfxZero -RunDir $f11Dir.FullName -RunLabel $lblF11
            $profilerArtifacts += [PSCustomObject]@{ Tool = "f11"; Mode = "maxfps"; Binary = "release"; Status = "CAPTURED (BG_GFX=0)"; Path = $f11Md.FullName }

            # [6/11] Built-in CardTimes (diag-fast 1440p; strictly local profiling, NEVER packaged!)
            $diagFastBin = Join-Path $repoRoot "target\diag-fast\larp.exe"
            if (-not (Test-Path -LiteralPath $diagFastBin -PathType Leaf)) {
                Write-Host "[3p 6/11] Building local-only target\diag-fast\larp.exe (--profile diag-fast --features diagnostics)..." -ForegroundColor Cyan
                & cargo build --profile diag-fast -p larp --features diagnostics
                if ($LASTEXITCODE -ne 0) { throw "Tier 3 [6/11] diag-fast build failed (exit $LASTEXITCODE)." }
            }
            $lblCt = "$safeSlug-$Tag-cardtimes-1440p"
            $tStep = (Get-Date).ToUniversalTime()
            Write-Host "[3p 6/11] Capturing local CardTimes (-Tool cardtimes -Profile diag-fast -Mode 1440p, 30s)..." -ForegroundColor Cyan
            & $profileScript -Tool cardtimes -Profile diag-fast -Mode 1440p -Tour $profilerTour -DurationSeconds 30 -Build -Label $lblCt -OutRoot $profileOutRoot
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 [6/11] CardTimes capture failed (exit $LASTEXITCODE)." }
            $ctDir = Find-NewestProfileRunAfter $profileOutRoot $lblCt $tStep
            $ctMd = if ($ctDir) { Join-Path $ctDir.FullName "profile_summary.md" } else { "" }
            if (-not $ctDir -or -not (Test-Path -LiteralPath $ctMd -PathType Leaf) -or ((Get-Item -LiteralPath $ctMd).Length -le 0)) {
                throw "Tier 3 [6/11] CardTimes produced no non-empty profile_summary.md under '$profileOutRoot'."
            }
            $profilerArtifacts += [PSCustomObject]@{ Tool = "cardtimes"; Mode = "1440p"; Binary = "diag-fast (local)"; Status = "CAPTURED"; Path = $ctMd }

            # [7/11] NVIDIA Nsight Systems (injection-free --trace=wddm, 12s)
            if ($gpuVendor -ne "NVIDIA") {
                Write-Warning "[3p 7/11] GPU vendor is '$gpuVendor' (non-NVIDIA): gracefully skipping nsys."
                $profilerArtifacts += [PSCustomObject]@{ Tool = "nsys"; Mode = "maxfps"; Binary = "release"; Status = "SKIPPED (non-NVIDIA: $gpuVendor)"; Path = "n/a" }
            } else {
                $lblNsys = "$safeSlug-$Tag-nsys-maxfps"
                $tStep = (Get-Date).ToUniversalTime()
                Write-Host "[3p 7/11] Capturing injection-free nsys (--trace=wddm, -Profile release -Mode maxfps, 12s)..." -ForegroundColor Cyan
                & $profileScript -Tool nsys -Profile release -Mode maxfps -DelaySeconds 55 -DurationSeconds 12 -Label $lblNsys -OutRoot $profileOutRoot
                if ($LASTEXITCODE -ne 0) { throw "Tier 3 [7/11] nsys capture failed (exit $LASTEXITCODE)." }
                $nsysDir = Find-NewestProfileRunAfter $profileOutRoot $lblNsys $tStep
                $nsysRep = if ($nsysDir) { Join-Path $nsysDir.FullName "trace.nsys-rep" } else { "" }
                if (-not $nsysDir -or -not (Test-Path -LiteralPath $nsysRep -PathType Leaf) -or ((Get-Item -LiteralPath $nsysRep).Length -le 0)) {
                    throw "Tier 3 [7/11] nsys produced no non-empty trace.nsys-rep under '$profileOutRoot'."
                }
                $profilerArtifacts += [PSCustomObject]@{ Tool = "nsys"; Mode = "maxfps"; Binary = "release"; Status = "CAPTURED"; Path = $nsysRep }
            }

            # [8/11] NVIDIA Nsight Graphics 2026.4 GPU Trace (1440p)
            if ($gpuVendor -ne "NVIDIA") {
                Write-Warning "[3p 8/11] GPU vendor is '$gpuVendor' (non-NVIDIA): gracefully skipping ngfx."
                $profilerArtifacts += [PSCustomObject]@{ Tool = "ngfx"; Mode = "1440p"; Binary = "release"; Status = "SKIPPED (non-NVIDIA: $gpuVendor)"; Path = "n/a" }
            } else {
                $lblNgfx = "$safeSlug-$Tag-ngfx-1440p"
                $tStep = (Get-Date).ToUniversalTime()
                Write-Host "[3p 8/11] Capturing Nsight Graphics GPU Trace (-Tool ngfx -Profile release -Mode 1440p)..." -ForegroundColor Cyan
                & $profileScript -Tool ngfx -Profile release -Mode 1440p -Tour $profilerTour -DelaySeconds 55 -Label $lblNgfx -OutRoot $profileOutRoot
                if ($LASTEXITCODE -ne 0) { throw "Tier 3 [8/11] ngfx capture failed (exit $LASTEXITCODE)." }
                $ngfxDir = Find-NewestProfileRunAfter $profileOutRoot $lblNgfx $tStep
                $ngfxHits = @()
                if ($ngfxDir) {
                    $ngfxHits = @(Get-ChildItem -LiteralPath $ngfxDir.FullName -File -ErrorAction SilentlyContinue |
                        Where-Object { $_.Length -gt 0 -and ($_.Name -match '\.(ngfx.*|gpudump|csv|json)$') })
                }
                if (-not $ngfxDir -or $ngfxHits.Count -eq 0) {
                    throw "Tier 3 [8/11] ngfx produced no non-empty trace/export artifact under '$profileOutRoot'."
                }
                $profilerArtifacts += [PSCustomObject]@{ Tool = "ngfx"; Mode = "1440p"; Binary = "release"; Status = "CAPTURED ($($ngfxHits.Count) file(s))"; Path = $ngfxDir.FullName }
            }

            # [9/11] Microsoft PIX 2612.02 (BOTH 5s Timing Capture + unattended Release .wpix via LARP_PIX=1 + xray.rs CaptureNextFrame)
            $lblPixT = "$safeSlug-$Tag-pix-timing-1440p"
            $tStep = (Get-Date).ToUniversalTime()
            Write-Host "[3p 9a/11] Capturing PIX 5s Timing Capture (-Tool pix -PixCapture timing -Profile release -Mode 1440p)..." -ForegroundColor Cyan
            & $profileScript -Tool pix -PixCapture timing -Profile release -Mode 1440p -Tour $profilerTour -DurationSeconds 5 -Label $lblPixT -OutRoot $profileOutRoot
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 [9a/11] PIX timing capture failed (exit $LASTEXITCODE)." }
            $pixTDir = Find-NewestProfileRunAfter $profileOutRoot $lblPixT $tStep
            $pixTWpix = if ($pixTDir) { Join-Path $pixTDir.FullName "capture.wpix" } else { "" }
            if (-not $pixTDir -or -not (Test-Path -LiteralPath $pixTWpix -PathType Leaf) -or ((Get-Item -LiteralPath $pixTWpix).Length -le 0)) {
                throw "Tier 3 [9a/11] PIX timing produced no non-empty capture.wpix under '$profileOutRoot'."
            }

            $lblPixG = "$safeSlug-$Tag-pix-gpu-1440p"
            $tStep = (Get-Date).ToUniversalTime()
            Write-Host "[3p 9b/11] Capturing unattended Release PIX .wpix GPU Capture (LARP_PIX=1 + xray.rs CaptureNextFrame)..." -ForegroundColor Cyan
            $pixGpuArgs = @{
                Tool       = "pix"
                PixCapture = "gpu"
                Profile    = "release"
                Mode       = "1440p"
                Tour       = $profilerTour
                Label      = $lblPixG
                OutRoot    = $profileOutRoot
            }
            if ($PixXrayFrame -gt 0) { $pixGpuArgs['XrayFrame'] = $PixXrayFrame }
            & $profileScript @pixGpuArgs
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 [9b/11] Release PIX .wpix GPU capture failed (exit $LASTEXITCODE)." }
            $pixGDir = Find-NewestProfileRunAfter $profileOutRoot $lblPixG $tStep
            $pixGWpix = if ($pixGDir) {
                Get-ChildItem -LiteralPath $pixGDir.FullName -Recurse -Filter "*.wpix" -File -ErrorAction SilentlyContinue |
                    Where-Object { $_.Length -gt 0 } | Sort-Object Length -Descending | Select-Object -First 1
            } else { $null }
            if (-not $pixGDir -or -not $pixGWpix) {
                throw "Tier 3 [9b/11] Release PIX .wpix GPU capture produced no non-empty *.wpix under '$profileOutRoot'."
            }
            $profilerArtifacts += [PSCustomObject]@{ Tool = "pix (timing+gpu .wpix)"; Mode = "1440p"; Binary = "release"; Status = "CAPTURED (2/2 .wpix)"; Path = "$pixTWpix; $($pixGWpix.FullName)" }

            # [10/11] RenderDoc 1.47 single-frame .rdc (1440p)
            $lblRdoc = "$safeSlug-$Tag-renderdoc-1440p"
            $tStep = (Get-Date).ToUniversalTime()
            Write-Host "[3p 10/11] Capturing RenderDoc single-frame .rdc (-Tool renderdoc -Profile release -Mode 1440p)..." -ForegroundColor Cyan
            & $profileScript -Tool renderdoc -Profile release -Mode 1440p -CaptureAfterFrames 90 -Label $lblRdoc -OutRoot $profileOutRoot
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 [10/11] RenderDoc capture failed (exit $LASTEXITCODE)." }
            $rdocDir = Find-NewestProfileRunAfter $profileOutRoot $lblRdoc $tStep
            $rdocFile = if ($rdocDir) {
                Get-ChildItem -LiteralPath $rdocDir.FullName -Filter "*.rdc" -File -ErrorAction SilentlyContinue |
                    Where-Object { $_.Length -gt 0 } | Sort-Object Length -Descending | Select-Object -First 1
            } else { $null }
            if (-not $rdocDir -or -not $rdocFile) {
                throw "Tier 3 [10/11] RenderDoc produced no non-empty *.rdc under '$profileOutRoot'."
            }
            $profilerArtifacts += [PSCustomObject]@{ Tool = "renderdoc"; Mode = "1440p"; Binary = "release"; Status = "CAPTURED"; Path = $rdocFile.FullName }

            # [11/11] visual-guard v2 (default + sx2k golden check & burst; VG_PENDING == 0 enforced below)
            if ($SkipVisualGuard) {
                Write-Warning "[3p 11/11] visual-guard skipped via -SkipVisualGuard."
                $profilerArtifacts += [PSCustomObject]@{ Tool = "visual-guard"; Mode = "default+sx2k"; Binary = "release"; Status = "SKIPPED (-SkipVisualGuard)"; Path = $visualGuardLedger }
            } else {
                if (-not (Test-Path -LiteralPath $visualGuardScript -PathType Leaf)) {
                    throw "Tier 3 [11/11] visual-guard wrapper not found: '$visualGuardScript'."
                }
                Write-Host "[3p 11/11] Running visual-guard v2 default (12/12) + sx2k (10/10, 4-frame burst) on shipped release binary..." -ForegroundColor Cyan
                & $visualGuardScript -Action capture -Profile release -Label "$Tag-default" -Hudless -Check
                if ($LASTEXITCODE -ne 0) { throw "Tier 3 [11/11] visual-guard default capture/check failed (exit $LASTEXITCODE)." }
                & $visualGuardScript -Action capture -Preset sx2k -Profile release -Label "$Tag-sx2k" -Hudless -BurstFrames 4 -Check
                if ($LASTEXITCODE -ne 0) { throw "Tier 3 [11/11] visual-guard sx2k capture/check failed (exit $LASTEXITCODE)." }
                $vgClean = Assert-VisualGuardLedgerClean -LedgerPath $visualGuardLedger
                $gateCheckBadges.Add("VG_PENDING=$($vgClean.PendingCount)")
                $profilerArtifacts += [PSCustomObject]@{ Tool = "visual-guard"; Mode = "default+sx2k"; Binary = "release"; Status = "VERIFIED (VG_PENDING=0)"; Path = $visualGuardLedger }
            }

            # Verify single-binary SHA256 remained unchanged throughout all 11/11 captures
            $afterBinarySha = Get-FileSha256Short $releaseExePath
            if ($afterBinarySha -ne $singleBinarySha) {
                throw "Single-binary integrity FAILED: target\release\larp.exe SHA256 drifted during 11-tool capture ($singleBinarySha -> $afterBinarySha)!"
            }
            $gateCheckBadges.Add("11/11 Single-Binary Verified")
            Write-Host "======================================================================" -ForegroundColor Cyan
        } else {
            Write-Host ""
            Write-Host "================ LIVE TIER $Tier PROFILER GATE (ngfx + Tracy) ================" -ForegroundColor Cyan
            Write-Host "  Output Root : $profileOutRoot" -ForegroundColor Gray
            Write-Host "  GPU Vendor  : $gpuVendor" -ForegroundColor Gray
            Write-Host "  Policy      : Fresh captures only — stale retained numbers are FORBIDDEN." -ForegroundColor Yellow

            if ($gpuVendor -ne "NVIDIA") {
                Write-Warning "[3p/6] GPU vendor is '$gpuVendor' (non-NVIDIA): gracefully skipping -Tool ngfx (NVIDIA Nsight Graphics)."
                $profilerArtifacts += [PSCustomObject]@{
                    Tool   = "ngfx"
                    Mode   = "1440p"
                    Binary = "release"
                    Status = "SKIPPED (non-NVIDIA: $gpuVendor)"
                    Path   = "n/a"
                }
            } else {
                $lblNgfx = "$safeSlug-$Tag-ngfx-1440p"
                $tNgfx = (Get-Date).ToUniversalTime()
                Write-Host "[3p/6] Capturing live Nsight Graphics GPU Trace (-Tool ngfx -Mode 1440p)..." -ForegroundColor Cyan
                & $profileScript -Tool ngfx -Profile release -Mode 1440p -Tour $profilerTour -DelaySeconds 55 -Label $lblNgfx -OutRoot $profileOutRoot
                if ($LASTEXITCODE -ne 0) {
                    throw "LIVE Tier $Tier ngfx capture failed (exit $LASTEXITCODE). Refusing stale profiler reuse."
                }
                $ngfxDir = Find-NewestProfileRunAfter $profileOutRoot $lblNgfx $tNgfx
                $ngfxHits = @()
                if ($ngfxDir) {
                    $ngfxHits = @(Get-ChildItem -LiteralPath $ngfxDir.FullName -File -ErrorAction SilentlyContinue |
                        Where-Object { $_.Length -gt 0 -and ($_.Name -match '\.(ngfx.*|gpudump|csv|json)$') })
                }
                if (-not $ngfxDir -or $ngfxHits.Count -eq 0) {
                    throw "LIVE Tier $Tier ngfx capture produced no non-empty trace/export artifact under '$profileOutRoot'. Refusing stale profiler reuse."
                }
                $profilerArtifacts += [PSCustomObject]@{
                    Tool   = "ngfx"
                    Mode   = "1440p"
                    Binary = "release"
                    Status = "CAPTURED ($($ngfxHits.Count) file(s))"
                    Path   = $ngfxDir.FullName
                }
            }

            $tracyCapExe = Find-TracyCaptureExe
            if (-not $tracyCapExe) {
                throw "LIVE Tier $Tier Tracy gate failed: tracy-capture.exe not found (refusing GUI hang or stale profiler reuse)."
            }
            $tracyBin = Join-Path $repoRoot "target\tracy\larp.exe"
            if (-not (Test-Path -LiteralPath $tracyBin -PathType Leaf)) {
                Write-Host "[3p/6] Building target\tracy\larp.exe (--profile tracy --features tracy)..." -ForegroundColor Cyan
                & cargo build --profile tracy -p larp --features tracy
                if ($LASTEXITCODE -ne 0) {
                    throw "LIVE Tier $Tier Tracy binary build failed (exit $LASTEXITCODE)."
                }
            }
            $lblTracy = "$safeSlug-$Tag-tracy-infgpu"
            $tTracy = (Get-Date).ToUniversalTime()
            Write-Host "[3p/6] Capturing live Tracy timeline (-Tool tracy -Mode infgpu, 30s)..." -ForegroundColor Cyan
            & $profileScript -Tool tracy -Profile tracy -Mode infgpu -Tour $profilerTour -DurationSeconds 30 -Build -Label $lblTracy -OutRoot $profileOutRoot
            if ($LASTEXITCODE -ne 0) {
                throw "LIVE Tier $Tier Tracy capture failed (exit $LASTEXITCODE). Refusing stale profiler reuse."
            }
            $tracyDir = Find-NewestProfileRunAfter $profileOutRoot $lblTracy $tTracy
            $tracyTrace = if ($tracyDir) { Join-Path $tracyDir.FullName "trace.tracy" } else { "" }
            if (-not $tracyDir -or -not (Test-Path -LiteralPath $tracyTrace -PathType Leaf) -or ((Get-Item -LiteralPath $tracyTrace).Length -le 0)) {
                throw "LIVE Tier $Tier Tracy capture produced no non-empty trace.tracy under '$profileOutRoot'. Refusing stale profiler reuse."
            }
            $profilerArtifacts += [PSCustomObject]@{
                Tool   = "tracy"
                Mode   = "infgpu"
                Binary = "tracy"
                Status = "CAPTURED"
                Path   = $tracyTrace
            }
            Write-Host "======================================================================" -ForegroundColor Cyan
        }
    }

    # Always enforce VG_PENDING == 0 before tagging/packaging/publishing (unless explicitly skipped)
    if (-not $SkipVisualGuard) {
        $vgFinal = Assert-VisualGuardLedgerClean -LedgerPath $visualGuardLedger
        if ($vgFinal.LedgerExists -and -not ($gateCheckBadges -contains "VG_PENDING=0")) {
            $gateCheckBadges.Add("VG_PENDING=0")
        }
    }

    # [4/6] Clean git commit (if dirty) + annotated semver tag
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $dirtyNow = @(& git -c safe.directory=* -C $repoRoot status --porcelain 2>$null)
        if (-not $SkipCommit -and $dirtyNow.Count -gt 0) {
            Write-Host "[4a/6] Committing handoff changes ($($dirtyNow.Count) path(s))..." -ForegroundColor Cyan
            & git -c safe.directory=* -C $repoRoot add -A
            if ($LASTEXITCODE -ne 0) { throw "git add failed (exit $LASTEXITCODE)." }
            & git -c safe.directory=* -C $repoRoot commit -m ("$HandoffName ($Tag): $summaryNotes")
            if ($LASTEXITCODE -ne 0) { throw "git commit failed (exit $LASTEXITCODE)." }
        } else {
            Write-Host "[4a/6] Working tree already clean (all phases committed)." -ForegroundColor Green
        }

        if (-not $SkipTag) {
            Write-Host "[4b/6] Creating annotated git tag '$Tag'..." -ForegroundColor Cyan
            & git -c safe.directory=* -C $repoRoot tag -a $Tag -m ("$HandoffName ($Tag)`n`n$summaryNotes")
            if ($LASTEXITCODE -ne 0) { throw "git tag failed (exit $LASTEXITCODE)." }
        }
        $headSha = ((& git -c safe.directory=* -C $repoRoot rev-parse --short HEAD 2>$null) | Select-Object -First 1).ToString().Trim()
    } finally {
        $ErrorActionPreference = $prevEap
    }

    # [4c/6] Record & display Baseline -> After Handoff Deltas (+ live profiler artifact paths)
    if ($recordedRuns.Count -gt 0 -or $profilerArtifacts.Count -gt 0) {
        if ($recordedRuns.Count -gt 0) {
            $deltaMarkdown = Build-HandoffDeltaMarkdown -HandoffTitle $HandoffName -ReleaseTag $Tag -CommitSha $headSha -Branch $branchName -TierNum $Tier -SummaryNotes $summaryNotes -Runs $recordedRuns
        }
        $gateSummaryStr = if ($gateCheckBadges.Count -gt 0) { ($gateCheckBadges -join " | ") } else { "" }
        $profilerMarkdown = Build-ProfilerArtifactsMarkdown -TierNum $Tier -Artifacts $profilerArtifacts -SingleBinarySha $singleBinarySha -GateSummary $gateSummaryStr
        if ($profilerMarkdown) {
            $deltaMarkdown += $profilerMarkdown
        }
        Assert-NoStaleProfilerPlaceholders -Content $deltaMarkdown -SourceLabel "HANDOFF-DELTAS.md"
        if (-not (Test-Path -LiteralPath $BenchOutRoot -PathType Container)) {
            New-Item -ItemType Directory -Path $BenchOutRoot -Force | Out-Null
        }
        if (-not (Test-Path -LiteralPath $deltaLedgerPath -PathType Leaf)) {
            $hdr = "# ButterCream Handoff / Plan Performance Deltas (Baseline -> After)`r`n`r`nPermanent log of Fat-LTO / PGO closeout tour deltas across completed handoffs and plans.`r`n`r`n"
            [System.IO.File]::WriteAllText($deltaLedgerPath, $hdr, [System.Text.UTF8Encoding]::new($false))
        }
        [System.IO.File]::AppendAllText($deltaLedgerPath, $deltaMarkdown, [System.Text.UTF8Encoding]::new($false))
        # Auto-rotate handoff_deltas.md: keep latest 3 closeout sections active, archive older ones.
        try {
            $rawLedger = [System.IO.File]::ReadAllText($deltaLedgerPath, [System.Text.UTF8Encoding]::new($false))
            $parts = [System.Text.RegularExpressions.Regex]::Split($rawLedger, '(?m)(?=^## )')
            $sections = @($parts | Where-Object { $_ -match '^## ' })
            $keepCount = 3
            if ($sections.Count -gt $keepCount) {
                $archDir = Join-Path $BenchOutRoot "archive"
                if (-not (Test-Path -LiteralPath $archDir -PathType Container)) {
                    New-Item -ItemType Directory -Path $archDir -Force | Out-Null
                }
                $archPath = Join-Path $archDir "handoff_deltas_archive.md"
                $oldSections = ($sections[0..($sections.Count - $keepCount - 1)] -join "").TrimEnd() + "`r`n`r`n"
                if (-not (Test-Path -LiteralPath $archPath -PathType Leaf)) {
                    $archHdr = "# ButterCream Handoff Deltas (Auto-Archived)`r`n`r`n"
                    [System.IO.File]::WriteAllText($archPath, $archHdr, [System.Text.UTF8Encoding]::new($false))
                }
                [System.IO.File]::AppendAllText($archPath, $oldSections, [System.Text.UTF8Encoding]::new($false))
                $keptSections = ($sections[($sections.Count - $keepCount)..($sections.Count - 1)] -join "").TrimStart()
                $activeHdr = "# ButterCream Handoff Deltas (Recent)`r`n`r`n> Older handoff closeouts are archived in ``archive/`` (``handoff_deltas_1.4.0-to-4.2.0.md`` & ``handoff_deltas_archive.md``).`r`n> ``finish-handoff.ps1`` keeps the latest $keepCount sections here automatically.`r`n`r`n"
                [System.IO.File]::WriteAllText($deltaLedgerPath, $activeHdr + $keptSections, [System.Text.UTF8Encoding]::new($false))
            }
        } catch {
            Write-Warning "handoff_deltas.md auto-rotation skipped: $_"
        }
        Write-Host ""
        Write-Host "================ BASELINE -> AFTER HANDOFF DELTAS ================" -ForegroundColor Magenta
        Write-Host $deltaMarkdown
        Write-Host "  Recorded in: $deltaLedgerPath" -ForegroundColor Cyan
    }

    # [5/6] Slim Release Packaging (Buttercream-Win11.zip + Launcher + manifest.json + HANDOFF-DELTAS.md + RELEASE-NOTES.md)
    $releaseDir = Join-Path $workspaceRoot "ButterCream-Release-Packages\$Tag"
    $releaseNotesPath = Join-Path $releaseDir "RELEASE-NOTES.md"
    if (-not $SkipPackage) {
        if (-not (Test-Path -LiteralPath $packagerBat -PathType Leaf)) {
            throw "Missing unified packager: $packagerBat"
        }
        Write-Host "[5/6] Packaging slim release folder for tag '$Tag' (Buttercream-Win11.zip + metadata)..." -ForegroundColor Cyan
        $extraPkgFlags = ""
        if ($IncludeDiag) { $extraPkgFlags += " -IncludeDiag" }
        if ($IncludeSymbols) { $extraPkgFlags += " -IncludeSymbols" }
        & cmd.exe /c "`"$packagerBat`" -Tag `"$Tag`" -Notes `"$summaryNotes`"$extraPkgFlags -NoPause"
        if ($LASTEXITCODE -ne 0) { throw "Release packaging failed (exit $LASTEXITCODE)." }
        if ($deltaMarkdown -and (Test-Path -LiteralPath $releaseDir -PathType Container)) {
            $pkgDeltaPath = Join-Path $releaseDir "HANDOFF-DELTAS.md"
            [System.IO.File]::WriteAllText($pkgDeltaPath, "# ButterCream Release $Tag — Handoff Performance Deltas`r`n`r`n$deltaMarkdown", [System.Text.UTF8Encoding]::new($false))
            Write-Host "  Saved release delta sheet: $pkgDeltaPath" -ForegroundColor Cyan
        }
        if (Test-Path -LiteralPath $releaseDir -PathType Container) {
            if (-not [string]::IsNullOrWhiteSpace($ReleaseBodyFile)) {
                $bodyContent = Get-Content -LiteralPath $ReleaseBodyFile -Raw -Encoding UTF8
            } else {
                $bodyContent = Build-ReleaseNotesMarkdown `
                    -ReleaseTag $Tag `
                    -SummaryNotes $summaryNotes `
                    -ThemeList $themeList `
                    -HighlightList $highlightList `
                    -CreditList $creditList `
                    -LauncherRepoSlug $LauncherRepo `
                    -Runs $recordedRuns
            }
            Assert-NoStaleProfilerPlaceholders -Content $bodyContent -SourceLabel "RELEASE-NOTES.md"
            [System.IO.File]::WriteAllText($releaseNotesPath, $bodyContent, [System.Text.UTF8Encoding]::new($false))
            Write-Host "  Saved GitHub release notes: $releaseNotesPath" -ForegroundColor Cyan

            $packagedZips = @(Get-ChildItem -LiteralPath $releaseDir -Filter "*.zip" -File -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName)
            $pkgAudit = Assert-ReleasePackageHygiene -ReleaseDir $releaseDir -AssetPaths $packagedZips -ForPublish:(-not $SkipPublish)
            Write-Host ("  Release zip hygiene PASS: {0} zip(s), {1} entries audited (0 diag/PDB leaks)" -f $pkgAudit.CheckedZips, $pkgAudit.CheckedEntries) -ForegroundColor Green
        }
    }

    # [6/6] Push branch + tag and publish release to BOTH GitHub and Forgejo mirror
    $publishedReleaseUrl = ""
    $publishedMirrorUrl = ""
    if (-not $SkipPublish) {
        if ($SkipTag -or $SkipPackage) {
            Write-Host "[6/6] Skipping GitHub + mirror release publish because -SkipTag or -SkipPackage was set." -ForegroundColor Yellow
        } else {
            if (-not $ghExe) {
                throw "GitHub CLI (gh) not found on PATH or under Program Files. Install GitHub CLI (winget install GitHub.cli) and run 'gh auth login', or pass -SkipPublish."
            }
            $prevEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                & $ghExe auth status *> $null
                if ($LASTEXITCODE -ne 0) {
                    throw "GitHub CLI is not authenticated. Run '& `"$ghExe`" auth login' and retry."
                }
                $remotes = @(& git -c safe.directory=* -C $repoRoot remote 2>$null | ForEach-Object { $_.Trim() } | Where-Object { $_ })

                Write-Host "[6a/6] Pushing branch and tag '$Tag' to origin..." -ForegroundColor Cyan
                if ($branchName -eq "HEAD" -or $branchName -eq "unknown") {
                    & git -c safe.directory=* -C $repoRoot push origin "refs/tags/$Tag"
                } else {
                    & git -c safe.directory=* -C $repoRoot push origin $branchName --follow-tags
                }
                if ($LASTEXITCODE -ne 0) {
                    throw "git push to origin failed (exit $LASTEXITCODE)."
                }
                if (-not $SkipMirror -and ($remotes -contains $MirrorRemote)) {
                    Write-Host "[6a/6] Pushing branch and tag '$Tag' to mirror '$MirrorRemote'..." -ForegroundColor Cyan
                    if ($branchName -eq "HEAD" -or $branchName -eq "unknown") {
                        & git -c safe.directory=* -C $repoRoot push $MirrorRemote "refs/tags/$Tag"
                    } else {
                        & git -c safe.directory=* -C $repoRoot push $MirrorRemote $branchName --follow-tags
                    }
                    if ($LASTEXITCODE -ne 0) {
                        throw "git push to $MirrorRemote failed (exit $LASTEXITCODE)."
                    }
                }
                if ($remotes -contains "backup-d") {
                    if ($branchName -eq "HEAD" -or $branchName -eq "unknown") {
                        & git -c safe.directory=* -C $repoRoot push backup-d "refs/tags/$Tag" 2>$null
                    } else {
                        & git -c safe.directory=* -C $repoRoot push backup-d $branchName --follow-tags 2>$null
                    }
                }

                & $ghExe release view $Tag --repo $GameRepo *> $null
                if ($LASTEXITCODE -eq 0) {
                    throw "GitHub Release '$Tag' already exists on $GameRepo! Delete it or choose a new -Tag."
                }

                $candidateAssetNames = @(
                    "manifest.json",
                    "manifest.json.sig",
                    "ButterCreme-Launcher.zip",
                    "Buttercream-Win11.zip",
                    "HANDOFF-DELTAS.md"
                )
                if ($IncludeDiag) { $candidateAssetNames += "buttercreme-diag.zip" }
                if ($IncludeSymbols) {
                    if ($IncludeDiag) { $candidateAssetNames += "buttercreme-symbols-diag.zip" }
                    $candidateAssetNames += "buttercreme-symbols-release.zip"
                }
                $assetPaths = @()
                foreach ($name in $candidateAssetNames) {
                    $fp = Join-Path $releaseDir $name
                    if (Test-Path -LiteralPath $fp -PathType Leaf) {
                        $assetPaths += $fp
                    }
                }
                if ($assetPaths.Count -eq 0) {
                    throw "No release assets found in '$releaseDir' to upload."
                }
                $null = Assert-ReleasePackageHygiene -ReleaseDir $releaseDir -AssetPaths $assetPaths -ForPublish
                Assert-NoStaleProfilerPlaceholders -Content (Get-Content -LiteralPath $releaseNotesPath -Raw -Encoding UTF8) -SourceLabel $releaseNotesPath
                $pkgDeltaCheck = Join-Path $releaseDir "HANDOFF-DELTAS.md"
                if (Test-Path -LiteralPath $pkgDeltaCheck -PathType Leaf) {
                    Assert-NoStaleProfilerPlaceholders -Content (Get-Content -LiteralPath $pkgDeltaCheck -Raw -Encoding UTF8) -SourceLabel $pkgDeltaCheck
                }

                Write-Host "[6b/6] Publishing GitHub Release '$Tag' on $GameRepo ($($assetPaths.Count) assets)..." -ForegroundColor Cyan
                $ghArgs = @("release", "create", $Tag) + $assetPaths + @(
                    "--repo", $GameRepo,
                    "--title", "ButterCream $Tag",
                    "--notes-file", $releaseNotesPath,
                    "--latest"
                )
                & $ghExe @ghArgs
                if ($LASTEXITCODE -ne 0) {
                    throw "gh release create failed (exit $LASTEXITCODE)."
                }
                $publishedReleaseUrl = "https://github.com/$GameRepo/releases/tag/$Tag"

                if (-not $SkipMirror -and -not [string]::IsNullOrWhiteSpace($MirrorGameRepoUrl)) {
                    if (-not (Test-Path -LiteralPath $mirrorPublishPs1 -PathType Leaf)) {
                        throw "Missing Forgejo publisher helper: $mirrorPublishPs1"
                    }
                    Write-Host "[6c/6] Publishing Forgejo mirror release '$Tag' on $MirrorGameRepoUrl..." -ForegroundColor Cyan
                    & $mirrorPublishPs1 -RepoUrl $MirrorGameRepoUrl -Tag $Tag -Title "ButterCream $Tag" -NotesFile $releaseNotesPath -AssetPaths $assetPaths -VerifyLatestDownload
                    if ($LASTEXITCODE -ne 0) {
                        throw "Forgejo mirror release publish failed (exit $LASTEXITCODE)."
                    }
                    $publishedMirrorUrl = "$($MirrorGameRepoUrl.TrimEnd('/'))/releases/tag/$Tag"
                }
            } finally {
                $ErrorActionPreference = $prevEap
            }
        }
    }

    Write-Host ""
    Write-Host "======================================================================" -ForegroundColor Green
    Write-Host ("  HANDOFF CLOSEOUT COMPLETE in {0:N1} min!" -f $swTotal.Elapsed.TotalMinutes) -ForegroundColor Green
    Write-Host "  Commit  : $headSha ($branchName)" -ForegroundColor White
    Write-Host "  Tag     : $Tag$(if ($publishedReleaseUrl) { ' (pushed to origin + mirror)' } else { ' (local annotated tag)' })" -ForegroundColor White
    if ($recordedRuns.Count -gt 0) {
        Write-Host "  Deltas  : $deltaLedgerPath" -ForegroundColor White
    }
    Write-Host "  Package : $releaseDir" -ForegroundColor White
    if ($publishedReleaseUrl) {
        Write-Host "  Release : $publishedReleaseUrl" -ForegroundColor Cyan
    }
    if ($publishedMirrorUrl) {
        Write-Host "  Mirror  : $publishedMirrorUrl" -ForegroundColor Cyan
    }
    if (-not $publishedReleaseUrl) {
        Write-Host ""
        Write-Host "  Manual GitHub publish commands (skipped this run):" -ForegroundColor Cyan
        Write-Host "    git push origin $branchName --follow-tags" -ForegroundColor Gray
        Write-Host "    gh release create $Tag `"$releaseDir\manifest.json`" `"$releaseDir\ButterCreme-Launcher.zip`" `"$releaseDir\Buttercream-Win11.zip`" `"$releaseDir\HANDOFF-DELTAS.md`" --repo $GameRepo --title `"ButterCream $Tag`" --notes-file `"$releaseNotesPath`" --latest" -ForegroundColor Gray
    }
    Write-Host "======================================================================" -ForegroundColor Green
} finally {
    Pop-Location
}
