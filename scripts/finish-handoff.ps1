<#
.SYNOPSIS
    Automated End-of-Handoff / Port Closeout Gate for ButterCreme-FullNative.
    Runs once after all phases in a larger handoff .md / port are completed via Tier 1:
      1. Full workspace unit tests + clippy lints
      2. Tier 2 (Fat-LTO release + diag) OR Tier 3 (2-stage LLVM PGO + Fat-LTO release + diag)
      3. Live benchmark + visual PNG capture
      4. Clean git commit (if needed) + annotated local semver git tag (does NOT git push)
      5. Unified release packaging via C:\projects\GTAVI CL\Package-ButterCreme-Release.bat

.EXAMPLE
    # Standard full Tier 3 closeout (PGO + Fat-LTO + dual-regime city + commit + auto-tag + package):
    .\scripts\finish-handoff.ps1 -HandoffName "GIMZZY_V404_WINS_HANDOFF" -Notes "Completed Gimzzy v4.0.4 shader & RT wins port"

    # Faster Tier 2 closeout (Fat-LTO without PGO + standard/smoke + commit + patch tag + package):
    .\scripts\finish-handoff.ps1 -Tier 2 -Bump patch -HandoffName "Shader-Opt-Pass"

    # Dry-run preview (shows exact tag, commands, and git status without modifying anything):
    .\scripts\finish-handoff.ps1 -HandoffName "Preview" -DryRun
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

    [ValidateSet("maxfps", "1440p")]
    [string]$PrimaryMode = "1440p",

    [int]$Cycle = 0,
    [switch]$SkipTests,
    [switch]$SkipClippy,
    [switch]$SkipBuild,
    [switch]$SkipBench,
    [switch]$SkipCommit,
    [switch]$SkipTag,
    [switch]$SkipPackage,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$swTotal = [System.Diagnostics.Stopwatch]::StartNew()
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$workspaceRoot = Split-Path -Parent $repoRoot
$packagerBat = Join-Path $workspaceRoot "Package-ButterCreme-Release.bat"
$pgoScript = Join-Path $repoRoot "scripts\build-pgo.ps1"
$benchScript = Join-Path $repoRoot "scripts\bench\buttercreme-bench.ps1"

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

Push-Location -LiteralPath $repoRoot
try {
    if ([string]::IsNullOrWhiteSpace($Tag)) {
        $Tag = Get-NextSemverTag $Bump
    }
    if (-not $SkipTag -and (Test-TagExists $Tag)) {
        throw "Git tag '$Tag' already exists! Pass an explicit unused -Tag <X.Y.Z>."
    }

    $summaryNotes = if (-not [string]::IsNullOrWhiteSpace($Notes)) {
        $Notes.Trim()
    } else {
        "Completed $HandoffName (Tier $Tier verified build)."
    }

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $branchName = ((& git -c safe.directory=* -C $repoRoot rev-parse --abbrev-ref HEAD 2>$null) | Select-Object -First 1)
    if ($branchName) { $branchName = $branchName.ToString().Trim() } else { $branchName = "unknown" }
    $dirtyLines = @(& git -c safe.directory=* -C $repoRoot status --porcelain 2>$null)
    $ErrorActionPreference = $prevEap

    Write-Host "======================================================================" -ForegroundColor Cyan
    Write-Host ("  ButterCreme Handoff Closeout Gate (Tier $Tier)" + $(if ($DryRun) { " [DRY-RUN]" } else { "" })) -ForegroundColor Cyan
    Write-Host "======================================================================" -ForegroundColor Cyan
    Write-Host "  Handoff    : $HandoffName" -ForegroundColor White
    Write-Host "  Branch     : $branchName  (uncommitted paths: $($dirtyLines.Count))" -ForegroundColor Gray
    Write-Host "  Target Tag : $Tag" -ForegroundColor White
    Write-Host "  Notes      : $summaryNotes" -ForegroundColor Gray
    Write-Host "  Packager   : $packagerBat" -ForegroundColor Gray
    Write-Host ""

    if ($DryRun) {
        Write-Host "[DRY-RUN] Planned Steps:" -ForegroundColor Yellow
        if (-not $SkipTests) { Write-Host "  1. cargo test --workspace --lib" }
        if (-not $SkipClippy) { Write-Host "  1b. cargo clippy --workspace --all-targets" }
        if (-not $SkipBuild) {
            if ($Tier -eq 3) {
                Write-Host "  2. .\scripts\build-pgo.ps1 -AlsoBuildDiag  (2-stage LLVM PGO + Fat-LTO release + Fat-LTO diag)"
            } else {
                Write-Host "  2. cargo build --release -p larp; cargo build --profile diag -p larp --features diagnostics"
            }
        }
        if (-not $SkipBench) {
            if ($Tier -eq 3) {
                Write-Host "  3. buttercreme-bench.ps1 -Tour explosion -Profile release -Mode maxfps AND -Mode 1440p -CaptureWorld"
            } else {
                $secMode = if ($PrimaryMode -eq "1440p") { "maxfps" } else { "1440p" }
                Write-Host "  3. buttercreme-bench.ps1 -Tour explosion -Profile release -Mode $PrimaryMode -CaptureWorld AND -Tour smoke -Mode $secMode"
            }
        }
        if (-not $SkipCommit) { Write-Host "  4a. git add -A && git commit (if working tree dirty)" }
        if (-not $SkipTag) { Write-Host "  4b. git tag -a $Tag -m `"$HandoffName : $summaryNotes`" (local only; no git push)" }
        if (-not $SkipPackage) { Write-Host "  5. `"$packagerBat`" -Tag $Tag -Notes `"$summaryNotes`" -NoPause" }
        Write-Host ""
        Write-Host "DRY-RUN OK." -ForegroundColor Green
        exit 0
    }

    # [1/5] Full workspace tests & clippy
    if (-not $SkipTests) {
        Write-Host "[1/5] Running full workspace unit tests..." -ForegroundColor Cyan
        & cargo test --workspace --lib
        if ($LASTEXITCODE -ne 0) { throw "Workspace unit tests failed (exit $LASTEXITCODE)." }
    }
    if (-not $SkipClippy) {
        Write-Host "[1b/5] Running cargo clippy..." -ForegroundColor Cyan
        & cargo clippy --workspace --all-targets
        if ($LASTEXITCODE -ne 0) { throw "cargo clippy failed (exit $LASTEXITCODE)." }
    }

    # [2/5] Full Build Gate (Tier 3 = PGO + Fat-LTO release + diag; Tier 2 = Fat-LTO release + diag)
    if (-not $SkipBuild) {
        if ($Tier -eq 3) {
            Write-Host "[2/5] Running Tier 3 build: 2-stage LLVM PGO + Fat-LTO release + Fat-LTO diag..." -ForegroundColor Cyan
            & $pgoScript -AlsoBuildDiag
            if ($LASTEXITCODE -ne 0) { throw "build-pgo.ps1 failed (exit $LASTEXITCODE)." }
        } else {
            Write-Host "[2/5] Running Tier 2 build: Fat-LTO release + Fat-LTO diag (no PGO)..." -ForegroundColor Cyan
            & cargo build --release -p larp
            if ($LASTEXITCODE -ne 0) { throw "Fat-LTO release build failed (exit $LASTEXITCODE)." }
            & cargo build --profile diag -p larp --features diagnostics
            if ($LASTEXITCODE -ne 0) { throw "Fat-LTO diag build failed (exit $LASTEXITCODE)." }
        }
    }

    # [3/5] Benchmarks + Visual PNG Capture (Tour-Explosion stress test)
    $safeSlug = ($HandoffName -replace '[^a-zA-Z0-9._-]', '_')
    if (-not $SkipBench) {
        Write-Host "[3/5] Running Tier $Tier Tour-Explosion verification benchmarks..." -ForegroundColor Cyan
        if ($Tier -eq 3) {
            & $benchScript -Tour explosion -Profile release -Mode maxfps -Cycle $Cycle -Label "$safeSlug-$Tag-maxfps"
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 maxfps Tour-Explosion failed (exit $LASTEXITCODE)." }
            & $benchScript -Tour explosion -Profile release -Mode 1440p -Cycle $Cycle -Label "$safeSlug-$Tag-1440p" -CaptureWorld
            if ($LASTEXITCODE -ne 0) { throw "Tier 3 1440p Tour-Explosion failed (exit $LASTEXITCODE)." }
        } else {
            $secMode = if ($PrimaryMode -eq "1440p") { "maxfps" } else { "1440p" }
            & $benchScript -Tour explosion -Profile release -Mode $PrimaryMode -Cycle $Cycle -Label "$safeSlug-$Tag-$PrimaryMode" -CaptureWorld
            if ($LASTEXITCODE -ne 0) { throw "Tier 2 primary Tour-Explosion failed (exit $LASTEXITCODE)." }
            & $benchScript -Tour smoke -Profile release -Mode $secMode -Cycle $Cycle -Label "$safeSlug-$Tag-$secMode-smoke"
            if ($LASTEXITCODE -ne 0) { throw "Tier 2 secondary smoke failed (exit $LASTEXITCODE)." }
        }
    }

    # [4/5] Clean git commit (if dirty) + annotated local tag (NO automatic push!)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $dirtyNow = @(& git -c safe.directory=* -C $repoRoot status --porcelain 2>$null)
        if (-not $SkipCommit -and $dirtyNow.Count -gt 0) {
            Write-Host "[4a/5] Committing handoff changes ($($dirtyNow.Count) path(s))..." -ForegroundColor Cyan
            & git -c safe.directory=* -C $repoRoot add -A
            if ($LASTEXITCODE -ne 0) { throw "git add failed (exit $LASTEXITCODE)." }
            & git -c safe.directory=* -C $repoRoot commit -m ("$HandoffName ($Tag): $summaryNotes")
            if ($LASTEXITCODE -ne 0) { throw "git commit failed (exit $LASTEXITCODE)." }
        } else {
            Write-Host "[4a/5] Working tree already clean (all phases committed)." -ForegroundColor Green
        }

        if (-not $SkipTag) {
            Write-Host "[4b/5] Creating annotated local git tag '$Tag'..." -ForegroundColor Cyan
            & git -c safe.directory=* -C $repoRoot tag -a $Tag -m ("$HandoffName ($Tag)`n`n$summaryNotes")
            if ($LASTEXITCODE -ne 0) { throw "git tag failed (exit $LASTEXITCODE)." }
        }
        $headSha = ((& git -c safe.directory=* -C $repoRoot rev-parse --short HEAD 2>$null) | Select-Object -First 1).ToString().Trim()
    } finally {
        $ErrorActionPreference = $prevEap
    }

    # [5/5] Unified Release Packaging (Launcher + Release + Diag + Dev Symbols PDBs + manifest.json)
    if (-not $SkipPackage) {
        if (-not (Test-Path -LiteralPath $packagerBat -PathType Leaf)) {
            throw "Missing unified packager: $packagerBat"
        }
        Write-Host "[5/5] Packaging upload-ready release folder for tag '$Tag'..." -ForegroundColor Cyan
        & cmd.exe /c "`"$packagerBat`" -Tag `"$Tag`" -Notes `"$summaryNotes`" -NoPause"
        if ($LASTEXITCODE -ne 0) { throw "Release packaging failed (exit $LASTEXITCODE)." }
    }

    Write-Host ""
    Write-Host "======================================================================" -ForegroundColor Green
    Write-Host ("  HANDOFF CLOSEOUT COMPLETE in {0:N1} min!" -f $swTotal.Elapsed.TotalMinutes) -ForegroundColor Green
    Write-Host "  Commit  : $headSha ($branchName)" -ForegroundColor White
    Write-Host "  Tag     : $Tag (local annotated tag)" -ForegroundColor White
    Write-Host "  Package : $(Join-Path $workspaceRoot "ButterCreme-Release-Packages\$Tag")" -ForegroundColor White
    Write-Host ""
    Write-Host "  When ready to publish to GitHub:" -ForegroundColor Cyan
    Write-Host "    git push origin $branchName --follow-tags" -ForegroundColor Gray
    Write-Host "    Upload contents of ButterCreme-Release-Packages\$Tag\ to GitHub Release '$Tag'." -ForegroundColor Gray
    Write-Host "======================================================================" -ForegroundColor Green
} finally {
    Pop-Location
}
