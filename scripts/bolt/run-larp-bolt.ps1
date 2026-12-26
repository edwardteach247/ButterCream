<#
.SYNOPSIS
    Offline profile-guided PE32+ hot-code layout helper for ButterCream (larp-bolt v2 / NS3-4.1).
.DESCRIPTION
    Builds (or reuses) `larp-bolt.exe`, optionally converts an AMD uProf session directory or
    Windows ETW `.etl` trace into a hot-address + dynamic call-graph profile, and emits a
    relocated PE32+ binary (`game_scarlett_master.bolt.exe` for `-TargetMode guest` or
    `larp.bolt.exe` for `-TargetMode host`) with a 2 MiB-aligned pure-RX `.texthot` section
    and `.pdata2` unwind table, without ever modifying or overwriting the input PE in place.

    Supports BOTH Guest RAGE (`game_scarlett_master.exe`) and Host `larp.exe` (`-TargetMode host`,
    complementing 2-stage MSVC `link.exe` PGO in `scripts\build-pgo.ps1`).
.EXAMPLE
    .\scripts\bolt\run-larp-bolt.ps1 -ProfilePath "C:\path\to\report.csv"
.EXAMPLE
    .\scripts\bolt\run-larp-bolt.ps1 -ProfilePath "report.csv","lbr_edges.csv" -HotBudgetMb 3 -AslrBase 0x7ff6a1200000
.EXAMPLE
    .\scripts\bolt\run-larp-bolt.ps1 -UProfSessionDir "C:\path\to\AMDuProf-Attached-..." -Source uprof-css -HotBudgetMb 3
.EXAMPLE
    .\scripts\bolt\run-larp-bolt.ps1 -EtlPath "C:\path\to\trace.etl" -Source etw-stackwalk -HotBudgetMb 3
.EXAMPLE
    .\scripts\bolt\run-larp-bolt.ps1 -TargetMode host -EtlPath "C:\path\to\trace.etl" -Source etw-stackwalk -HotBudgetMb 4
#>
[CmdletBinding()]
param(
    [ValidateSet('guest', 'host')]
    [string]$TargetMode = 'guest',
    [string]$TargetModule = '',
    [string]$InputExe = '',
    [string]$OutputExe = '',
    [string[]]$ProfilePath = @(),
    [string]$UProfSessionDir = '',
    [string]$EtlPath = '',
    [ValidateSet('auto', 'flat', 'etw-stackwalk', 'uprof-css')]
    [string]$Source = 'auto',
    [string]$AslrBase = '',
    [string]$ImageBase = '',
    [ValidateRange(1, 16)]
    [int]$HotBudgetMb = 3,
    [ValidateRange(0, 4)]
    [int]$Hops = 1,
    [string]$BoltExe = '',
    [ValidateSet('fast-rel', 'release')]
    [string]$BuildProfile = 'fast-rel',
    [string]$ScanSrc = '',
    [switch]$SkipScanSrc,
    [switch]$SkipIndirect,
    [switch]$NoRetargetRdata,
    [switch]$NoVerify,
    [string]$WorkDir = '',
    [string]$CopyToCacheDir = ''
)

$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path -LiteralPath (Join-Path (Join-Path $PSScriptRoot '..') '..')).Path
$isHostMode = ($TargetMode -eq 'host')
if (-not $InputExe) {
    if ($isHostMode) {
        $InputExe = Join-Path $repoRoot 'target\release\larp.exe'
    } elseif ($env:LARP_GAME_DIR) {
        $InputExe = Join-Path $env:LARP_GAME_DIR 'game_scarlett_master.exe'
    }
}
if ($isHostMode -and -not $TargetModule) {
    $TargetModule = Split-Path -Leaf $InputExe
    if (-not $TargetModule) { $TargetModule = 'larp.exe' }
}
$explicitScanSrc = $PSBoundParameters.ContainsKey('ScanSrc') -and -not [string]::IsNullOrWhiteSpace($ScanSrc)
if (-not $ScanSrc -and -not $isHostMode) {
    $ScanSrc = $repoRoot
}
if (-not $OutputExe) {
    $inDir = Split-Path -Parent $InputExe
    $defaultOutLeaf = if ($isHostMode) { 'larp.bolt.exe' } else { 'game_scarlett_master.bolt.exe' }
    $OutputExe = Join-Path $inDir $defaultOutLeaf
}

if (-not (Test-Path -LiteralPath $InputExe -PathType Leaf)) {
    throw "Input executable not found: '$InputExe'"
}

$inFull = [System.IO.Path]::GetFullPath($InputExe)
$outFull = [System.IO.Path]::GetFullPath($OutputExe)
if ([string]::Equals($inFull, $outFull, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to overwrite the original executable '$inFull'. Pass a distinct -OutputExe path."
}
$outLeaf = Split-Path -Leaf $outFull
if ([string]::Equals($outLeaf, 'game_scarlett_master.exe', [System.StringComparison]::OrdinalIgnoreCase) -or
    [string]::Equals($outLeaf, 'larp.exe', [System.StringComparison]::OrdinalIgnoreCase)) {
    $inDirFull = Split-Path -Parent $inFull
    $outDirFull = Split-Path -Parent $outFull
    if ([string]::Equals($inDirFull, $outDirFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to overwrite '$inFull' in place."
    }
}

$etwModuleFilter = if ($TargetModule) { [regex]::Escape($TargetModule) } else { 'larp-image|game_scarlett|larp-bolt-' }

$resolvedProfiles = New-Object System.Collections.Generic.List[string]
foreach ($p in $ProfilePath) {
    if ([string]::IsNullOrWhiteSpace($p)) {
        continue
    }
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
        throw "Profile file not found: '$p'"
    }
    $resolvedProfiles.Add((Resolve-Path -LiteralPath $p).Path)
}

if (-not $WorkDir) {
    $WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) 'larp-bolt-work'
}

if ($Source -eq 'etw-stackwalk' -and -not $EtlPath -and $resolvedProfiles.Count -eq 0) {
    throw '-Source etw-stackwalk requires -EtlPath (or pre-exported -ProfilePath).'
}
if ($Source -eq 'uprof-css' -and -not $UProfSessionDir -and $resolvedProfiles.Count -eq 0) {
    throw '-Source uprof-css requires -UProfSessionDir (or pre-exported -ProfilePath).'
}

if ($UProfSessionDir) {
    if (-not (Test-Path -LiteralPath $UProfSessionDir -PathType Container)) {
        throw "AMD uProf session directory not found: '$UProfSessionDir'"
    }
    $wantUprofCss = ($Source -eq 'uprof-css') -or ($Source -eq 'auto')
    $existingCsv = Join-Path $UProfSessionDir 'report.csv'
    $existingHasCallGraph = $false
    if (Test-Path -LiteralPath $existingCsv -PathType Leaf) {
        $existingHasCallGraph = [bool](Select-String -LiteralPath $existingCsv -Pattern 'CALL\s*GRAPH|CALLSTACK|CALLER\s*,|PARENT\s*,|\bCSS\b' -Quiet -ErrorAction SilentlyContinue)
    }
    if ((Test-Path -LiteralPath $existingCsv -PathType Leaf) -and (-not $wantUprofCss -or $existingHasCallGraph -or $Source -eq 'flat')) {
        Write-Host "[larp-bolt] Reusing existing uProf report: $existingCsv"
        $resolvedProfiles.Add((Resolve-Path -LiteralPath $existingCsv).Path)
    } else {
        $uprofCli = Get-Command -Name 'AMDuProfCLI.exe' -ErrorAction SilentlyContinue
        if (-not $uprofCli) {
            throw "AMDuProfCLI.exe not found on PATH; cannot convert '$UProfSessionDir'."
        }
        New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null
        if ($wantUprofCss) {
            $uprofOut = Join-Path $WorkDir 'uprof-css-report'
            New-Item -ItemType Directory -Path $uprofOut -Force | Out-Null
            Write-Host "[larp-bolt] Exporting AMD uProf call-graph/CSS report (-g --detail) -> $uprofOut"
            & $uprofCli.Source report --input-dir $UProfSessionDir -g --detail --cutoff 0 --report-output $uprofOut
            if ($LASTEXITCODE -ne 0) {
                if ($Source -eq 'uprof-css') {
                    throw "AMDuProfCLI call-graph/CSS report (-g --detail) failed with exit code $LASTEXITCODE."
                }
                Write-Warning "AMDuProfCLI -g --detail failed (exit $LASTEXITCODE); retrying flat report."
                $uprofOut = Join-Path $WorkDir 'uprof-report'
                New-Item -ItemType Directory -Path $uprofOut -Force | Out-Null
                & $uprofCli.Source report --input-dir $UProfSessionDir --cutoff 0 --report-output $uprofOut
                if ($LASTEXITCODE -ne 0) {
                    throw "AMDuProfCLI report failed with exit code $LASTEXITCODE."
                }
            }
        } else {
            $uprofOut = Join-Path $WorkDir 'uprof-report'
            New-Item -ItemType Directory -Path $uprofOut -Force | Out-Null
            Write-Host "[larp-bolt] Exporting AMD uProf session -> $uprofOut"
            & $uprofCli.Source report --input-dir $UProfSessionDir --cutoff 0 --report-output $uprofOut
            if ($LASTEXITCODE -ne 0) {
                throw "AMDuProfCLI report failed with exit code $LASTEXITCODE."
            }
        }
        $genCsv = Join-Path $uprofOut 'report.csv'
        if (-not (Test-Path -LiteralPath $genCsv -PathType Leaf)) {
            throw "AMDuProfCLI completed without producing '$genCsv'."
        }
        $resolvedProfiles.Add($genCsv)
        $extraUprofCsvs = @(Get-ChildItem -LiteralPath $uprofOut -Filter '*.csv' -File -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -ne $genCsv -and $_.Name -match 'call|css|graph' })
        foreach ($extra in $extraUprofCsvs) {
            if (-not $resolvedProfiles.Contains($extra.FullName)) {
                Write-Host "[larp-bolt] Including AMDuProfCLI call-graph CSV: $($extra.FullName)"
                $resolvedProfiles.Add($extra.FullName)
            }
        }
    }
}

$detectedEtlBase = ''
if ($EtlPath) {
    if (-not (Test-Path -LiteralPath $EtlPath -PathType Leaf)) {
        throw "ETW trace not found: '$EtlPath'"
    }
    $xperf = Get-Command -Name 'xperf.exe' -ErrorAction SilentlyContinue
    if (-not $xperf) {
        throw "xperf.exe not found on PATH; cannot convert '$EtlPath'."
    }
    New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null
    $etwTxt = Join-Path $WorkDir 'etw_profile.txt'
    Write-Host "[larp-bolt] Exporting ETW profile -> $etwTxt"
    & $xperf.Source -i $EtlPath -o $etwTxt -a profile -detail
    if ($LASTEXITCODE -ne 0) {
        throw "xperf profile export failed with exit code $LASTEXITCODE."
    }
    if (-not $AslrBase) {
        $imgTxt = Join-Path $WorkDir 'etw_imageload.txt'
        & $xperf.Source -i $EtlPath -o $imgTxt -a dumper -range 0 100000000 2>$null
        if (Test-Path -LiteralPath $imgTxt -PathType Leaf) {
            $match = Select-String -Path $imgTxt -Pattern 'I-DCStart|ImageLoad' -ErrorAction SilentlyContinue |
                Where-Object {
                    $parts = $_.Line -split ','
                    $modCol = if ($parts.Count -gt 0) { $parts[$parts.Count - 1].Trim().Trim('"') } else { '' }
                    ($modCol -match $etwModuleFilter) -and ($_.Line -match '(0x[0-9a-fA-F]{8,16})')
                } |
                Select-Object -First 1
            if ($match -and ($match.Line -match '(0x[0-9a-fA-F]{8,16})')) {
                $detectedEtlBase = $Matches[1]
                Write-Host "[larp-bolt] Detected $TargetMode module base from ETW: $detectedEtlBase"
            }
        }
    }
    $resolvedProfiles.Add($etwTxt)

    $wantEtwStacks = ($Source -eq 'etw-stackwalk') -or ($Source -eq 'auto')
    if ($wantEtwStacks) {
        $etwStacks = Join-Path $WorkDir 'etw_stacks.txt'
        Write-Host "[larp-bolt] Exporting ETW call stacks (xperf -a stack -process larp.exe -butterfly 1) -> $etwStacks"
        & $xperf.Source -i $EtlPath -o $etwStacks -a stack -process larp.exe -butterfly 1
        $stackExit = $LASTEXITCODE
        $stackBytes = if (Test-Path -LiteralPath $etwStacks -PathType Leaf) { (Get-Item -LiteralPath $etwStacks).Length } else { 0 }
        if ($stackExit -ne 0 -or $stackBytes -eq 0) {
            Write-Warning "xperf -a stack -process larp.exe produced exit=$stackExit bytes=$stackBytes; retrying without -process filter."
            & $xperf.Source -i $EtlPath -o $etwStacks -a stack -butterfly 1
            $stackExit = $LASTEXITCODE
            $stackBytes = if (Test-Path -LiteralPath $etwStacks -PathType Leaf) { (Get-Item -LiteralPath $etwStacks).Length } else { 0 }
        }
        if ($stackExit -ne 0 -or $stackBytes -eq 0) {
            if ($Source -eq 'etw-stackwalk') {
                Write-Warning "xperf call-stack butterfly export failed (exit=$stackExit, bytes=$stackBytes); attempting xperf -a dumper Stack, extraction."
            } else {
                Write-Warning "ETW trace did not yield butterfly edges (exit=$stackExit, bytes=$stackBytes); attempting xperf -a dumper Stack, extraction."
            }
        } else {
            $hasTitleButterfly = [bool](Select-String -LiteralPath $etwStacks -Pattern $etwModuleFilter -Quiet -ErrorAction SilentlyContinue)
            if ($hasTitleButterfly) {
                $resolvedProfiles.Add($etwStacks)
            } else {
                Write-Warning "xperf -a stack -butterfly produced no matching $TargetMode frames; attempting xperf -a dumper Stack, extraction."
            }
        }

        if (-not ($resolvedProfiles | Where-Object { $_ -eq $etwStacks })) {
            $etwDumperRaw = Join-Path $WorkDir 'etw_dumper_raw.txt'
            $etwDumperStacks = Join-Path $WorkDir 'etw_dumper_stacks.txt'
            Write-Host "[larp-bolt] Exporting ETW -stackwalk Profile frames (xperf -a dumper) -> $etwDumperStacks"
            & $xperf.Source -i $EtlPath -o $etwDumperRaw -a dumper
            $dumperExit = $LASTEXITCODE
            if ($dumperExit -eq 0 -and (Test-Path -LiteralPath $etwDumperRaw -PathType Leaf)) {
                $keptLines = New-Object System.Collections.Generic.List[string]
                if ($detectedEtlBase) {
                    $keptLines.Add("# aslr_base=$detectedEtlBase")
                }
                foreach ($line in [System.IO.File]::ReadLines($etwDumperRaw)) {
                    if ($line -match '^(?:\s*)(?:I-DCStart|ImageLoad|Stack),' -and $line -match $etwModuleFilter) {
                        $keptLines.Add($line)
                    }
                }
                Remove-Item -LiteralPath $etwDumperRaw -Force -ErrorAction SilentlyContinue
                if ($keptLines.Count -gt 0) {
                    [System.IO.File]::WriteAllLines($etwDumperStacks, $keptLines, [System.Text.Encoding]::UTF8)
                    $resolvedProfiles.Add($etwDumperStacks)
                } elseif ($Source -eq 'etw-stackwalk') {
                    throw "xperf -a dumper yielded 0 matching $TargetMode Stack, call-graph rows for '$EtlPath'."
                }
            } elseif ($Source -eq 'etw-stackwalk') {
                throw "xperf call-stack export failed (butterfly exit=$stackExit, dumper exit=$dumperExit) for '$EtlPath'."
            }
        }
    }
}

if ($resolvedProfiles.Count -eq 0) {
    throw 'At least one profile input is required (-ProfilePath, -UProfSessionDir, or -EtlPath).'
}

if (-not $BoltExe) {
    $targetRoot = $env:CARGO_TARGET_DIR
    if (-not $targetRoot) {
        $targetRoot = Join-Path $repoRoot 'target'
    }
    $candidates = @(
        (Join-Path (Join-Path $targetRoot $BuildProfile) 'larp-bolt.exe'),
        (Join-Path (Join-Path $targetRoot 'release') 'larp-bolt.exe'),
        (Join-Path (Join-Path $targetRoot 'fast-rel') 'larp-bolt.exe')
    )
    foreach ($cand in $candidates) {
        if (Test-Path -LiteralPath $cand -PathType Leaf) {
            $BoltExe = $cand
            break
        }
    }
    if (-not $BoltExe) {
        Write-Host "[larp-bolt] Building larp-bolt (--profile $BuildProfile)..."
        Push-Location -LiteralPath $repoRoot
        try {
            & cargo build --profile $BuildProfile -p larp-bolt
            if ($LASTEXITCODE -ne 0) {
                throw "cargo build -p larp-bolt failed with exit code $LASTEXITCODE."
            }
        } finally {
            Pop-Location
        }
        $BoltExe = Join-Path (Join-Path $targetRoot $BuildProfile) 'larp-bolt.exe'
    }
}

if (-not (Test-Path -LiteralPath $BoltExe -PathType Leaf)) {
    throw "larp-bolt executable not found: '$BoltExe'"
}

$argsList = New-Object System.Collections.Generic.List[string]
$argsList.Add('--input')
$argsList.Add($inFull)
$argsList.Add('--output')
$argsList.Add($outFull)
foreach ($prof in $resolvedProfiles) {
    $argsList.Add('--profile')
    $argsList.Add($prof)
}
$argsList.Add('--hot-budget-mb')
$argsList.Add($HotBudgetMb.ToString())
$argsList.Add('--hops')
$argsList.Add($Hops.ToString())
if (-not $SkipScanSrc -and ((-not $isHostMode) -or $explicitScanSrc) -and $ScanSrc) {
    $argsList.Add('--scan-src')
    $argsList.Add($ScanSrc)
}
if ($TargetModule) {
    $argsList.Add('--target-module')
    $argsList.Add($TargetModule)
}
$effectiveAslr = $AslrBase
if (-not $effectiveAslr -and $detectedEtlBase) {
    $effectiveAslr = $detectedEtlBase
}
if ($effectiveAslr) {
    $argsList.Add('--aslr-base')
    $argsList.Add($effectiveAslr)
} elseif ($ImageBase) {
    $argsList.Add('--image-base')
    $argsList.Add($ImageBase)
}
if ($SkipIndirect) {
    $argsList.Add('--skip-indirect')
}
if ($NoRetargetRdata) {
    $argsList.Add('--no-retarget-rdata')
}
if (-not $NoVerify) {
    $argsList.Add('--verify')
}

Write-Host "[larp-bolt] Mode     : $TargetMode$(if ($TargetModule) { " (target_module=$TargetModule)" } else { ' (guest larp-image)' })"
Write-Host "[larp-bolt] Source   : $Source"
Write-Host "[larp-bolt] Binary   : $BoltExe"
Write-Host "[larp-bolt] Input    : $inFull (read-only)"
Write-Host "[larp-bolt] Output   : $outFull"
Write-Host "[larp-bolt] Budget   : $HotBudgetMb MiB (clamped 1..=16 MiB and available code)"
Write-Host "[larp-bolt] Profiles : $($resolvedProfiles.Count)"

$outputLines = & $BoltExe @argsList
$exitCode = $LASTEXITCODE
foreach ($line in $outputLines) {
    Write-Host $line
}
if ($exitCode -ne 0) {
    throw "larp-bolt exited with code $exitCode."
}

$sourceHash = ''
$movedSummary = ''
$hotSummary = ''
foreach ($line in $outputLines) {
    $s = [string]$line
    if ($s -match '^source hash\s+([0-9a-fA-F]{64})') {
        $sourceHash = $Matches[1]
    } elseif ($s -match '^moved funcs\s+(.+)$') {
        $movedSummary = $Matches[1].Trim()
    } elseif ($s -match '^\.texthot VA\s+(.+)$') {
        $hotSummary = $Matches[1].Trim()
    }
}

Write-Host "[larp-bolt] Summary  : mode=$TargetMode | budget=${HotBudgetMb}MiB | moved=($movedSummary) | texthot=($hotSummary)"
Write-Host "[larp-bolt] Note     : .texthot uses HFSort/C3 + ExtTSP layout and is 2 MiB-aligned (0x200000) for in-place VirtualAlloc2/SEC_LARGE_PAGES/MapViewOfFile3 backing when SeLockMemoryPrivilege is enabled (automatic unprivileged VirtualLock fallback)."
if ($isHostMode) {
    Write-Host "[larp-bolt] To use   : launch '$outFull' directly (original larp.exe left untouched)"
} else {
    Write-Host "[larp-bolt] To use   : set LARP_BOLT_IMAGE=$outFull"
}

if (-not $isHostMode -and $CopyToCacheDir -and $sourceHash.Length -ge 16) {
    $imagesDir = Join-Path $CopyToCacheDir 'images'
    New-Item -ItemType Directory -Path $imagesDir -Force | Out-Null
    $cacheDst = Join-Path $imagesDir ("larp-bolt-{0}.exe" -f $sourceHash.Substring(0, 16))
    Copy-Item -LiteralPath $outFull -Destination $cacheDst -Force
    Write-Host "[larp-bolt] Copied   : $cacheDst (auto-discovered by larp.exe)"
}
