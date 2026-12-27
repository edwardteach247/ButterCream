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
[CmdletBinding(SupportsShouldProcess = $true)]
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
    [switch]$RequireMoved,
    [string]$WorkDir = '',
    [string]$CopyToCacheDir = '',
    [string]$MetadataJsonPath = ''
)

$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path -LiteralPath (Join-Path (Join-Path $PSScriptRoot '..') '..')).Path
$workspaceRoot = if ($env:BUTTERCREAM_ROOT) {
    $env:BUTTERCREAM_ROOT
} else {
    $p1 = Split-Path -Parent $repoRoot
    if ($p1 -and (Split-Path -Leaf $p1) -ieq 'worktrees') {
        $p2 = Split-Path -Parent $p1
        if ($p2 -and (Split-Path -Leaf $p2) -ieq 'runs') { Split-Path -Parent $p2 } else { $p1 }
    } else {
        $p1
    }
}
$isWhatIf = [bool]$WhatIfPreference
$isHostMode = ($TargetMode -eq 'host')

function Find-BoltToolExe {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [string[]]$GlobPaths = @(),
        [switch]$PreferPathsFirst
    )
    if ($PreferPathsFirst) {
        foreach ($g in $GlobPaths) {
            $hits = @(Get-Item -Path $g -ErrorAction SilentlyContinue | Sort-Object FullName -Descending)
            if ($hits.Count -gt 0) { return $hits[0].FullName }
        }
    }
    $cmd = Get-Command -Name $Name -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { return $cmd.Source }
    if (-not $PreferPathsFirst) {
        foreach ($g in $GlobPaths) {
            $hits = @(Get-Item -Path $g -ErrorAction SilentlyContinue | Sort-Object FullName -Descending)
            if ($hits.Count -gt 0) { return $hits[0].FullName }
        }
    }
    return $null
}

function Resolve-UProfSessionDir {
    param([Parameter(Mandatory = $true)][string]$InputDir)
    if (-not (Test-Path -LiteralPath $InputDir -PathType Container)) {
        throw "AMD uProf session directory not found: '$InputDir'"
    }
    $full = (Resolve-Path -LiteralPath $InputDir).Path
    $leaf = Split-Path -Leaf $full
    if ($leaf -like 'AMDuProf-*') {
        return $full
    }
    $direct = @(Get-ChildItem -LiteralPath $full -Directory -Filter 'AMDuProf-*' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending)
    if ($direct.Count -gt 0) {
        return $direct[0].FullName
    }
    $uprofSub = Join-Path $full 'uprof'
    if (Test-Path -LiteralPath $uprofSub -PathType Container) {
        $nested = @(Get-ChildItem -LiteralPath $uprofSub -Directory -Filter 'AMDuProf-*' -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime -Descending)
        if ($nested.Count -gt 0) {
            return $nested[0].FullName
        }
    }
    return $full
}

function Parse-HexUInt64 {
    param([string]$HexText)
    if ([string]::IsNullOrWhiteSpace($HexText)) { return $null }
    $clean = $HexText.Trim()
    if ($clean.StartsWith('0x') -or $clean.StartsWith('0X')) {
        $clean = $clean.Substring(2)
    }
    $val = [uint64]0
    if ([uint64]::TryParse($clean, [System.Globalization.NumberStyles]::HexNumber, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$val)) {
        return $val
    }
    return $null
}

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
    $inDir = if ($InputExe) { Split-Path -Parent $InputExe } else { $repoRoot }
    $defaultOutLeaf = if ($isHostMode) { 'larp.bolt.exe' } else { 'game_scarlett_master.bolt.exe' }
    $OutputExe = Join-Path $inDir $defaultOutLeaf
}

if (-not $InputExe) {
    throw "No -InputExe specified (set -InputExe or LARP_GAME_DIR for guest mode)."
}
if (-not (Test-Path -LiteralPath $InputExe -PathType Leaf)) {
    if (-not $isWhatIf) {
        throw "Input executable not found: '$InputExe'"
    }
    Write-Host "[larp-bolt] [WhatIf] Note: input executable not present yet: '$InputExe'"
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
$uprofRawVaPattern = if ($TargetModule) {
    "(?i)$([regex]::Escape($TargetModule))!0x[0-9a-f]{6,16}"
} else {
    '(?i)(?:larp-image|game_scarlett|larp-bolt-)[^!"\r\n]*!0x[0-9a-f]{6,16}'
}

$resolvedProfiles = New-Object System.Collections.Generic.List[string]
foreach ($p in $ProfilePath) {
    if ([string]::IsNullOrWhiteSpace($p)) {
        continue
    }
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
        if (-not $isWhatIf) {
            throw "Profile file not found: '$p'"
        }
        $resolvedProfiles.Add([System.IO.Path]::GetFullPath($p))
        continue
    }
    $resolvedProfiles.Add((Resolve-Path -LiteralPath $p).Path)
}

if (-not $WorkDir) {
    $WorkDir = Join-Path (Join-Path ([System.IO.Path]::GetTempPath()) 'larp-bolt-work') $TargetMode
}

if ($Source -eq 'etw-stackwalk' -and -not $EtlPath -and $resolvedProfiles.Count -eq 0) {
    throw '-Source etw-stackwalk requires -EtlPath (or pre-exported -ProfilePath).'
}
if ($Source -eq 'uprof-css' -and -not $UProfSessionDir -and $resolvedProfiles.Count -eq 0) {
    throw '-Source uprof-css requires -UProfSessionDir (or pre-exported -ProfilePath).'
}

$uprofCliPath = Find-BoltToolExe -Name 'AMDuProfCLI.exe' -GlobPaths @(
    'C:\Program Files\AMD\AMDuProf*\bin\AMDuProfCLI.exe',
    (Join-Path $workspaceRoot 'tools\amduprof*\bin\AMDuProfCLI.exe')
)
$xperfPath = Find-BoltToolExe -Name 'xperf.exe' -GlobPaths @(
    'C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\xperf.exe',
    'C:\Program Files (x86)\Windows Kits\8.1\Windows Performance Toolkit\xperf.exe'
) -PreferPathsFirst

if ($UProfSessionDir) {
    $resolvedUProfSession = if (Test-Path -LiteralPath $UProfSessionDir -PathType Container) {
        Resolve-UProfSessionDir -InputDir $UProfSessionDir
    } elseif ($isWhatIf) {
        [System.IO.Path]::GetFullPath($UProfSessionDir)
    } else {
        throw "AMD uProf session directory not found: '$UProfSessionDir'"
    }
    $wantUprofCss = ($Source -eq 'uprof-css') -or ($Source -eq 'auto')
    $existingCsv = Join-Path $resolvedUProfSession 'report.csv'
    $existingHasCallGraph = $false
    $existingHasRawVa = $false
    if (Test-Path -LiteralPath $existingCsv -PathType Leaf) {
        $existingHasCallGraph = [bool](Select-String -LiteralPath $existingCsv -Pattern 'CALL\s*GRAPH|CALLSTACK|CALLER\s*,|PARENT\s*,|\bCSS\b' -Quiet -ErrorAction SilentlyContinue)
        $existingHasRawVa = [bool](Select-String -LiteralPath $existingCsv -Pattern $uprofRawVaPattern -Quiet -ErrorAction SilentlyContinue)
    }
    # Host larp.exe reports exported with --symbol-path replace hex VAs with symbol names;
    # require raw `module!0x...` hex VAs before reusing an existing report.csv.
    $canReuseExisting = (Test-Path -LiteralPath $existingCsv -PathType Leaf) -and $existingHasRawVa -and (-not $wantUprofCss -or $existingHasCallGraph -or $Source -eq 'flat')
    if ($canReuseExisting) {
        Write-Host "[larp-bolt] Reusing existing unsymbolized uProf report: $existingCsv"
        $resolvedProfiles.Add((Resolve-Path -LiteralPath $existingCsv).Path)
    } elseif ($isWhatIf) {
        $uprofOutPreview = Join-Path $WorkDir $(if ($wantUprofCss) { 'uprof-css-report' } else { 'uprof-report' })
        Write-Host "[larp-bolt] [WhatIf] Would export AMD uProf session '$resolvedUProfSession' (raw VAs, css=$wantUprofCss, tool=$(if ($uprofCliPath) { $uprofCliPath } else { 'AMDuProfCLI.exe' })) -> $uprofOutPreview"
        $resolvedProfiles.Add((Join-Path $uprofOutPreview 'report.csv'))
    } else {
        if (-not $uprofCliPath) {
            throw "AMDuProfCLI.exe not found on PATH or standard install dirs; cannot convert '$resolvedUProfSession'."
        }
        New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null
        if ($wantUprofCss) {
            $uprofOut = Join-Path $WorkDir 'uprof-css-report'
            New-Item -ItemType Directory -Path $uprofOut -Force | Out-Null
            Write-Host "[larp-bolt] Exporting AMD uProf call-graph/CSS report (-g --detail, raw hex VAs) -> $uprofOut"
            & $uprofCliPath report --input-dir $resolvedUProfSession -g --detail --cutoff 0 --report-output $uprofOut
            if ($LASTEXITCODE -ne 0) {
                if ($Source -eq 'uprof-css') {
                    throw "AMDuProfCLI call-graph/CSS report (-g --detail) failed with exit code $LASTEXITCODE."
                }
                Write-Warning "AMDuProfCLI -g --detail failed (exit $LASTEXITCODE); retrying flat report."
                $uprofOut = Join-Path $WorkDir 'uprof-report'
                New-Item -ItemType Directory -Path $uprofOut -Force | Out-Null
                & $uprofCliPath report --input-dir $resolvedUProfSession --cutoff 0 --report-output $uprofOut
                if ($LASTEXITCODE -ne 0) {
                    throw "AMDuProfCLI report failed with exit code $LASTEXITCODE."
                }
            }
        } else {
            $uprofOut = Join-Path $WorkDir 'uprof-report'
            New-Item -ItemType Directory -Path $uprofOut -Force | Out-Null
            Write-Host "[larp-bolt] Exporting AMD uProf session (raw hex VAs) -> $uprofOut"
            & $uprofCliPath report --input-dir $resolvedUProfSession --cutoff 0 --report-output $uprofOut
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
$detectedEtlSize = [uint64]0x10000000
if ($EtlPath) {
    if (-not (Test-Path -LiteralPath $EtlPath -PathType Leaf)) {
        if (-not $isWhatIf) {
            throw "ETW trace not found: '$EtlPath'"
        }
    }
    if ($isWhatIf) {
        $wantEtwStacksPreview = ($Source -eq 'etw-stackwalk') -or ($Source -eq 'auto')
        Write-Host "[larp-bolt] [WhatIf] Would export ETW '$EtlPath' via $(if ($xperfPath) { $xperfPath } else { 'xperf.exe' }) (profile -detail; stackwalk=$wantEtwStacksPreview) -> $WorkDir"
        $resolvedProfiles.Add((Join-Path $WorkDir 'etw_profile.txt'))
        if ($wantEtwStacksPreview) {
            $resolvedProfiles.Add((Join-Path $WorkDir 'etw_stacks.txt'))
        }
    } else {
        if (-not $xperfPath) {
            throw "xperf.exe not found on PATH or Windows Performance Toolkit; cannot convert '$EtlPath'."
        }
        New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null
        $wantEtwStacks = ($Source -eq 'etw-stackwalk') -or ($Source -eq 'auto')
        $etwTxt = Join-Path $WorkDir 'etw_profile.txt'
        Write-Host "[larp-bolt] Exporting ETW profile -> $etwTxt"
        $prevXperfEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & $xperfPath -i $EtlPath -o $etwTxt -a profile -detail 2>$null
            $xperfRc = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevXperfEap
        }
        if ($xperfRc -ne 0) {
            throw "xperf profile export failed with exit code $xperfRc."
        }
        $etwProfileHasAddrs = (Test-Path -LiteralPath $etwTxt -PathType Leaf) -and [bool](Select-String -LiteralPath $etwTxt -Pattern '(!0x|\+0x)' -Quiet -ErrorAction SilentlyContinue)
        if ($etwProfileHasAddrs) {
            $resolvedProfiles.Add($etwTxt)
        }

        $etwDumperRaw = Join-Path $WorkDir 'etw_dumper_raw.txt'
        $etwDumperStacks = Join-Path $WorkDir 'etw_dumper_stacks.txt'
        Write-Host "[larp-bolt] Exporting ETW dumper (ImageLoad + SampledProfile + Stack) -> $etwDumperStacks"
        $prevXperfEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & $xperfPath -i $EtlPath -o $etwDumperRaw -a dumper 2>$null
            $dumperExit = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevXperfEap
        }
        if ($dumperExit -ne 0 -or -not (Test-Path -LiteralPath $etwDumperRaw -PathType Leaf)) {
            throw "xperf -a dumper failed (exit=$dumperExit) for '$EtlPath'."
        }

        if (-not ('LarpBoltEtwExtractor' -as [type])) {
            Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;

public sealed class LarpBoltEtwResult {
    public string BaseHex;
    public ulong BaseAddr;
    public ulong SpanBytes;
    public long SampleEvents;
    public long StackFrames;
    public long EdgeEvents;
    public int UniqueSamples;
    public int UniqueEdges;
}

public static class LarpBoltEtwExtractor {
    private static bool TryParseHex(string s, out ulong val) {
        val = 0;
        if (string.IsNullOrEmpty(s)) return false;
        s = s.Trim().Trim('"', '\'');
        if (s.StartsWith("0x", StringComparison.OrdinalIgnoreCase)) s = s.Substring(2);
        else return false;
        if (s.Length == 0) return false;
        return ulong.TryParse(s, NumberStyles.HexNumber, CultureInfo.InvariantCulture, out val);
    }

    public static LarpBoltEtwResult Extract(string rawPath, string outPath, string moduleRegex, string explicitBaseHex, bool includeStacks) {
        var res = new LarpBoltEtwResult { BaseHex = "", BaseAddr = 0, SpanBytes = 0x10000000UL };
        var modRx = new Regex(moduleRegex, RegexOptions.IgnoreCase | RegexOptions.Compiled);
        ulong explicitBase = 0;
        bool hasExplicitBase = TryParseHex(explicitBaseHex, out explicitBase) && explicitBase >= 0x10000000UL;
        if (hasExplicitBase) {
            res.BaseAddr = explicitBase;
            res.BaseHex = "0x" + explicitBase.ToString("x16");
        }

        // Pass 1: find ImageLoad / I-DCStart / I-DCEnd for target module (I-DCEnd is often at end of dump).
        using (var sr = new StreamReader(rawPath, Encoding.UTF8, true, 1 << 20)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                if (line.IndexOf("I-DC", StringComparison.Ordinal) < 0 && line.IndexOf("ImageLoad", StringComparison.Ordinal) < 0)
                    continue;
                string t = line.TrimStart();
                if (!(t.StartsWith("I-DCStart,", StringComparison.Ordinal) || t.StartsWith("I-DCEnd,", StringComparison.Ordinal) || t.StartsWith("ImageLoad,", StringComparison.Ordinal)))
                    continue;
                string[] parts = t.Split(',');
                if (parts.Length < 5) continue;
                string modCol = parts[parts.Length - 1].Trim().Trim('"');
                if (!modRx.IsMatch(modCol)) {
                    bool matchedAny = false;
                    for (int i = 4; i < parts.Length; i++) {
                        string c = parts[i].Trim().Trim('"');
                        if (c.Length > 0 && !c.StartsWith("0x", StringComparison.OrdinalIgnoreCase) && modRx.IsMatch(c)) {
                            matchedAny = true;
                            break;
                        }
                    }
                    if (!matchedAny) continue;
                }
                ulong foundBase = 0;
                ulong foundSpan = 0;
                for (int i = 3; i < parts.Length; i++) {
                    ulong v;
                    if (!TryParseHex(parts[i], out v)) continue;
                    if (foundBase == 0) {
                        if (v >= 0x10000000UL) foundBase = v;
                    } else {
                        if (v > foundBase && (v - foundBase) <= 0x80000000UL) {
                            foundSpan = v - foundBase;
                            break;
                        }
                        if (v >= 0x10000UL && v <= 0x80000000UL) {
                            foundSpan = v;
                            break;
                        }
                    }
                }
                if (foundBase != 0) {
                    if (!hasExplicitBase) {
                        res.BaseAddr = foundBase;
                        res.BaseHex = "0x" + foundBase.ToString("x16");
                    }
                    if (foundSpan > 0) res.SpanBytes = foundSpan;
                    break;
                }
            }
        }

        if (res.BaseAddr == 0) {
            return res;
        }
        ulong baseAddr = res.BaseAddr;
        ulong endAddr = baseAddr + res.SpanBytes;

        var samples = new Dictionary<ulong, long>(65536);
        var edges = new Dictionary<string, long>(65536);
        string curKey = null;
        var curFrames = new List<ulong>(64);

        Action flushStack = () => {
            if (curFrames.Count >= 2) {
                for (int i = 0; i + 1 < curFrames.Count; i++) {
                    ulong callee = curFrames[i];
                    ulong caller = curFrames[i + 1];
                    if (callee != 0 && caller != 0) {
                        string ek = "0x" + caller.ToString("x16") + " -> 0x" + callee.ToString("x16");
                        long prev;
                        edges.TryGetValue(ek, out prev);
                        edges[ek] = prev + 1;
                        res.EdgeEvents++;
                    }
                }
            }
            curFrames.Clear();
        };

        // Pass 2: aggregate SampledProfile hits + Stack call edges inside [baseAddr, endAddr).
        using (var sr = new StreamReader(rawPath, Encoding.UTF8, true, 1 << 20)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                string t = line.TrimStart();
                if (t.StartsWith("SampledProfile,", StringComparison.Ordinal)) {
                    string[] cols = t.Split(',');
                    if (cols.Length >= 5) {
                        ulong pc;
                        if (TryParseHex(cols[4], out pc) && pc >= baseAddr && pc < endAddr) {
                            long prev;
                            samples.TryGetValue(pc, out prev);
                            samples[pc] = prev + 1;
                            res.SampleEvents++;
                        }
                    }
                } else if (includeStacks && t.StartsWith("Stack,", StringComparison.Ordinal)) {
                    string[] cols = t.Split(',');
                    if (cols.Length < 5) continue;
                    string c3 = cols[3].Trim();
                    int frameNo;
                    if (int.TryParse(c3, NumberStyles.Integer, CultureInfo.InvariantCulture, out frameNo) && frameNo >= 1) {
                        // Windows 11 single-frame-per-line format: Stack, ts, tid, No., Address, Module!Addr
                        string key = cols[1].Trim() + "|" + cols[2].Trim();
                        if (curKey != key || frameNo == 1) {
                            flushStack();
                            curKey = key;
                        }
                        ulong addr;
                        if (TryParseHex(cols[4], out addr) && addr >= baseAddr && addr < endAddr) {
                            curFrames.Add(addr);
                            res.StackFrames++;
                        } else {
                            curFrames.Add(0);
                        }
                    } else if (c3.StartsWith("0x", StringComparison.OrdinalIgnoreCase)) {
                        // Legacy multi-frame single-line format: Stack, ts, tid, leaf, caller, ...
                        flushStack();
                        curKey = null;
                        for (int i = 3; i < cols.Length; i++) {
                            ulong addr;
                            if (TryParseHex(cols[i], out addr) && addr >= baseAddr && addr < endAddr) {
                                curFrames.Add(addr);
                                res.StackFrames++;
                            } else {
                                curFrames.Add(0);
                            }
                        }
                        flushStack();
                    }
                }
            }
        }
        flushStack();

        using (var sw = new StreamWriter(outPath, false, Encoding.UTF8, 1 << 16)) {
            sw.WriteLine("# aslr_base=" + res.BaseHex);
            foreach (var kv in edges) {
                sw.Write(kv.Key);
                sw.Write(", ");
                sw.WriteLine(kv.Value);
            }
            foreach (var kv in samples) {
                sw.Write("0x");
                sw.Write(kv.Key.ToString("x16"));
                sw.Write(',');
                sw.WriteLine(kv.Value);
            }
        }
        res.UniqueSamples = samples.Count;
        res.UniqueEdges = edges.Count;
        return res;
    }
}
'@
        }

        $etwRes = [LarpBoltEtwExtractor]::Extract($etwDumperRaw, $etwDumperStacks, $etwModuleFilter, $AslrBase, $wantEtwStacks)
        Remove-Item -LiteralPath $etwDumperRaw -Force -ErrorAction SilentlyContinue
        if ($etwRes.BaseHex) {
            $detectedEtlBase = $etwRes.BaseHex
            $detectedEtlSize = $etwRes.SpanBytes
            Write-Host ("[larp-bolt] Detected {0} module base from ETW: {1} (span=0x{2:x})" -f $TargetMode, $detectedEtlBase, $detectedEtlSize)
        }
        if ($etwRes.UniqueSamples -gt 0 -or $etwRes.UniqueEdges -gt 0) {
            Write-Host ("[larp-bolt] Extracted ETW {0} profile -> {1} (samples={2} [{3} unique], edges={4} [{5} unique], frames={6})" -f $TargetMode, $etwDumperStacks, $etwRes.SampleEvents, $etwRes.UniqueSamples, $etwRes.EdgeEvents, $etwRes.UniqueEdges, $etwRes.StackFrames)
            $resolvedProfiles.Add($etwDumperStacks)
        } elseif ($Source -eq 'etw-stackwalk') {
            throw "xperf -a dumper yielded 0 matching $TargetMode samples/edges for '$EtlPath' (detectedBase='$detectedEtlBase')."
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
    $boltSrcNewest = @(
        Get-ChildItem -Path (Join-Path $repoRoot 'crates\larp-bolt\src'), (Join-Path $repoRoot 'crates\larp-titledb\src') -Recurse -File -Filter '*.rs' -ErrorAction SilentlyContinue
    ) | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    $candidates = @(
        (Join-Path (Join-Path $targetRoot $BuildProfile) 'larp-bolt.exe'),
        (Join-Path (Join-Path $targetRoot 'release') 'larp-bolt.exe'),
        (Join-Path (Join-Path $targetRoot 'fast-rel') 'larp-bolt.exe')
    )
    foreach ($cand in $candidates) {
        if (Test-Path -LiteralPath $cand -PathType Leaf) {
            $candTime = (Get-Item -LiteralPath $cand).LastWriteTimeUtc
            if (-not $boltSrcNewest -or $candTime -ge $boltSrcNewest.LastWriteTimeUtc) {
                $BoltExe = $cand
                break
            } else {
                Write-Host "[larp-bolt] Ignoring stale $cand ($($candTime.ToString('u')) < $($boltSrcNewest.Name) $($boltSrcNewest.LastWriteTimeUtc.ToString('u')))"
            }
        }
    }
    if (-not $BoltExe) {
        $BoltExe = Join-Path (Join-Path $targetRoot $BuildProfile) 'larp-bolt.exe'
        if ($isWhatIf) {
            Write-Host "[larp-bolt] [WhatIf] Would build larp-bolt via: cargo build --profile $BuildProfile -p larp-bolt -> $BoltExe"
        } else {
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
        }
    }
}

if (-not $isWhatIf -and -not (Test-Path -LiteralPath $BoltExe -PathType Leaf)) {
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
$etwHasEmbeddedBase = [bool]($resolvedProfiles | Where-Object { $_ -like '*etw_dumper_stacks.txt' })
if (-not $effectiveAslr -and $detectedEtlBase -and -not $UProfSessionDir -and -not $etwHasEmbeddedBase) {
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
Write-Host "[larp-bolt] Budget   : $HotBudgetMb MiB (clamped 1..=16 MiB, 2 MiB-aligned .texthot)"
Write-Host "[larp-bolt] Profiles : $($resolvedProfiles.Count)"
Write-Host "[larp-bolt] Security : Read-only OS policy (NEVER mutates SeLockMemoryPrivilege or kernel settings)"

if (-not $PSCmdlet.ShouldProcess($outFull, "Emit $TargetMode 2 MiB-aligned .texthot PE via larp-bolt")) {
    Write-Host ("[larp-bolt] [WhatIf] Command: `"{0}`" {1}" -f $BoltExe, ($argsList -join ' '))
    if (-not $isHostMode -and $CopyToCacheDir) {
        Write-Host "[larp-bolt] [WhatIf] Would copy emitted guest PE into '$CopyToCacheDir\images\larp-bolt-<hash16>.exe'"
    }
    if ($MetadataJsonPath) {
        Write-Host "[larp-bolt] [WhatIf] Would write metadata JSON -> $MetadataJsonPath"
    }
    return
}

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
$movedCount = 0
$edgesUsed = 0
$hotSummary = ''
$texthotVaHex = ''
$texthotAligned2Mb = $false
$verifyOk = $false
foreach ($line in $outputLines) {
    $s = [string]$line
    if ($s -match '^source hash\s+([0-9a-fA-F]{64})') {
        $sourceHash = $Matches[1]
    } elseif ($s -match '^moved funcs\s+(.+)$') {
        $movedSummary = $Matches[1].Trim()
        if ($movedSummary -match '^(\d+)') {
            $movedCount = [int]$Matches[1]
        }
    } elseif ($s -match '^profile seeds\s+.*\((\d+)\s+LBR edges used') {
        $edgesUsed = [int]$Matches[1]
    } elseif ($s -match '^\.texthot VA\s+(.+)$') {
        $hotSummary = $Matches[1].Trim()
        if ($hotSummary -match '^(0x[0-9a-fA-F]+)') {
            $texthotVaHex = $Matches[1]
            $vaNum = Parse-HexUInt64 $texthotVaHex
            if ($null -ne $vaNum -and (($vaNum % [uint64]0x200000) -eq 0)) {
                $texthotAligned2Mb = $true
            }
        }
    } elseif ($s -match '^verify\s+OK\b') {
        $verifyOk = $true
    }
}

if ($texthotVaHex -and -not $texthotAligned2Mb) {
    throw "larp-bolt .texthot VA '$texthotVaHex' is NOT 2 MiB-aligned (0x200000)!"
}
if (-not $NoVerify -and -not $verifyOk) {
    throw "larp-bolt did not report 'verify OK' for '$outFull'."
}
if ($RequireMoved -and $movedCount -le 0) {
    throw "larp-bolt moved 0 functions for $TargetMode ($outFull) despite -RequireMoved. Check profile ASLR base / target module match."
}

Write-Host "[larp-bolt] Summary  : mode=$TargetMode | budget=${HotBudgetMb}MiB | moved=$movedCount ($movedSummary) | edges=$edgesUsed | texthot=($hotSummary) | 2MiB_aligned=$texthotAligned2Mb | verify=$verifyOk"
Write-Host "[larp-bolt] Note     : .texthot uses HFSort/C3 + ExtTSP layout and is 2 MiB-aligned (0x200000) for in-place VirtualAlloc2/SEC_LARGE_PAGES/MapViewOfFile3 backing when SeLockMemoryPrivilege is already granted (automatic unprivileged VirtualLock fallback; script never mutates OS privileges)."
if ($isHostMode) {
    Write-Host "[larp-bolt] To use   : launch '$outFull' directly (original larp.exe left untouched)"
} else {
    Write-Host "[larp-bolt] To use   : set LARP_BOLT_IMAGE=$outFull"
}

$cacheDst = ''
if (-not $isHostMode -and $CopyToCacheDir -and $sourceHash.Length -ge 16) {
    $imagesDir = Join-Path $CopyToCacheDir 'images'
    New-Item -ItemType Directory -Path $imagesDir -Force | Out-Null
    $cacheDst = Join-Path $imagesDir ("larp-bolt-{0}.exe" -f $sourceHash.Substring(0, 16))
    Copy-Item -LiteralPath $outFull -Destination $cacheDst -Force
    Write-Host "[larp-bolt] Copied   : $cacheDst (auto-discovered by larp.exe)"
}

if ($MetadataJsonPath) {
    $metaParent = Split-Path -Parent $MetadataJsonPath
    if ($metaParent -and -not (Test-Path -LiteralPath $metaParent -PathType Container)) {
        New-Item -ItemType Directory -Path $metaParent -Force | Out-Null
    }
    $metaObj = [ordered]@{
        target_mode        = $TargetMode
        target_module      = $TargetModule
        source             = $Source
        hot_budget_mb      = $HotBudgetMb
        input_exe          = $inFull
        output_exe         = $outFull
        cache_copy         = $cacheDst
        source_hash        = $sourceHash
        moved_funcs        = $movedCount
        moved_summary      = $movedSummary
        call_edges_used    = $edgesUsed
        texthot_va         = $texthotVaHex
        texthot_summary    = $hotSummary
        texthot_aligned_2mb = $texthotAligned2Mb
        verified           = $verifyOk
        profile_inputs     = @($resolvedProfiles)
        generated_utc      = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
    $metaObj | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $MetadataJsonPath -Encoding UTF8
    Write-Host "[larp-bolt] Metadata : $MetadataJsonPath"
}
