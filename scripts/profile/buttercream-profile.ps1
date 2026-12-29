<#
.SYNOPSIS
    Automated profile-first diagnostic harness for ButterCream (Dev + Tester Portable).
    Works in BOTH a development repo (`target\<profile>\`) and a packaged tester zip (`bin\`).
    Auto-discovers installed CPU/GPU profilers (Nsight Systems, Windows ETW/WPR/xperf,
    Tracy, Built-in CardTimes, Microsoft PIX, AMD RDTS/RGP/RMV/RRA/uProf, RenderDoc),
    captures traces, sanitizes usernames, zips tester bundles, and generates an
    agent-ready `profile_summary.md` when Python is available.

.EXAMPLE
    # Tester one-click trace (zero installs; run as Admin to also capture Windows ETW .etl)
    .\scripts\profile\buttercream-profile.ps1 -Tool tester -Mode 1440p

    # Dev: show all installed vs missing profilers on this PC
    .\scripts\profile\buttercream-profile.ps1 -Tool inventory

    # Dev: auto-pick best profiler for Release MaxFPS (CPU bottleneck)
    .\scripts\profile\buttercream-profile.ps1 -Tool auto -Mode maxfps -Label cpu-check

    # Dev: built-in GPU pass ranking + lock attribution (non-elevated, all GPUs)
    .\scripts\profile\buttercream-profile.ps1 -Tool cardtimes -Mode 1440p -DurationSeconds 30 -Label gpu-1440p

    # Dev (Admin): injection-free NVIDIA Nsight Systems (CPU stacks + WDDM VRAM + GPU metrics)
    .\scripts\profile\buttercream-profile.ps1 -Tool nsys -Mode maxfps -DelaySeconds 55 -DurationSeconds 20 -Label maxfps-nsys

    # Dev (Admin): Windows ETW CPU+GPU sampling (all GPUs)
    .\scripts\profile\buttercream-profile.ps1 -Tool etw -Mode maxfps -DurationSeconds 20 -Label cpu-etw
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "inventory", "tester", "f11", "nsys", "etw", "cardtimes", "tracy", "pix", "presentmon", "uprof", "ngfx", "renderdoc", "rgp")]
    [string]$Tool = "inventory",
    [ValidateSet("maxfps", "ultrahighfps", "infgpu", "1440p", "default")]
    [string]$Mode = "maxfps",
    [ValidateSet("release", "diag", "tracy", "tracy-fast", "fast-rel", "diag-fast")]
    [string]$Profile = "release",
    [string]$Label = "profile",
    [string]$Tour = "",
    [int]$DelaySeconds = 55,
    [int]$DurationSeconds = 20,
    [int]$HitchMs = 40,
    [ValidateSet("timing", "gpu", "xray", "pixtool-gpu")]
    [string]$PixCapture = "timing",
    [int]$XrayFrame = 0,
    [switch]$PixUseTool,
    [ValidateSet("assess", "assess_ext", "tbp", "hotspots", "pipeline_util", "inst_access", "data_access", "cpi", "branch")]
    [string]$UProfConfig = "assess",
    [int]$UProfCutoff = 100,
    [ValidateSet("CPU+GPU", "CPU", "CPU+GPU+Disk", "Light")]
    [string]$EtwProfile = "CPU+GPU",
    [switch]$NgfxUi,
    [switch]$NgfxHotkey,
    [int]$CaptureAfterFrames = 90,
    [switch]$TracyFine,
    [switch]$WddmMemTrace,
    [switch]$ResolveSymbols,
    [switch]$NoResolveSymbols,
    [switch]$SkipZip,
    [switch]$Build,
    [switch]$DryRun,
    [string]$GameDir = "",
    [string]$OutRoot = "",
    [hashtable]$ExtraEnv = @{}
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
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
$analyzerPy = Join-Path $PSScriptRoot "analyze_profile.py"
$pythonExe = Get-Command "python" -ErrorAction SilentlyContinue
if (-not $pythonExe) { $pythonExe = Get-Command "py" -ErrorAction SilentlyContinue }

function Test-IsAdmin {
    try {
        $id = [Security.Principal.WindowsIdentity]::GetCurrent()
        $p = New-Object Security.Principal.WindowsPrincipal($id)
        return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    } catch {
        return $false
    }
}

function Find-Exe {
    param(
        [string]$Name,
        [string[]]$GlobPaths = @(),
        [switch]$PreferPathsFirst
    )
    if ($PreferPathsFirst) {
        foreach ($g in $GlobPaths) {
            $hits = Get-Item -Path $g -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
            if ($hits) { return $hits[0].FullName }
        }
    }
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    if (-not $PreferPathsFirst) {
        foreach ($g in $GlobPaths) {
            $hits = Get-Item -Path $g -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
            if ($hits) { return $hits[0].FullName }
        }
    }
    return $null
}

function Resolve-GameExe {
    param([string]$RequestedDir, [string]$RootDir, [switch]$AllowMissing)
    $candidates = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($RequestedDir)) {
        $candidates.Add($RequestedDir.Trim().Trim('"').TrimEnd('\', '/'))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LARP_GAME_DIR)) {
        $candidates.Add($env:LARP_GAME_DIR.Trim().Trim('"').TrimEnd('\', '/'))
    }
    $gameDirTxt = Join-Path $RootDir "bin\game-dir.txt"
    if (Test-Path -LiteralPath $gameDirTxt) {
        $saved = (Get-Content -LiteralPath $gameDirTxt -TotalCount 1 -ErrorAction SilentlyContinue)
        if (-not [string]::IsNullOrWhiteSpace($saved)) {
            $candidates.Add($saved.Trim().Trim('"').TrimEnd('\', '/'))
        }
    }
    $candidates.Add($RootDir)
    $candidates.Add((Join-Path $RootDir "game"))

    foreach ($dir in $candidates) {
        if (-not $dir) { continue }
        $exe = Join-Path $dir "game_scarlett_master.exe"
        if (Test-Path -LiteralPath $exe -PathType Leaf) {
            return $exe
        }
    }

    if ($AllowMissing) {
        return "<game_scarlett_master.exe>"
    }

    # Interactive prompt for tester PCs where game-dir.txt isn't configured yet
    while ($true) {
        $entered = Read-Host "Enter path to folder containing game_scarlett_master.exe"
        if ([string]::IsNullOrWhiteSpace($entered)) {
            throw "No game folder provided."
        }
        $clean = $entered.Trim().Trim('"').TrimEnd('\', '/')
        $exe = Join-Path $clean "game_scarlett_master.exe"
        if (Test-Path -LiteralPath $exe -PathType Leaf) {
            if (Test-Path -LiteralPath (Join-Path $RootDir "bin") -PathType Container) {
                try {
                    [System.IO.File]::WriteAllText($gameDirTxt, $clean, (New-Object System.Text.UTF8Encoding($false)))
                } catch {}
            }
            return $exe
        }
        Write-Host "Could not find game_scarlett_master.exe in: $clean" -ForegroundColor Yellow
    }
}

function Resolve-BinaryDir {
    param([string]$RootDir, [string]$RequestedProfile)
    $devBin = Join-Path $RootDir "target\$RequestedProfile"
    if (Test-Path -LiteralPath (Join-Path $devBin "larp.exe") -PathType Leaf) {
        return $devBin
    }
    $pkgBin = Join-Path $RootDir "bin"
    if (Test-Path -LiteralPath (Join-Path $pkgBin "larp.exe") -PathType Leaf) {
        return $pkgBin
    }
    $fallbackRelease = Join-Path $RootDir "target\release"
    if ($RequestedProfile -eq "release" -and (Test-Path -LiteralPath (Join-Path $fallbackRelease "larp.exe") -PathType Leaf)) {
        return $fallbackRelease
    }
    return $null
}

function Resolve-OutRoot {
    param([string]$RequestedOut, [string]$RootDir)
    if (-not [string]::IsNullOrWhiteSpace($RequestedOut)) {
        return $RequestedOut
    }
    # Dev workspace convention vs portable tester folder
    $parentRuns = Join-Path (Split-Path $RootDir -Parent) "runs"
    if ((Test-Path -LiteralPath (Join-Path $RootDir ".git")) -and (Test-Path -LiteralPath $parentRuns -PathType Container)) {
        return (Join-Path $parentRuns "buttercreme-profiles")
    }
    return (Join-Path $RootDir "runs\profiles")
}

function Sanitize-TextFile {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return }
    $user = $env:USERNAME
    if ([string]::IsNullOrWhiteSpace($user)) { return }
    try {
        $text = [System.IO.File]::ReadAllText($Path)
        $escaped = [regex]::Escape($user)
        $clean = [regex]::Replace($text, "(?i)(\\Users\\)$escaped(\\|$)", '$1<USER>$2')
        $clean = [regex]::Replace($clean, "(?i)(/Users/)$escaped(/|$)", '$1<USER>$2')
        if ($clean -ne $text) {
            [System.IO.File]::WriteAllText($Path, $clean, (New-Object System.Text.UTF8Encoding($false)))
        }
    } catch {}
}

function Write-SystemInfo {
    param([string]$DestPath, $Inv, [string]$RootDir, [string]$ModeName, [string]$ToolName, [string]$BinPath)
    $os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
    $cpu = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
    $ramGb = if ($os) { [Math]::Round($os.TotalVisibleMemorySize / 1MB, 1) } else { 0 }
    $buildInfo = "unknown"
    $buildTxt = Join-Path $RootDir "BUILD.txt"
    if (Test-Path -LiteralPath $buildTxt) {
        $buildInfo = (Get-Content -LiteralPath $buildTxt -Raw).Trim()
    } elseif (Test-Path -LiteralPath (Join-Path $RootDir ".git")) {
        try {
            $rev = & git -C $RootDir rev-parse --short HEAD 2>$null
            if ($rev) { $buildInfo = "git:$($rev.Trim())" }
        } catch {}
    }

    $lines = @(
        "=== ButterCream Performance Trace System Info ===",
        ("Timestamp        : {0}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss zzz")),
        ("Build            : {0}" -f ($buildInfo -replace "`r?`n", " | ")),
        ("Tool / Mode      : {0} / {1}" -f $ToolName, $ModeName),
        ("Binary           : {0}" -f (Split-Path $BinPath -Leaf)),
        ("Elevated (Admin) : {0}" -f $Inv.IsAdmin),
        ("OS               : {0} (Build {1})" -f $os.Caption, $os.BuildNumber),
        ("CPU              : {0} ({1} cores / {2} threads)" -f $cpu.Name, $cpu.NumberOfCores, $cpu.NumberOfLogicalProcessors),
        ("System RAM       : {0} GB" -f $ramGb),
        ("GPU Vendor       : {0}" -f $Inv.GpuVendor)
    )
    foreach ($g in $Inv.Gpus) {
        $lines += ("GPU              : {0} (Driver {1})" -f $g.Name, $g.Driver)
    }
    [System.IO.File]::WriteAllText($DestPath, ($lines -join "`r`n") + "`r`n", (New-Object System.Text.UTF8Encoding($false)))
}

function Get-ToolInventory {
    $gpus = @()
    try {
        $gpus = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object {
            [pscustomobject]@{
                Name   = $_.Name
                Vendor = $_.AdapterCompatibility
                Driver = $_.DriverVersion
            }
        }
    } catch {}

    $gpuVendor = "Unknown"
    foreach ($g in $gpus) {
        if ($g.Name -match "NVIDIA") { $gpuVendor = "NVIDIA"; break }
        if ($g.Name -match "AMD|Radeon") { $gpuVendor = "AMD"; break }
        if ($g.Name -match "Intel") { $gpuVendor = "Intel" }
    }

    $tracyRoots = @()
    if ($env:LARP_TRACY_DIR) { $tracyRoots += $env:LARP_TRACY_DIR }
    $tracyRoots += @(
        (Join-Path $repoRoot "bin"),
        "C:\Tools\Tracy*",
        "C:\Program Files\Tracy*",
        "$workspaceRoot\tools\tracy*",
        "$env:USERPROFILE\Downloads\tracy*"
    )

    $pixGlobs = @(
        "C:\Program Files\Microsoft PIX\*\pixtool.exe",
        "$env:LOCALAPPDATA\Programs\Microsoft PIX\*\pixtool.exe",
        "$workspaceRoot\tools\pix*\pixtool.exe"
    )
    if ($env:LARP_PIX_DIR) { $pixGlobs = @((Join-Path $env:LARP_PIX_DIR "pixtool.exe")) + $pixGlobs }

    $tools = [ordered]@{
        nsys       = Find-Exe "nsys.exe" @(
            "C:\Program Files\NVIDIA Corporation\Nsight Systems *\target-windows-x64\nsys.exe",
            "C:\Program Files\NVIDIA Corporation\Nsight Compute *\host\target-windows-x64\nsys.exe"
        )
        ncu        = Find-Exe "ncu.exe" @(
            "C:\Program Files\NVIDIA Corporation\Nsight Compute *\target\windows-desktop-*\ncu.exe"
        )
        ngfx       = Find-Exe "ngfx.exe" @(
            "C:\Program Files\NVIDIA Corporation\Nsight Graphics *\host\windows-desktop-nomad-x64\ngfx.exe",
            "C:\Program Files\NVIDIA Corporation\Nsight Graphics *\host\windows-desktop-nomad-x64\nv-nsight-gfx.exe"
        )
        ngfx_ui    = Find-Exe "ngfx-ui.exe" @(
            "C:\Program Files\NVIDIA Corporation\Nsight Graphics *\host\windows-desktop-nomad-x64\ngfx-ui.exe"
        )
        wpr        = Find-Exe "wpr.exe" @(
            "C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\wpr.exe",
            "C:\Windows\System32\wpr.exe"
        ) -PreferPathsFirst
        xperf      = Find-Exe "xperf.exe" @(
            "C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\xperf.exe",
            "C:\Program Files (x86)\Windows Kits\8.1\Windows Performance Toolkit\xperf.exe"
        ) -PreferPathsFirst
        wpa        = Find-Exe "wpa.exe" @(
            "C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\wpa.exe",
            "C:\Program Files (x86)\Windows Kits\8.1\Windows Performance Toolkit\wpa.exe"
        ) -PreferPathsFirst
        wpaexport  = Find-Exe "wpaexporter.exe" @(
            "C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\wpaexporter.exe"
        ) -PreferPathsFirst
        gpuview    = Find-Exe "GPUView.exe" @(
            "C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\gpuview\GPUView.exe",
            "C:\Program Files (x86)\Windows Kits\8.1\Windows Performance Toolkit\gpuview\GPUView.exe"
        ) -PreferPathsFirst
        perfview   = Find-Exe "PerfView.exe" @(
            "$workspaceRoot\tools\perfview*\PerfView.exe",
            "C:\Tools\PerfView*\PerfView.exe"
        ) -PreferPathsFirst
        presentmon = Find-Exe "PresentMon.exe" @(
            "$workspaceRoot\tools\presentmon*\PresentMon*.exe",
            "C:\Program Files\Intel\PresentMon*\PresentMon*.exe",
            "C:\Tools\PresentMon*\PresentMon*.exe"
        ) -PreferPathsFirst
        pixtool        = Find-Exe "pixtool.exe" $pixGlobs
        pix_gpu_dll    = Find-Exe "WinPixGpuCapturer.dll" @("$env:ProgramFiles\Microsoft PIX\*\WinPixGpuCapturer.dll") -PreferPathsFirst
        pix_timing_dll = Find-Exe "WinPixTimingCapturer.dll" @("$env:ProgramFiles\Microsoft PIX\*\WinPixTimingCapturer.dll") -PreferPathsFirst
        tracy_cap  = Find-Exe "tracy-capture.exe" ($tracyRoots | ForEach-Object { Join-Path $_ "tracy-capture.exe" })
        tracy_gui  = Find-Exe "tracy-profiler.exe" ($tracyRoots | ForEach-Object { Join-Path $_ "tracy-profiler.exe" })
        tracy_csv  = Find-Exe "tracy-csvexport.exe" ($tracyRoots | ForEach-Object { Join-Path $_ "tracy-csvexport.exe" })
        rgp        = Find-Exe "RadeonGPUProfiler.exe" @(
            "C:\Program Files\AMD\*\RadeonGPUProfiler.exe",
            "C:\Tools\RGP*\RadeonGPUProfiler.exe",
            "C:\Tools\RadeonDeveloperToolSuite*\RadeonGPUProfiler.exe"
        )
        rds_cli    = Find-Exe "RadeonDeveloperServiceCLI.exe" @(
            "C:\Program Files\AMD\*\RadeonDeveloperServiceCLI.exe",
            "C:\Tools\RGP*\RadeonDeveloperServiceCLI.exe",
            "C:\Tools\RadeonDeveloperToolSuite*\RadeonDeveloperServiceCLI.exe"
        )
        rmv        = Find-Exe "RadeonMemoryVisualizer.exe" @(
            "C:\Program Files\AMD\*\RadeonMemoryVisualizer.exe",
            "C:\Tools\RadeonDeveloperToolSuite*\RadeonMemoryVisualizer.exe"
        )
        rra        = Find-Exe "RadeonRaytracingAnalyzer.exe" @(
            "C:\Program Files\AMD\*\RadeonRaytracingAnalyzer.exe",
            "C:\Tools\RadeonDeveloperToolSuite*\RadeonRaytracingAnalyzer.exe"
        )
        rga        = Find-Exe "rga.exe" @(
            "C:\Program Files\AMD\*\rga.exe",
            "C:\Tools\RadeonDeveloperToolSuite*\rga.exe"
        )
        uprof      = Find-Exe "AMDuProfCLI.exe" @(
            "C:\Program Files\AMD\AMDuProf*\bin\AMDuProfCLI.exe",
            "$workspaceRoot\tools\amduprof*\bin\AMDuProfCLI.exe"
        )
        renderdoc  = Find-Exe "renderdoccmd.exe" @(
            "$workspaceRoot\tools\renderdoc*\renderdoccmd.exe",
            "C:\Program Files\RenderDoc\renderdoccmd.exe"
        ) -PreferPathsFirst
        nvidia_smi = Find-Exe "nvidia-smi.exe"
    }

    return [pscustomobject]@{
        IsAdmin   = (Test-IsAdmin)
        GpuVendor = $gpuVendor
        Gpus      = $gpus
        Tools     = $tools
    }
}

$inv = Get-ToolInventory

if ($Tool -eq "inventory") {
    Write-Host "=== ButterCream Profiling Tool Inventory ==="
    Write-Host ("  Elevated (Admin) : {0}" -f $inv.IsAdmin)
    Write-Host ("  GPU Vendor       : {0}" -f $inv.GpuVendor)
    foreach ($g in $inv.Gpus) {
        Write-Host ("  GPU              : {0} (Driver {1})" -f $g.Name, $g.Driver)
    }
    Write-Host ("  Python           : {0}" -f $(if ($pythonExe) { $pythonExe.Source } else { "not installed (optional on tester PCs)" }))
    Write-Host ""
    Write-Host "  Tool         Status     Path / Note"
    Write-Host "  -----------  ---------  ------------------------------------------------------"
    foreach ($k in $inv.Tools.Keys) {
        $v = $inv.Tools[$k]
        if ($v) {
            Write-Host ("  {0,-11}  INSTALLED  {1}" -f $k, $v)
        } else {
            Write-Host ("  {0,-11}  missing    -" -f $k)
        }
    }
    Write-Host ""
    Write-Host "  Binaries:"
    foreach ($rel in @("target\fast-rel\larp.exe", "target\diag-fast\larp.exe", "target\release\larp.exe", "target\diag\larp.exe", "target\tracy\larp.exe", "bin\larp.exe")) {
        $p = Join-Path $repoRoot $rel
        if (Test-Path -LiteralPath $p) {
            Write-Host ("    {0,-24} : READY" -f $rel)
        } elseif ($rel -ne "bin\larp.exe") {
            Write-Host ("    {0,-24} : not built" -f $rel)
        }
    }
    if (-not $inv.Tools.pixtool -or -not $inv.Tools.uprof -or (-not $inv.Tools.ngfx -and $inv.GpuVendor -eq "NVIDIA")) {
        Write-Host ""
        Write-Host "  INSTALLER HELPER: Run $workspaceRoot\tools\Install-Profiling-Tools-Admin.cmd (as Admin)"
        Write-Host "                    to finish installing Microsoft PIX, AMD uProf (Zen 4 PMCs), and NVIDIA Nsight Graphics."
    }
    if (-not $inv.IsAdmin) {
        Write-Host ""
        Write-Host "  NOTE: Non-elevated shell. Tester mode (CardTimes/hitch), Tracy, RenderDoc, PIX, and CardTimes work without Admin."
        Write-Host "        Run from an Administrator shell to unlock Windows ETW (wpr/xperf/GPUView), PresentMon live, AMD uProf PMCs, and injection-free nsys."
    }
    exit 0
}

# Resolve -Tool auto
$selectedTool = $Tool
if ($selectedTool -eq "auto") {
    if ($Mode -eq "1440p") {
        if ($inv.IsAdmin -and $inv.GpuVendor -eq "NVIDIA" -and $inv.Tools.nsys) {
            $selectedTool = "nsys"
        } elseif ($inv.GpuVendor -eq "AMD" -and $inv.Tools.rds_cli) {
            $selectedTool = "rgp"
        } else {
            $selectedTool = "cardtimes"
        }
    } else {
        if ($inv.IsAdmin -and $inv.GpuVendor -eq "NVIDIA" -and $inv.Tools.nsys) {
            $selectedTool = "nsys"
        } elseif ($inv.IsAdmin -and $inv.Tools.wpr) {
            $selectedTool = "etw"
        } elseif ($inv.Tools.tracy_cap -and (Test-Path (Join-Path $repoRoot "target\tracy\larp.exe"))) {
            $selectedTool = "tracy"
        } else {
            $selectedTool = "cardtimes"
            Write-Host "[buttercream-profile] TIP: Run from an Administrator shell to unlock Release CPU call-stack + WDDM tracing (nsys/etw), or install Tracy 0.14.1 for non-elevated Release CPU+GPU zones."
        }
    }
    Write-Host "[buttercream-profile] Auto-selected tool: $selectedTool (vendor=$($inv.GpuVendor), admin=$($inv.IsAdmin), mode=$Mode)"
}

# Pick build profile matching tool (gracefully falls back to bin\larp.exe in packaged tester zips)
$effectiveProfile = $Profile
if ($selectedTool -eq "cardtimes") {
    $effectiveProfile = if ($Profile -eq "diag-fast") { "diag-fast" } else { "diag" }
}
elseif ($selectedTool -eq "tracy") {
    $effectiveProfile = if ($Profile -eq "tracy-fast") { "tracy-fast" } else { "tracy" }
}
elseif ($selectedTool -eq "tester") { $effectiveProfile = "release" }

$binDir = Resolve-BinaryDir -RootDir $repoRoot -RequestedProfile $effectiveProfile
if (-not $binDir -and $selectedTool -eq "cardtimes" -and $effectiveProfile -eq "diag") {
    $binDir = Resolve-BinaryDir -RootDir $repoRoot -RequestedProfile "diag-fast"
}
if (-not $binDir -and $selectedTool -eq "cardtimes") {
    # Packaged zips ship release bin\larp.exe which STILL supports LARP_CARD_TIMES=1!
    $binDir = Resolve-BinaryDir -RootDir $repoRoot -RequestedProfile "release"
}
if (-not $binDir -and -not $DryRun) {
    $hint = switch ($effectiveProfile) {
        "diag"      { "cargo build --profile diag -p larp --features diagnostics" }
        "diag-fast" { "cargo build --profile diag-fast -p larp --features diagnostics" }
        "fast-rel"  { "cargo build --profile fast-rel -p larp" }
        "tracy"      { "cargo build --profile tracy -p larp --features tracy" }
        "tracy-fast" { "cargo build --profile tracy-fast -p larp --features tracy" }
        default     { "cargo build --release -p larp" }
    }
    throw "Missing larp.exe in target\$effectiveProfile\ or bin\. Build first: $hint"
}
if (-not $binDir -and $DryRun) {
    $binDir = Join-Path $repoRoot "target\$effectiveProfile"
}
if (-not $DryRun -and $effectiveProfile -in @("fast-rel", "diag-fast", "tracy-fast")) {
    $seedSrc = Join-Path $repoRoot "target\release"
    if (Test-Path -LiteralPath $seedSrc -PathType Container) {
        foreach ($sub in @("D3D12", "fsr", "viper")) {
            $srcSub = Join-Path $seedSrc $sub
            $dstSub = Join-Path $binDir $sub
            if ((Test-Path -LiteralPath $srcSub -PathType Container) -and -not (Test-Path -LiteralPath $dstSub)) {
                Copy-Item -LiteralPath $srcSub -Destination $dstSub -Recurse -Force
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
}
$exePath = Join-Path $binDir "larp.exe"
# V2-Bug #012: Check whether target\<profile>\larp.exe is older than Rust source files
# (so -Tool tracy / cardtimes never silently profiles a stale binary).
if (-not $DryRun -and (Test-Path -LiteralPath (Join-Path $repoRoot "Cargo.toml")) -and ($binDir -like "*\target\*")) {
    $binTime = (Get-Item -LiteralPath $exePath).LastWriteTimeUtc
    $newestSrc = Get-ChildItem -Path @(
        (Join-Path $repoRoot "crates"),
        (Join-Path $repoRoot "apps")
    ) -Recurse -Include "*.rs","Cargo.toml" -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTimeUtc -Descending |
        Select-Object -First 1
    if ($newestSrc -and $newestSrc.LastWriteTimeUtc -gt $binTime) {
        $buildCmd = switch ($effectiveProfile) {
            "diag"      { @("build", "--profile", "diag", "-p", "larp", "--features", "diagnostics") }
            "diag-fast" { @("build", "--profile", "diag-fast", "-p", "larp", "--features", "diagnostics") }
            "fast-rel"  { @("build", "--profile", "fast-rel", "-p", "larp") }
            "tracy"      { @("build", "--profile", "tracy", "-p", "larp", "--features", "tracy") }
            "tracy-fast" { @("build", "--profile", "tracy-fast", "-p", "larp", "--features", "tracy") }
            default     { @("build", "--release", "-p", "larp") }
        }
        if ($Build) {
            Write-Host ("[buttercream-profile] Source newer than {0} ({1}); rebuilding via cargo {2}..." -f $exePath, $newestSrc.Name, ($buildCmd -join " ")) -ForegroundColor Cyan
            Push-Location -LiteralPath $repoRoot
            try {
                & cargo @buildCmd
                if ($LASTEXITCODE -ne 0) { throw "cargo $($buildCmd -join ' ') failed with exit $LASTEXITCODE" }
            } finally {
                Pop-Location
            }
        } else {
            Write-Warning ("[buttercream-profile] STALE BINARY: {0} is older than {1} (pass -Build to auto-rebuild via: cargo {2})" -f $exePath, $newestSrc.FullName, ($buildCmd -join " "))
        }
    }
}
$gameExe = Resolve-GameExe -RequestedDir $GameDir -RootDir $repoRoot -AllowMissing:$DryRun
$resolvedOutRoot = Resolve-OutRoot -RequestedOut $OutRoot -RootDir $repoRoot

$ts = Get-Date -Format "yyyyMMdd-HHmmss"
$safeLabel = ($Label -replace '[^a-zA-Z0-9._-]', '_')
$runDir = Join-Path $resolvedOutRoot ("{0}-{1}-{2}-{3}" -f $ts, $selectedTool, $Mode, $safeLabel)
if (-not $DryRun) {
    New-Item -ItemType Directory -Path $runDir -Force | Out-Null
}

$stdoutLog = Join-Path $runDir "stdout.log"
$stderrLog = Join-Path $runDir "stderr.log"
$padFile = Join-Path $runDir "pad_commands.txt"
$frameCsv = Join-Path $runDir "frame_times.csv"
$gpuCsv = Join-Path $runDir "gpu_samples.csv"
$sysInfoTxt = Join-Path $runDir "system_info.txt"
$summaryMd = Join-Path $runDir "profile_summary.md"

if (-not $DryRun) {
    Write-SystemInfo -DestPath $sysInfoTxt -Inv $inv -RootDir $repoRoot -ModeName $Mode -ToolName $selectedTool -BinPath $exePath

    if ($selectedTool -ne "tester") {
        "" | Set-Content -LiteralPath $padFile -Encoding ASCII
    }
}

function Append-Pad([string]$Line) {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    for ($retry = 0; $retry -lt 5; $retry++) {
        try {
            $fs = [System.IO.File]::Open($padFile, [System.IO.FileMode]::Append, [System.IO.FileAccess]::Write, [System.IO.FileShare]::ReadWrite)
            $sw = New-Object System.IO.StreamWriter($fs, $utf8)
            $sw.WriteLine($Line)
            $sw.Flush()
            $sw.Dispose()
            $fs.Dispose()
            return
        } catch {
            Start-Sleep -Milliseconds 10
        }
    }
}

$dlssPath = if (Test-Path -LiteralPath (Join-Path $binDir "dlss") -PathType Container) {
    Join-Path $binDir "dlss"
} else {
    $binDir
}

# Build child env
$phasesJson = Join-Path $runDir "phases.json"
$tourMode = -not [string]::IsNullOrWhiteSpace($Tour)
$tourPath = ""
if ($tourMode) {
    if (Test-Path -LiteralPath $Tour) {
        $tourPath = (Resolve-Path -LiteralPath $Tour).Path
    } else {
        $named = if ($Tour.EndsWith(".txt")) { $Tour } else { "$Tour.txt" }
        $cand = Join-Path $repoRoot "scripts\bench\tours\$named"
        if (-not (Test-Path -LiteralPath $cand)) { throw "Missing tour file: $Tour (checked $cand)" }
        $tourPath = (Resolve-Path -LiteralPath $cand).Path
    }
}

$envMap = @{
    "LARP_SHADER_REPLACE"   = (Join-Path $binDir "shader-replace")
    "LARP_FSR_PATH"         = (Join-Path $binDir "fsr")
    "LARP_DLSS_PATH"        = $dlssPath
    "LARP_FRAME_TIMES_FILE" = $frameCsv
    "LARP_HITCH_MS"         = "$HitchMs"
    "LARP_PERF_OVERLAY"     = "1"
    "LARP_SAFE_MODE"        = "0"
    # Wait for post-HOLD BG_GFX/BG_COMPUTE PSO compiles to drain before tour measurement starts
    # (override via -ExtraEnv @{ LARP_BENCH_WAIT_BG_PSO = "0" } if testing cold mid-compile overlap).
    "LARP_BENCH_WAIT_BG_PSO" = "1"
}
if ($selectedTool -ne "tester") {
    $envMap["LARP_PAD_FILE"] = $padFile
    # Prevent auto-armed 5-start DRED breadcrumbs/page-faults from a prior TDR/RenderDoc timeout
    # silently skewing dev profiler traces (tester mode preserves auto-DRED; override via -ExtraEnv).
    $envMap["LARP_D3D12_DRED"] = "0"
}
# Portable CNF package data/cache folders when present outside a git repo;
# otherwise unify LARP_CACHE_DIR to %LOCALAPPDATA%\larp\cache (matching larp.exe & buttercream-bench.ps1)
# unless the caller already set LARP_CACHE_DIR (or overrides it via -ExtraEnv below).
$inGitRepo = Test-Path -LiteralPath (Join-Path $repoRoot ".git")
if (-not $inGitRepo -and (Test-Path -LiteralPath (Join-Path $repoRoot "data") -PathType Container)) {
    if ([string]::IsNullOrWhiteSpace($env:LARP_DATA_DIR)) { $envMap["LARP_DATA_DIR"] = (Join-Path $repoRoot "data") }
    if ([string]::IsNullOrWhiteSpace($env:LARP_CACHE_DIR) -and (Test-Path -LiteralPath (Join-Path $repoRoot "cache") -PathType Container)) {
        $envMap["LARP_CACHE_DIR"] = (Join-Path $repoRoot "cache")
    }
}
if (-not $envMap.ContainsKey("LARP_CACHE_DIR") -and [string]::IsNullOrWhiteSpace($env:LARP_CACHE_DIR) -and -not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
    $envMap["LARP_CACHE_DIR"] = (Join-Path $env:LOCALAPPDATA "larp\cache")
}
if ($Mode -eq "maxfps") {
    $envMap["LARP_RESOLUTION"] = "1280x720"
    $envMap["LARP_FRAME_RATE"] = "144"
    $envMap["LARP_UPSCALER"] = "dlss"
    $envMap["LARP_UPSCALER_SCALE"] = "0.333"
    $envMap["LARP_REFLEX"] = "off"
} elseif ($Mode -eq "infgpu") {
    # Synthetic Infinite-GPU / RTX 5090 Simulator v2 (NullExec v2, TEST-ONLY):
    # Runs the EXACT same Series S / 1280x720 / full-RT workload and draw counts as
    # `maxfps` (NO `LARP_ULTRA_HIGH_FPS_TEST=1` or `LARP_RAY_TRACING=reduced` confounding!)
    # while short-circuiting all 15 GPU queues via CPU-side fence completion and routing
    # ReBAR GPU_UPLOAD to system-RAM WB heaps so GPU time drops to 0.00 ms with zero
    # 210 MHz P8 PCIe Gen 1.1 distortion.
    $envMap["LARP_INFINITE_GPU_SIM"] = if ($env:LARP_INFINITE_GPU_SIM) { $env:LARP_INFINITE_GPU_SIM } else { "null_exec" }
    $envMap["LARP_RESOLUTION"] = "1280x720"
    $envMap["LARP_FRAME_RATE"] = "1000"
    $envMap["LARP_UPSCALER"] = "off"
    $envMap["LARP_REFLEX"] = "off"
} elseif ($Mode -eq "ultrahighfps") {
    # TEST-ONLY CPU-ceiling mode: reduced RT (RTGI + RT reflections + BVH/TLAS/BLAS active) + ultra-low DLSS scale.
    $envMap["LARP_ULTRA_HIGH_FPS_TEST"] = "1"
    $envMap["LARP_RESOLUTION"] = "1280x720"
    $envMap["LARP_FRAME_RATE"] = "1000"
    $envMap["LARP_UPSCALER"] = "dlss"
    $envMap["LARP_UPSCALER_SCALE"] = "0.25"
    $envMap["LARP_RAY_TRACING"] = "reduced"
    $envMap["LARP_DISTANT_RT_SHADOWS"] = "0"
    $envMap["LARP_REFLECTION_RESOLUTION"] = "half"
    $envMap["LARP_VRS_DOWNSAMPLE"] = "1"
    $envMap["LARP_REFLEX"] = "off"
} elseif ($Mode -eq "1440p") {
    $envMap["LARP_RESOLUTION"] = "2560x1440"
    $envMap["LARP_FRAME_RATE"] = "144"
    $envMap["LARP_UPSCALER"] = "dlss"
    $envMap["LARP_UPSCALER_SCALE"] = "0.58"
    $envMap["LARP_REFLEX"] = "off"
}
if ($effectiveProfile -in @("diag", "diag-fast") -or $selectedTool -eq "cardtimes") {
    $envMap["LARP_LOG"] = if ($effectiveProfile -in @("diag", "diag-fast")) {
        "info,larp=debug,larp_hle::modules::audio=info,larp_hle::modules::apu=info"
    } else {
        "info"
    }
    $envMap["LARP_CARD_TIMES"] = "1"
    $envMap["LARP_MEM_MAP"] = "0"
} elseif ($selectedTool -eq "tester") {
    # Plain Release build with CardTimes GPU pass sums + hitch diagnostics (no diag build required)
    $envMap["LARP_LOG"] = "info"
    $envMap["LARP_CARD_TIMES"] = "1"
    $envMap["LARP_MEM_MAP"] = "0"
} else {
    $envMap["LARP_LOG"] = "info"
}
if ($effectiveProfile -eq "tracy") {
    # Wait for Tracy on launch only when connecting manually (no tracy-capture.exe).
    # In automated mode we wait for world entry first, then attach tracy-capture in-world
    # so the trace measures pure gameplay rather than boot/menu prewarm.
    if (-not $inv.Tools.tracy_cap) {
        $envMap["LARP_TRACY_WAIT"] = "15"
    }
    if ($TracyFine) { $envMap["LARP_TRACY_FINE"] = "1" }
}
if ($tourMode) {
    $envMap["LARP_BENCH"] = $tourPath
    $envMap["LARP_BENCH_PHASES_OUT"] = $phasesJson
    $envMap["LARP_BENCH_AUTO_EXIT"] = "0"
    $envMap["LARP_SKIP_INTRO"] = "1"
    $envMap["LARP_SKIP_BINK"] = "1"
}
if ($selectedTool -eq "f11" -and $tourMode) {
    $envMap["LARP_BENCH_PROFILE_SCENE"] = "*"
}
$useXrayWpix = ($selectedTool -eq "pix") -and (($PixCapture -eq "xray") -or (($PixCapture -eq "gpu") -and -not $PixUseTool))
$usePixToolGpu = ($selectedTool -eq "pix") -and (($PixCapture -eq "pixtool-gpu") -or (($PixCapture -eq "gpu") -and $PixUseTool))
$effectiveXrayFrame = ""
if ($selectedTool -in @("pix", "ngfx", "renderdoc")) {
    $envMap["LARP_PIX_MARKERS"] = "1"
}
if ($selectedTool -eq "pix") {
    $envMap["LARP_PIX"] = "1"
    if ($useXrayWpix) {
        $envMap["LARP_XRAY_DIR"] = $runDir
        if ($XrayFrame -gt 0) {
            $effectiveXrayFrame = "$XrayFrame"
        } elseif ($ExtraEnv.ContainsKey("LARP_XRAY_FRAME") -and -not [string]::IsNullOrWhiteSpace([string]$ExtraEnv["LARP_XRAY_FRAME"])) {
            $effectiveXrayFrame = ([string]$ExtraEnv["LARP_XRAY_FRAME"]).Trim()
        } elseif (-not [string]::IsNullOrWhiteSpace($env:LARP_XRAY_FRAME)) {
            $effectiveXrayFrame = $env:LARP_XRAY_FRAME.Trim()
        } elseif ($PSBoundParameters.ContainsKey("CaptureAfterFrames") -and $CaptureAfterFrames -gt 0) {
            $effectiveXrayFrame = "$CaptureAfterFrames"
        }
        if ($effectiveXrayFrame) {
            $envMap["LARP_XRAY_FRAME"] = $effectiveXrayFrame
        }
    } elseif ($usePixToolGpu) {
        $envMap["LARP_PIX_CAPTURE_FRAME"] = "$CaptureAfterFrames"
    }
}
if ($selectedTool -eq "renderdoc") {
    # Isolate RenderDoc into its own cache root (unless caller explicitly set
    # LARP_CACHE_DIR via environment or -ExtraEnv) and default LARP_WARM=off so
    # RenderDoc captures never touch or invalidate the main benchmark cache and
    # never hang prewarming thousands of pipelines on the menu. Pipeline blobs
    # also auto-isolate into `-rdoc` (renderdoc.dll detection in blobs.rs).
    if ([string]::IsNullOrWhiteSpace($env:LARP_CACHE_DIR)) {
        $rdocCacheDir = if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
            Join-Path $env:LOCALAPPDATA "larp\cache-renderdoc"
        } else {
            Join-Path $runDir "cache-renderdoc"
        }
        $envMap["LARP_CACHE_DIR"] = $rdocCacheDir
    }
    if ([string]::IsNullOrWhiteSpace($env:LARP_WARM)) {
        $envMap["LARP_WARM"] = "off"
    }
    if ([string]::IsNullOrWhiteSpace($env:LARP_WARM_DRIVER_BLOBS)) {
        $envMap["LARP_WARM_DRIVER_BLOBS"] = "0"
    }
    if ([string]::IsNullOrWhiteSpace($env:LARP_CACHE_PRUNE)) {
        $envMap["LARP_CACHE_PRUNE"] = "0"
    }
    if ($CaptureAfterFrames -gt 0 -and [string]::IsNullOrWhiteSpace($env:LARP_RENDERDOC_CAPTURE_FRAME)) {
        $envMap["LARP_RENDERDOC_CAPTURE_FRAME"] = "$CaptureAfterFrames"
    }
}
foreach ($k in $ExtraEnv.Keys) {
    $envMap[$k] = [string]$ExtraEnv[$k]
}

if ($DryRun) {
    Write-Host "[buttercream-profile] [DRY-RUN] Tool=$selectedTool Profile=$effectiveProfile Mode=$Mode Out=$runDir"
    Write-Host "  Binary     : $exePath (exists=$(Test-Path -LiteralPath $exePath -PathType Leaf))"
    Write-Host "  GameExe    : $gameExe"
    if ($tourMode) { Write-Host "  Tour       : $tourPath" }
    if ($selectedTool -eq "pix") {
        $pixMethod = if ($useXrayWpix) {
            if ($effectiveXrayFrame) { "Release xray CaptureNextFrame (LARP_PIX=1 + LARP_XRAY_FRAME=$effectiveXrayFrame)" } else { "Release xray CaptureNextFrame (LARP_PIX=1 + in-world Ctrl+Alt+F12)" }
        } elseif ($usePixToolGpu) {
            "pixtool.exe launch programmatic-capture (LARP_PIX_CAPTURE_FRAME=$CaptureAfterFrames)"
        } else {
            "pixtool.exe attach take-new-timing-capture (${DurationSeconds}s)"
        }
        Write-Host "  PIX Mode   : $PixCapture -> $pixMethod"
        Write-Host "  PIX DLLs   : gpu=$(if ($inv.Tools.pix_gpu_dll) { $inv.Tools.pix_gpu_dll } else { 'missing' }) | timing=$(if ($inv.Tools.pix_timing_dll) { $inv.Tools.pix_timing_dll } else { 'missing' }) | pixtool=$(if ($inv.Tools.pixtool) { $inv.Tools.pixtool } else { 'missing' })"
    }
    Write-Host "  BG_GFX Wait: LARP_BENCH_WAIT_BG_PSO=$($envMap['LARP_BENCH_WAIT_BG_PSO'])"
    Write-Host "[buttercream-profile] [DRY-RUN] OK (0 processes launched, 0 files written)."
    exit 0
}

$savedEnv = @{}
foreach ($k in $envMap.Keys) {
    $savedEnv[$k] = [System.Environment]::GetEnvironmentVariable($k, "Process")
    [System.Environment]::SetEnvironmentVariable($k, $envMap[$k], "Process")
}

$consoleArgs = @()
if ($Mode -eq "maxfps" -or $Mode -eq "ultrahighfps" -or $Mode -eq "infgpu") { $consoleArgs = @("--console", "series-s") }
elseif ($Mode -eq "1440p") { $consoleArgs = @("--console", "series-x") }

$larpArgList = @("run", ('"{0}"' -f $gameExe), "--execute") + $consoleArgs

function Invoke-Analyzer {
    param([string[]]$ArgList)
    if ($pythonExe -and (Test-Path -LiteralPath $analyzerPy -PathType Leaf)) {
        try {
            & $pythonExe.Source $analyzerPy @ArgList
        } catch {
            Write-Warning "analyze_profile.py skipped: $_"
        }
    }
}

function Start-PadFeederJob {
    param([string]$PadPath, [int]$TotalSeconds, [bool]$MenuOnly = $false)
    return Start-Job -ScriptBlock {
        param($p, $tot, $menuOnly)
        function Add-Line($path, $text) {
            $utf8 = New-Object System.Text.UTF8Encoding($false)
            for ($r = 0; $r -lt 5; $r++) {
                try {
                    $fs = [System.IO.File]::Open($path, [System.IO.FileMode]::Append, [System.IO.FileAccess]::Write, [System.IO.FileShare]::ReadWrite)
                    $sw = New-Object System.IO.StreamWriter($fs, $utf8)
                    $sw.WriteLine($text)
                    $sw.Flush(); $sw.Dispose(); $fs.Dispose()
                    return
                } catch { Start-Sleep -Milliseconds 15 }
            }
        }
        Start-Sleep -Seconds 8
        for ($i = 0; $i -lt 16; $i++) {
            Add-Line $p "A 0.25"
            Start-Sleep -Seconds 3.0
        }
        if ($menuOnly) { return }
        $elapsed = 56
        while ($elapsed -lt ($tot + 30)) {
            Add-Line $p "rx=0.65 2.0"
            Start-Sleep -Seconds 2
            $elapsed += 2
        }
    } -ArgumentList $PadPath, $TotalSeconds, $MenuOnly
}

$script:hostRegex = [regex]'larp_gpu::host:\s+([\d.]+)\s+fps,.*?(\d+)\s+draws/frame;.*?\((\d+)\s+being made\)'
$script:ansiRegex = [regex]'\x1b\[[0-9;]*m'

Add-Type -ErrorAction SilentlyContinue @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class LarpWinShow {
    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowTextW(IntPtr hWnd, StringBuilder lpString, int nMaxCount);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool AttachThreadInput(uint idAttach, uint idAttachTo, bool fAttach);
    [DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);
    private static void ForceForeground(IntPtr hWnd) {
        if (hWnd == IntPtr.Zero) { return; }
        IntPtr fg = GetForegroundWindow();
        uint dummy;
        uint fgTid = fg != IntPtr.Zero ? GetWindowThreadProcessId(fg, out dummy) : 0;
        uint targetTid = GetWindowThreadProcessId(hWnd, out dummy);
        uint curTid = GetCurrentThreadId();
        bool attachedFg = fgTid != 0 && fgTid != curTid && AttachThreadInput(curTid, fgTid, true);
        bool attachedTarget = targetTid != 0 && targetTid != curTid && AttachThreadInput(curTid, targetTid, true);
        try {
            if (!IsWindowVisible(hWnd)) { ShowWindow(hWnd, 1); } // SW_SHOWNORMAL
            BringWindowToTop(hWnd);
            SetForegroundWindow(hWnd);
        } finally {
            if (attachedTarget) { AttachThreadInput(curTid, targetTid, false); }
            if (attachedFg) { AttachThreadInput(curTid, fgTid, false); }
        }
        // Fallback: brief Alt press/release clears Windows foreground-lock timeout when AttachThreadInput is blocked.
        uint afterPid;
        IntPtr afterFg = GetForegroundWindow();
        if (afterFg != hWnd && (afterFg == IntPtr.Zero || (GetWindowThreadProcessId(afterFg, out afterPid) == 0 || afterPid != dummy))) {
            const byte VK_MENU = 0x12;
            const uint KEYEVENTF_KEYUP = 0x0002;
            keybd_event(VK_MENU, 0, 0, UIntPtr.Zero);
            keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, UIntPtr.Zero);
            BringWindowToTop(hWnd);
            SetForegroundWindow(hWnd);
        }
    }
    public static void SendShiftF11(int pid) {
        EnsureVisible(pid);
        System.Threading.Thread.Sleep(150);
        const byte VK_SHIFT = 0x10;
        const byte VK_F11 = 0x7A;
        const uint KEYEVENTF_KEYUP = 0x0002;
        keybd_event(VK_SHIFT, 0, 0, UIntPtr.Zero);
        System.Threading.Thread.Sleep(40);
        keybd_event(VK_F11, 0, 0, UIntPtr.Zero);
        System.Threading.Thread.Sleep(80);
        keybd_event(VK_F11, 0, KEYEVENTF_KEYUP, UIntPtr.Zero);
        System.Threading.Thread.Sleep(40);
        keybd_event(VK_SHIFT, 0, KEYEVENTF_KEYUP, UIntPtr.Zero);
    }
    public static void SendCtrlAltF12(int pid) {
        EnsureVisible(pid);
        System.Threading.Thread.Sleep(150);
        const byte VK_CONTROL = 0x11;
        const byte VK_MENU = 0x12;
        const byte VK_F12 = 0x7B;
        const uint KEYEVENTF_KEYUP = 0x0002;
        keybd_event(VK_CONTROL, 0, 0, UIntPtr.Zero);
        System.Threading.Thread.Sleep(40);
        keybd_event(VK_MENU, 0, 0, UIntPtr.Zero);
        System.Threading.Thread.Sleep(40);
        keybd_event(VK_F12, 0, 0, UIntPtr.Zero);
        System.Threading.Thread.Sleep(120);
        keybd_event(VK_F12, 0, KEYEVENTF_KEYUP, UIntPtr.Zero);
        System.Threading.Thread.Sleep(40);
        keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, UIntPtr.Zero);
        System.Threading.Thread.Sleep(40);
        keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, UIntPtr.Zero);
    }
    public static IntPtr EnsureVisible(int pid) {
        IntPtr found = IntPtr.Zero;
        EnumWindows((hWnd, lParam) => {
            uint p;
            GetWindowThreadProcessId(hWnd, out p);
            if ((int)p == pid) {
                var sb = new StringBuilder(128);
                GetWindowTextW(hWnd, sb, sb.Capacity);
                string t = sb.ToString();
                if (t == "larp" || t.StartsWith("larp ") || t == "ButterCream" || t.StartsWith("ButterCream")) {
                    ForceForeground(hWnd);
                    found = hWnd;
                    return false;
                }
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }
    public static bool FocusAndCheck(int pid, IntPtr mainHwnd) {
        IntPtr hWnd = EnsureVisible(pid);
        if (hWnd == IntPtr.Zero) { hWnd = mainHwnd; }
        if (hWnd == IntPtr.Zero) { return false; }
        ShowWindow(hWnd, 9); // SW_RESTORE
        ForceForeground(hWnd);
        System.Threading.Thread.Sleep(150);
        IntPtr fg = GetForegroundWindow();
        if (fg == IntPtr.Zero) { return false; }
        if (fg == hWnd) { return true; }
        uint fgPid;
        GetWindowThreadProcessId(fg, out fgPid);
        return (int)fgPid == pid;
    }
}
"@

function Ensure-LarpWindowVisible([int]$TargetPid) {
    if ($TargetPid -le 0) { return [IntPtr]::Zero }
    try { return [LarpWinShow]::EnsureVisible($TargetPid) } catch { return [IntPtr]::Zero }
}

function Focus-LarpForPresentMon($Proc) {
    $fgMatch = $false
    if ($Proc) {
        try {
            $Proc.Refresh()
            $fgMatch = [LarpWinShow]::FocusAndCheck($Proc.Id, $Proc.MainWindowHandle)
        } catch {}
    }
    Write-Host ("[profile] PresentMon focus check: fg_match={0}" -f $fgMatch)
    return $fgMatch
}

function Wait-ForWorld {
    param(
        $Proc,
        [string]$LogPath,
        [int]$WorldDraws = 500,
        [int]$TimeoutSeconds = 180
    )
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $pos = 0L
    $latestDraws = 0
    $latestMaking = 0
    $latestFps = 0.0
    $firstHost = $false
    $nextPress = 12.0
    $presses = 0

    $shownOnce = $false
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSeconds -and -not $Proc.HasExited) {
        if (-not $shownOnce -and (Ensure-LarpWindowVisible $Proc.Id) -ne [IntPtr]::Zero) {
            $shownOnce = $true
        }
        if (Test-Path -LiteralPath $LogPath) {
            try {
                $fs = [System.IO.File]::Open($LogPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
                if ($fs.Length -gt $pos) {
                    $fs.Seek($pos, [System.IO.SeekOrigin]::Begin) | Out-Null
                    $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8, $false)
                    $chunk = $sr.ReadToEnd()
                    $pos = $fs.Position
                    $sr.Dispose()
                    foreach ($line in ($chunk -split "`r?`n")) {
                        if (-not $line -or $line.IndexOf("draws/frame") -lt 0) { continue }
                        $clean = $script:ansiRegex.Replace($line, "")
                        $m = $script:hostRegex.Match($clean)
                        if ($m.Success) {
                            $firstHost = $true
                            $latestFps = [double]$m.Groups[1].Value
                            $latestDraws = [int]$m.Groups[2].Value
                            $latestMaking = [int]$m.Groups[3].Value
                        }
                    }
                }
                $fs.Dispose()
            } catch {}
        }
        if ($latestDraws -ge $WorldDraws) {
            Write-Host ("[buttercream-profile] World entered at {0:F1}s (draws={1}, fps={2:F1})!" -f $sw.Elapsed.TotalSeconds, $latestDraws, $latestFps)
            return $true
        }
        if ($firstHost -and $sw.Elapsed.TotalSeconds -ge $nextPress) {
            if ($latestMaking -gt 0 -and $sw.Elapsed.TotalSeconds -lt 25.0) {
                Write-Host ("[buttercream-profile]   Prewarming pipelines ({0} left) at {1:F1}s..." -f $latestMaking, $sw.Elapsed.TotalSeconds)
            } else {
                $presses++
                Append-Pad "A 0.25"
                Write-Host ("[buttercream-profile]   Menu press #{0} (A 0.25s) at {1:F1}s (draws={2}, fps={3:F1}, making={4})" -f $presses, $sw.Elapsed.TotalSeconds, $latestDraws, $latestFps, $latestMaking)
            }
            $nextPress = $sw.Elapsed.TotalSeconds + 3.5
        }
        Start-Sleep -Milliseconds 250
    }
    return $false
}

function Test-NonEmptyOutputFile {
    param([string]$Path)
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try { return ((Get-Item -LiteralPath $Path).Length -gt 0) } catch { return $false }
}

function Test-CsvHasDataRows {
    param(
        [string]$Path,
        [switch]$UProfReport
    )
    if (-not (Test-NonEmptyOutputFile $Path)) { return $false }
    $sr = $null
    try {
        $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8, $true)
        if ($UProfReport) {
            # AMDuProfCLI report.csv includes metadata/event/metric preambles before the
            # real sample table (e.g. FUNCTION,"CYCLES_NOT_IN_HALT",...,Module). Require
            # at least one numeric row inside a sample table (or an IPC/CPI numeric row).
            $inDataTable = $false
            while (-not $sr.EndOfStream) {
                $line = $sr.ReadLine()
                if ([string]::IsNullOrWhiteSpace($line)) {
                    if ($inDataTable) { $inDataTable = $false }
                    continue
                }
                $trim = $line.Trim()
                if ($trim -match '^"?(?:FUNCTION|MODULE|PROCESS|THREAD|CORE|SYMBOL|SOURCE FILE)\s*,') {
                    $inDataTable = $true
                    continue
                }
                if ($trim -match '^"?(?:MONITORED EVENTS|DERIVED METRICS|EXECUTION|PROFILE DETAILS|APPLICATION PERFORMANCE SNAPSHOT)"?$') {
                    $inDataTable = $false
                    continue
                }
                if ($inDataTable -and $trim.Contains(",") -and $trim -match '\d') {
                    return $true
                }
                if ($trim -match '^"?(?:IPC|CPI)"?\s*,\s*"?\d') {
                    return $true
                }
            }
            return $false
        } else {
            $nonEmpty = 0
            while (-not $sr.EndOfStream) {
                $line = $sr.ReadLine()
                if ([string]::IsNullOrWhiteSpace($line)) { continue }
                $nonEmpty++
                if ($nonEmpty -ge 2 -and $line.Contains(",")) { return $true }
            }
            return $false
        }
    } catch {
        return $false
    } finally {
        if ($sr) { $sr.Dispose() }
    }
}

function Write-DiagnosticTail {
    param(
        [string]$Label,
        [string[]]$Paths,
        [int]$TailLines = 25
    )
    Write-Warning ("[buttercream-profile] Diagnostic tail for {0}:" -f $Label)
    $foundAny = $false
    foreach ($p in $Paths) {
        if (-not $p -or -not (Test-Path -LiteralPath $p -PathType Leaf)) { continue }
        try {
            $len = (Get-Item -LiteralPath $p).Length
            if ($len -eq 0) {
                Write-Warning ("  --- {0} (0 bytes) ---" -f (Split-Path $p -Leaf))
                $foundAny = $true
                continue
            }
            $lines = @(Get-Content -LiteralPath $p -Tail $TailLines -ErrorAction Stop)
            Write-Warning ("  --- {0} ({1} bytes, last {2} lines) ---" -f (Split-Path $p -Leaf), $len, $lines.Count)
            foreach ($line in $lines) {
                Write-Warning ("    {0}" -f $line)
            }
            $foundAny = $true
        } catch {
            Write-Warning ("  --- {0} (unreadable: {1}) ---" -f (Split-Path $p -Leaf), $_)
        }
    }
    if (-not $foundAny) {
        Write-Warning "  (no diagnostic log files found)"
    }
}

function Backup-AttemptLogs {
    param([string[]]$Paths, [int]$Attempt)
    foreach ($p in $Paths) {
        if ($p -and (Test-Path -LiteralPath $p -PathType Leaf)) {
            $dir = Split-Path -Parent $p
            $base = [System.IO.Path]::GetFileNameWithoutExtension($p)
            $ext = [System.IO.Path]::GetExtension($p)
            $bak = Join-Path $dir ("{0}.attempt{1}{2}" -f $base, $Attempt, $ext)
            try { Move-Item -LiteralPath $p -Destination $bak -Force -ErrorAction Stop } catch {}
        }
    }
}

$padJob = $null
$proc = $null
$tracyProc = $null
$gpuProc = $null
$wprActive = $false

try {
    Write-Host "[buttercream-profile] Tool=$selectedTool Profile=$effectiveProfile Mode=$Mode Out=$runDir"

    if ($selectedTool -eq "tester") {
        if ($inv.Tools.nvidia_smi) {
            try {
                $gpuProc = Start-Process -FilePath $inv.Tools.nvidia_smi `
                    -ArgumentList "--query-gpu=timestamp,utilization.gpu,clocks.gr,memory.used,temperature.gpu --format=csv,noheader,nounits -l 1" `
                    -RedirectStandardOutput $gpuCsv -NoNewWindow -PassThru
            } catch {}
        }

        Write-Host ""
        Write-Host "  Launching ButterCream with performance & hitch telemetry enabled..." -ForegroundColor Cyan
        Write-Host "    - Per-frame microsecond timings : frame_times.csv"
        Write-Host "    - GPU pass & hitch breakdown    : stderr.log (LARP_CARD_TIMES=1, LARP_HITCH_MS=$HitchMs)"
        if ($inv.IsAdmin -and $inv.Tools.wpr) {
            Write-Host "    - Windows ETW CPU+GPU capture   : READY (Admin detected!)" -ForegroundColor Green
        } else {
            Write-Host "    - Windows ETW CPU+GPU capture   : skipped (not Admin; right-click -> Run as Administrator to include)" -ForegroundColor Yellow
        }
        Write-Host ""
        Write-Host "  INSTRUCTIONS:" -ForegroundColor White
        Write-Host "    1. Wait for the game to load into the world and go to the scene/stutter you want to test."
        if ($inv.IsAdmin -and $inv.Tools.wpr) {
            Write-Host "    2. Return to THIS console window and press ENTER to record a ${DurationSeconds}s Windows ETW CPU+GPU trace."
            Write-Host "       Keep playing during those ${DurationSeconds}s! When it finishes, close the game normally."
        } else {
            Write-Host "    2. Play for 30-60 seconds in the scene you want to test, then close the game normally."
        }
        Write-Host ""

        $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -WindowStyle Normal -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru

        if ($inv.IsAdmin -and $inv.Tools.wpr) {
            $etlFile = Join-Path $runDir "trace.etl"
            Write-Host "  >>> Press ENTER here once you are IN-WORLD to start the ${DurationSeconds}s ETW trace (or close the game to skip ETW)... <<<" -ForegroundColor Green
            while (-not $proc.HasExited) {
                if ([Console]::KeyAvailable) {
                    $key = [Console]::ReadKey($true)
                    if ($key.Key -eq [ConsoleKey]::Enter) {
                        Write-Host "[buttercream-profile] Starting Windows ETW CPU+GPU trace for ${DurationSeconds}s - keep playing!" -ForegroundColor Cyan
                        & $inv.Tools.wpr -start CPU -filemode
                        if ($LASTEXITCODE -eq 0) {
                            $wprActive = $true
                            for ($sec = $DurationSeconds; $sec -gt 0 -and -not $proc.HasExited; $sec--) {
                                Write-Host -NoNewline "`r  Recording ETW trace... ${sec}s remaining   "
                                Start-Sleep -Seconds 1
                            }
                            Write-Host ""
                            Write-Host "[buttercream-profile] Stopping ETW trace and saving trace.etl (may take 10-20s)..." -ForegroundColor Cyan
                            & $inv.Tools.wpr -stop $etlFile
                            $wprActive = $false
                            Write-Host "[buttercream-profile] ETW trace saved! You can close the game whenever ready." -ForegroundColor Green
                        } else {
                            Write-Warning "wpr -start failed (exit $LASTEXITCODE); continuing with log + frame_times capture."
                        }
                        break
                    }
                }
                Start-Sleep -Milliseconds 150
            }
        }

        if (-not $proc.HasExited) {
            Write-Host "  Waiting for ButterCream to exit..."
            $proc.WaitForExit()
        }

        # Sanitize Windows username before zipping
        Sanitize-TextFile $stderrLog
        Sanitize-TextFile $stdoutLog
        Sanitize-TextFile $sysInfoTxt

        Invoke-Analyzer @("--title", "Tester Performance Trace ($Mode)", "--cardtimes-log", $stderrLog, "--out", $summaryMd)

        if (-not $SkipZip) {
            $zipName = "ButterCream-PerfTrace-{0}-{1}.zip" -f $ts, $Mode
            $zipPath = Join-Path $resolvedOutRoot $zipName
            Write-Host ""
            Write-Host "[buttercream-profile] Packaging trace bundle -> $zipPath" -ForegroundColor Cyan
            Compress-Archive -Path (Join-Path $runDir "*") -DestinationPath $zipPath -CompressionLevel Optimal -Force
            $sizeMb = [Math]::Round((Get-Item -LiteralPath $zipPath).Length / 1MB, 2)
            Write-Host ""
            Write-Host "===========================================================================" -ForegroundColor Green
            Write-Host "  DONE! Please send this single zip file to the developer:" -ForegroundColor Green
            Write-Host ("    {0} ({1} MB)" -f $zipPath, $sizeMb) -ForegroundColor White
            Write-Host "  (Your Windows username has been redacted from the logs automatically.)"
            Write-Host "===========================================================================" -ForegroundColor Green
        }
    }
    elseif ($selectedTool -eq "nsys") {
        if (-not $inv.Tools.nsys) { throw "nsys.exe not found. Install NVIDIA Nsight Systems." }
        if (-not $inv.IsAdmin) {
            throw "nsys requires an Administrator shell for ButterCream: user-mode DLL injection (--trace=dx12) crashes larp.exe at startup (0xC0000005), so nsys must run injection-free via kernel ETW (--trace=wddm --sample=process-tree --cpuctxsw=process-tree --gpu-metrics-devices=all). Run from an elevated shell, or use -Tool cardtimes / -Tool tracy when non-elevated."
        }
        $nsysBase = Join-Path $runDir "trace"
        $resolveSyms = -not $NoResolveSymbols
        $nsysArgs = @(
            "profile",
            "--force-overwrite=true",
            "-o", $nsysBase,
            "--delay=$DelaySeconds",
            "--duration=$DurationSeconds",
            "--kill=true",
            "--trace=wddm",
            "--wddm-additional-events=true",
            "--wddm-memory-trace=false",
            "--wddm-backtraces=false",
            "--sample=process-tree",
            "--cpuctxsw=$(if ($resolveSyms) { 'process-tree' } else { 'none' })",
            "--resolve-symbols=$(if ($resolveSyms) { 'true' } else { 'false' })",
            "--gpu-metrics-devices=all",
            "--gpu-metrics-frequency=1000"
        )
        $symPath = if (Test-Path -LiteralPath "C:\symbols" -PathType Container) {
            "$binDir;C:\symbols"
        } else {
            "$binDir"
        }
        $env:_NT_SYMBOL_PATH = $symPath
        $nsysArgs += @($exePath, "run", $gameExe, "--execute") + $consoleArgs
        Write-Host "[buttercream-profile] Elevated injection-free nsys: CPU call-stacks (resolve=$resolveSyms, PDBs=$symPath) + context switches + WDDM contexts/memory + 1kHz GPU metrics."
        Write-Host "[buttercream-profile] NOTE: Automated capture will wait ${DelaySeconds}s for boot, record for ${DurationSeconds}s, then INTENTIONALLY close larp.exe and finalize trace.nsys-rep (not a crash!)." -ForegroundColor Cyan

        $repFile = "$nsysBase.nsys-rep"
        $nsysRc = -1
        for ($attempt = 1; $attempt -le 2; $attempt++) {
            if ($attempt -gt 1) {
                Write-Warning "[buttercream-profile] Retrying nsys capture (attempt $attempt/2)..."
                if (Test-Path -LiteralPath $repFile) { Remove-Item -LiteralPath $repFile -Force -ErrorAction SilentlyContinue }
                Backup-AttemptLogs -Paths @($stderrLog, $stdoutLog) -Attempt ($attempt - 1)
                "" | Set-Content -LiteralPath $padFile -Encoding ASCII
                Start-Sleep -Seconds 2
            }
            $padJob = Start-PadFeederJob -PadPath $padFile -TotalSeconds ($DelaySeconds + $DurationSeconds) -MenuOnly:$tourMode
            $visJob = Start-Job -ScriptBlock {
                Add-Type @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class LarpWinShowBg {
    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowTextW(IntPtr hWnd, StringBuilder lpString, int nMaxCount);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    public static bool EnsureLarp() {
        var procs = System.Diagnostics.Process.GetProcessesByName("larp");
        foreach (var pr in procs) {
            bool ok = false;
            EnumWindows((hWnd, lp) => {
                uint p; GetWindowThreadProcessId(hWnd, out p);
                if ((int)p == pr.Id) {
                    var sb = new StringBuilder(64);
                    GetWindowTextW(hWnd, sb, sb.Capacity);
                    if (sb.ToString() == "larp") {
                        if (!IsWindowVisible(hWnd)) ShowWindow(hWnd, 1);
                        SetForegroundWindow(hWnd);
                        ok = true;
                        return false;
                    }
                }
                return true;
            }, IntPtr.Zero);
            if (ok) return true;
        }
        return false;
    }
}
"@
                for ($i = 0; $i -lt 120; $i++) {
                    if ([LarpWinShowBg]::EnsureLarp()) { break }
                    Start-Sleep -Milliseconds 500
                }
            }
            Push-Location $binDir
            $oldEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = "Continue"
                & $inv.Tools.nsys @nsysArgs 2>&1 | Tee-Object -FilePath $stderrLog
                $nsysRc = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = $oldEap
                Pop-Location
                if ($visJob) { Stop-Job $visJob -ErrorAction SilentlyContinue; Remove-Job $visJob -Force -ErrorAction SilentlyContinue; $visJob = $null }
                if ($padJob) { Stop-Job $padJob -ErrorAction SilentlyContinue; Remove-Job $padJob -Force -ErrorAction SilentlyContinue; $padJob = $null }
            }
            Write-Host "[buttercream-profile] nsys attempt $attempt/2 finished (exit $nsysRc)."

            if (Test-NonEmptyOutputFile $repFile) {
                break
            }
            $nsysReason = if (Test-Path -LiteralPath $repFile) { "0-byte $repFile" } else { "missing $repFile" }
            Write-Warning "[buttercream-profile] nsys validation failed on attempt $attempt/2 ($nsysReason, exit $nsysRc)."
            Write-DiagnosticTail -Label "nsys (attempt $attempt/2)" -Paths @($stderrLog, $stdoutLog)
            if ($attempt -ge 2) {
                throw "nsys failed to produce non-empty $repFile after 2 attempts (last exit $nsysRc). Check $stderrLog"
            }
        }

        $sqliteFile = "$nsysBase.sqlite"
        Write-Host "[buttercream-profile] Exporting SQLite from $repFile (please wait)..." -ForegroundColor Cyan
        $oldEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            & $inv.Tools.nsys export --type sqlite --force-overwrite=true -o $sqliteFile $repFile *> (Join-Path $runDir "nsys_export.log")
            $statsTxt = Join-Path $runDir "nsys_stats.txt"
            & $inv.Tools.nsys stats --report wddm_queue_sum $sqliteFile *> $statsTxt
        } finally {
            $ErrorActionPreference = $oldEap
        }
        Invoke-Analyzer @("--title", "Nsight Systems Profile ($Mode / $Label)", "--nsys-sqlite", $sqliteFile, "--out", $summaryMd)
    }
    elseif ($selectedTool -eq "etw") {
        if (-not $inv.IsAdmin) {
            throw "ETW profiling (wpr/xperf) requires an Administrator PowerShell/CMD shell."
        }
        if (-not $inv.Tools.wpr) { throw "wpr.exe not found." }
        $etlFile = Join-Path $runDir "trace.etl"
        $wprpPath = Join-Path $PSScriptRoot "buttercream.wprp"
        $effectiveEtwProfile = $EtwProfile
        $cFreeGb = [Math]::Round((Get-PSDrive C).Free / 1GB, 2)
        if ($effectiveEtwProfile -eq "CPU+GPU" -and (Test-Path -LiteralPath $wprpPath) -and $cFreeGb -lt 25) {
            Write-Host "[buttercream-profile] C: free space is ${cFreeGb} GB (<25 GB); using compact bounded-RAM ButterCreamLight WPRP (~256 MB max) to prevent disk exhaustion." -ForegroundColor Yellow
            $effectiveEtwProfile = "Light"
        }
        $wprStartArgs = switch ($effectiveEtwProfile) {
            "Light"        { @("-start", "${wprpPath}!ButterCreamLight.light") }
            "CPU"          { @("-start", "CPU", "-filemode") }
            "CPU+GPU+Disk" { @("-start", "CPU", "-start", "GPU", "-start", "DiskIO", "-start", "FileIO", "-filemode") }
            default        {
                if (Test-Path -LiteralPath $wprpPath) {
                    @("-start", "${wprpPath}!ButterCream.verbose", "-filemode")
                } else {
                    @("-start", "CPU", "-start", "GPU", "-filemode")
                }
            }
        }
        for ($attempt = 1; $attempt -le 2; $attempt++) {
            if ($attempt -gt 1) {
                Write-Warning "[buttercream-profile] Retrying ETW capture (attempt $attempt/2)..."
                if (Test-Path -LiteralPath $etlFile) { Remove-Item -LiteralPath $etlFile -Force -ErrorAction SilentlyContinue }
                Backup-AttemptLogs -Paths @($stderrLog, $stdoutLog) -Attempt ($attempt - 1)
                "" | Set-Content -LiteralPath $padFile -Encoding ASCII
                Start-Sleep -Seconds 2
            }
            $etwFail = $null
            $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -WindowStyle Normal -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
            Write-Host "[buttercream-profile] Waiting for world entry before starting ETW CPU+GPU trace (attempt $attempt/2)..."
            if (-not (Wait-ForWorld -Proc $proc -LogPath $stderrLog)) {
                $etwFail = "larp.exe did not enter world before ETW trace window"
            } else {
                if ($tourMode) {
                    Write-Host "[buttercream-profile] Tour active ($Tour): waiting 8s for initial city teleport before starting ETW..."
                    Start-Sleep -Seconds 8
                } else {
                    Start-Sleep -Seconds 5
                }
                & $inv.Tools.wpr @wprStartArgs
                if ($LASTEXITCODE -ne 0) {
                    $etwFail = "wpr -start failed (exit $LASTEXITCODE)"
                } else {
                    $wprActive = $true
                    Write-Host "[buttercream-profile] Recording ETW ($effectiveEtwProfile) in-world for ${DurationSeconds}s..."
                    if (-not $tourMode) {
                        Append-Pad ("hold={0} rx=0.65" -f ($DurationSeconds + 2))
                    }
                    Start-Sleep -Seconds $DurationSeconds
                    & $inv.Tools.wpr -stop $etlFile
                    $wprStopRc = $LASTEXITCODE
                    if ($wprStopRc -eq 0) {
                        $wprActive = $false
                    } else {
                        $etwFail = "wpr -stop failed (exit $wprStopRc)"
                    }
                }
            }
            if ($wprActive) {
                try { & $inv.Tools.wpr -cancel *> $null } catch {}
                $wprActive = $false
            }
            try { if ($proc -and -not $proc.HasExited) { $proc.Kill() } } catch {}
            $proc = $null

            if (-not $etwFail -and (Test-NonEmptyOutputFile $etlFile)) {
                break
            }
            if (-not $etwFail) {
                $etwFail = if (Test-Path -LiteralPath $etlFile) { "0-byte $etlFile" } else { "missing $etlFile" }
            }
            Write-Warning "[buttercream-profile] ETW validation failed on attempt $attempt/2 ($etwFail)."
            Write-DiagnosticTail -Label "etw (attempt $attempt/2)" -Paths @($stderrLog, $stdoutLog)
            if ($attempt -ge 2) {
                throw "ETW failed to produce non-empty $etlFile after 2 attempts ($etwFail). Check $stderrLog"
            }
        }

        $analyzeArgs = @("--title", "ETW $EtwProfile Profile ($Mode / $Label)", "--out", $summaryMd)
        if ($inv.Tools.xperf) {
            $xperfTxt = Join-Path $runDir "etw_cpu_summary.txt"
            $symPath = if (Test-Path -LiteralPath "C:\symbols" -PathType Container) {
                "$binDir;C:\symbols"
            } else {
                "$binDir"
            }
            $env:_NT_SYMBOL_PATH = $symPath
            Write-Host "[buttercream-profile] Symbolicating ETW CPU profile with xperf (symbols: $symPath)..."
            $oldEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = "Continue"
                & $inv.Tools.xperf -i $etlFile -symbols -o $xperfTxt -a profile -detail 2>&1 | Out-Null
            } finally {
                $ErrorActionPreference = $oldEap
            }
            $analyzeArgs += @("--xperf-txt", $xperfTxt)
            # NS4-4: Read-only PE32+ .pdata Guest RAGE function symbolication (zero modification to retail PE).
            if ($gameExe -and (Test-Path -LiteralPath $gameExe -PathType Leaf)) {
                $guestDumpTxt = Join-Path $runDir "etw_sampled_profile.txt"
                Write-Host "[buttercream-profile] Dumping ETW SampledProfile IPs for read-only .pdata Guest RAGE symbolication..."
                $oldEap2 = $ErrorActionPreference
                try {
                    $ErrorActionPreference = "Continue"
                    & $inv.Tools.xperf -i $etlFile -o $guestDumpTxt -a dumper -events SampledProfile 2>&1 | Out-Null
                } finally {
                    $ErrorActionPreference = $oldEap2
                }
                $analyzeArgs += @("--guest-pe", $gameExe)
                if ((Test-Path -LiteralPath $guestDumpTxt) -and (Get-Item -LiteralPath $guestDumpTxt).Length -gt 0) {
                    $analyzeArgs += @("--guest-rva-map", $guestDumpTxt)
                }
            }
        }
        if ($inv.Tools.presentmon) {
            $pmCsv = Join-Path $runDir "presentmon.csv"
            $pmExtractLog = Join-Path $runDir "presentmon_extract.log"
            for ($pmTry = 1; $pmTry -le 2; $pmTry++) {
                if ($pmTry -gt 1) {
                    Write-Warning "[buttercream-profile] Retrying offline PresentMon CSV extraction (attempt $pmTry/2)..."
                    if (Test-Path -LiteralPath $pmCsv) { Remove-Item -LiteralPath $pmCsv -Force -ErrorAction SilentlyContinue }
                    Backup-AttemptLogs -Paths @($pmExtractLog) -Attempt ($pmTry - 1)
                    Start-Sleep -Seconds 1
                }
                Write-Host "[buttercream-profile] Extracting offline PresentMon v2.6 display-pacing CSV from trace.etl (attempt $pmTry/2)..."
                $pmRc = -1
                $oldEap = $ErrorActionPreference
                try {
                    $ErrorActionPreference = "Continue"
                    & $inv.Tools.presentmon --etl_file $etlFile --process_name larp.exe --output_file $pmCsv --v2_metrics --no_console_stats *> $pmExtractLog
                    $pmRc = $LASTEXITCODE
                } finally {
                    $ErrorActionPreference = $oldEap
                }
                if (Test-CsvHasDataRows $pmCsv) {
                    $analyzeArgs += @("--presentmon-csv", $pmCsv)
                    break
                }
                $pmReason = if (-not (Test-Path -LiteralPath $pmCsv)) { "missing $pmCsv" } elseif ((Get-Item -LiteralPath $pmCsv).Length -eq 0) { "0-byte $pmCsv" } else { "header-only $pmCsv" }
                $pmLogText = if (Test-Path -LiteralPath $pmExtractLog) { (Get-Content -LiteralPath $pmExtractLog -Raw -ErrorAction SilentlyContinue) } else { "" }
                if ($pmRc -eq 0 -and -not (Test-Path -LiteralPath $pmCsv) -and $pmLogText -match "Started recording\.") {
                    Write-Warning "[buttercream-profile] Offline PresentMon exited 0 with no CSV ($pmReason): trace.etl contains 0 larp.exe DXGI Present events (expected in infgpu NullExec or when Microsoft-Windows-DXGI was not recorded). Skipping redundant retry; using frame_times.csv fallback."
                    break
                }
                Write-Warning "[buttercream-profile] Offline PresentMon validation failed on attempt $pmTry/2 ($pmReason, exit $pmRc)."
                Write-DiagnosticTail -Label "etw offline presentmon (attempt $pmTry/2)" -Paths @($pmExtractLog)
            }
        }
        if (Test-CsvHasDataRows $frameCsv) {
            $analyzeArgs += @("--frame-times-csv", $frameCsv)
        }
        Invoke-Analyzer $analyzeArgs
        Write-Host "[buttercream-profile] Deep interactive inspection: open $etlFile in WPA ($($inv.Tools.wpa)), GPUView ($($inv.Tools.gpuview)), or PerfView ($($inv.Tools.perfview))." -ForegroundColor Cyan
    }
    elseif ($selectedTool -eq "f11") {
        $f11TimeoutSec = [Math]::Max(20, $DurationSeconds + 15)
        $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -WindowStyle Normal -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
        Write-Host "[buttercream-profile] Waiting for world entry before triggering Shift+F11 built-in capture..."
        if (-not (Wait-ForWorld -Proc $proc -LogPath $stderrLog)) {
            throw "larp.exe did not enter world before Shift+F11 capture window."
        }
        if ($tourMode) {
            Write-Host "[buttercream-profile] Tour active ($Tour): LARP_BENCH_PROFILE_SCENE=* armed; waiting for Shift+F11 capture..."
            Start-Sleep -Seconds 6
        } else {
            Start-Sleep -Seconds 3
            Append-Pad ("hold={0} rx=0.65" -f ($f11TimeoutSec + 2))
            Write-Host "[buttercream-profile] Sending Shift+F11 to PID $($proc.Id) for 10s built-in capture..." -ForegroundColor Cyan
            try { [LarpWinShow]::SendShiftF11($proc.Id) } catch { Write-Warning "SendShiftF11 failed: $_" }
        }
        $sentFallback = (-not $tourMode)
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $profileMd = $null
        while ($sw.Elapsed.TotalSeconds -lt $f11TimeoutSec -and -not $proc.HasExited) {
            $hit = Get-ChildItem -LiteralPath $runDir -Filter "profile-*.md" -File -ErrorAction SilentlyContinue |
                Where-Object { $_.Length -gt 0 } |
                Sort-Object LastWriteTimeUtc -Descending |
                Select-Object -First 1
            if ($hit) {
                $profileMd = $hit
                break
            }
            if (-not $sentFallback -and $sw.Elapsed.TotalSeconds -ge 10.0) {
                $logText = if (Test-Path -LiteralPath $stderrLog) { Get-Content -LiteralPath $stderrLog -Raw -ErrorAction SilentlyContinue } else { "" }
                if ($logText -notmatch "profile capture: started") {
                    Write-Host "[buttercream-profile] Tour trigger did not start capture within 10s; sending Shift+F11 fallback..." -ForegroundColor Yellow
                    try { [LarpWinShow]::SendShiftF11($proc.Id) } catch {}
                    $sentFallback = $true
                }
            }
            Start-Sleep -Milliseconds 500
        }
        if (-not $profileMd) {
            $profileMd = Get-ChildItem -LiteralPath $runDir -Filter "profile-*.md" -File -ErrorAction SilentlyContinue |
                Where-Object { $_.Length -gt 0 } |
                Sort-Object LastWriteTimeUtc -Descending |
                Select-Object -First 1
        }
        try { if (-not $proc.HasExited) { $proc.CloseMainWindow() | Out-Null; Start-Sleep -Seconds 2 } } catch {}
        try { if (-not $proc.HasExited) { $proc.Kill() } } catch {}
        $proc = $null
        if (-not $profileMd) {
            Write-DiagnosticTail -Label "f11" -Paths @($stderrLog, $stdoutLog)
            throw "F11 capture failed to produce a non-empty profile-*.md in $runDir within ${f11TimeoutSec}s."
        }
        Copy-Item -LiteralPath $profileMd.FullName -Destination $summaryMd -Force
        Write-Host "[buttercream-profile] Built-in Shift+F11 capture saved: $($profileMd.FullName) ($($profileMd.Length) bytes)" -ForegroundColor Green
    }
    elseif ($selectedTool -eq "cardtimes") {
        $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -WindowStyle Normal -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
        Write-Host "[buttercream-profile] Waiting for world entry (CardTimes)..."
        if (-not (Wait-ForWorld -Proc $proc -LogPath $stderrLog)) {
            Write-Warning "Timed out waiting for world entry; analyzing partial log anyway."
        } else {
            if ($tourMode) {
                Write-Host "[buttercream-profile] Tour active ($Tour): waiting 6s for initial city teleport..."
                Start-Sleep -Seconds 6
            }
            Write-Host "[buttercream-profile] Capturing in-world CardTimes & lock stats for ${DurationSeconds}s (game will close automatically when capture finishes)..." -ForegroundColor Cyan
            if (-not $tourMode) {
                Append-Pad ("hold={0} rx=0.65" -f ($DurationSeconds + 2))
            }
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            while ($sw.Elapsed.TotalSeconds -lt $DurationSeconds -and -not $proc.HasExited) {
                $rem = [Math]::Max(0, [int][Math]::Ceiling($DurationSeconds - $sw.Elapsed.TotalSeconds))
                Write-Host -NoNewline "`r  Recording CardTimes... ${rem}s remaining   "
                Start-Sleep -Seconds 1
            }
            Write-Host ""
            Write-Host "[buttercream-profile] Capture complete - closing ButterCream cleanly and generating profile_summary.md..." -ForegroundColor Green
        }
        try { if (-not $proc.HasExited) { $proc.CloseMainWindow() | Out-Null; Start-Sleep -Seconds 3 } } catch {}
        try { if (-not $proc.HasExited) { $proc.Kill() } } catch {}
        Invoke-Analyzer @("--title", "GPU Pass & Lock Profile ($Mode / $Label)", "--cardtimes-log", $stderrLog, "--out", $summaryMd)
    }
    elseif ($selectedTool -eq "tracy") {
        $tracyOut = Join-Path $runDir "trace.tracy"
        $tracyCsv = Join-Path $runDir "tracy_zones.csv"
        if ($inv.Tools.tracy_cap) {
            $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -WindowStyle Normal -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
            Write-Host "[buttercream-profile] Waiting for world entry before attaching tracy-capture (pure in-world capture)..."
            if (-not (Wait-ForWorld -Proc $proc -LogPath $stderrLog)) {
                throw "larp.exe did not enter world before Tracy capture window."
            }
            if ($tourMode) {
                Write-Host "[buttercream-profile] Tour active ($Tour): waiting 8s for initial city teleport before attaching Tracy..."
                Start-Sleep -Seconds 8
            } else {
                Start-Sleep -Seconds 3
            }
            Write-Host "[buttercream-profile] World active - attaching tracy-capture for ${DurationSeconds}s -> $tracyOut"
            if (-not $tourMode) {
                Append-Pad ("hold={0} rx=0.65" -f ($DurationSeconds + 4))
            }
            $tracyProc = Start-Process -FilePath $inv.Tools.tracy_cap -ArgumentList "-a 127.0.0.1 -f -s $DurationSeconds -o `"$tracyOut`"" -NoNewWindow -PassThru
            $tracyProc.WaitForExit()
            try { if (-not $proc.HasExited) { $proc.CloseMainWindow() | Out-Null; Start-Sleep -Seconds 3 } } catch {}
            try { if (-not $proc.HasExited) { $proc.Kill() } } catch {}
            if ((Test-Path -LiteralPath $tracyOut) -and $inv.Tools.tracy_csv) {
                & $inv.Tools.tracy_csv $tracyOut | Out-File -FilePath $tracyCsv -Encoding UTF8
                Invoke-Analyzer @("--title", "Tracy Profile ($Mode / $Label)", "--tracy-csv", $tracyCsv, "--out", $summaryMd)
            }
        } else {
            Write-Host "[buttercream-profile] tracy-capture.exe not found on PATH (or LARP_TRACY_DIR)."
            Write-Host "  Download Tracy 0.14.1 (matching tracy-client 0.19.0) from https://github.com/wolfpld/tracy/releases"
            Write-Host "  Launching $exePath now with LARP_TRACY_WAIT=15; connect tracy-profiler to 127.0.0.1:8086."
            $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -PassThru
            $proc.WaitForExit()
        }
    }
    elseif ($selectedTool -eq "pix") {
        $wpix = Join-Path $runDir "capture.wpix"
        $durMs = [Math]::Max(100, $DurationSeconds * 1000)
        if ($useXrayWpix) {
            if (-not $inv.Tools.pix_gpu_dll) {
                throw "WinPixGpuCapturer.dll not found under %ProgramFiles%\Microsoft PIX\*. Install Microsoft PIX 2612.02+ (or pass -PixCapture pixtool-gpu with pixtool.exe)."
            }
            $pixXrayTimeoutSec = [Math]::Max(60, $DurationSeconds + 45)
            $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -WindowStyle Normal -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
            if ($effectiveXrayFrame) {
                Write-Host "[buttercream-profile] Launched unattended Release PIX .wpix capture via LARP_PIX=1 + LARP_XRAY_FRAME=$effectiveXrayFrame (CaptureNextFrame -> $runDir)..." -ForegroundColor Cyan
            } else {
                Write-Host "[buttercream-profile] Waiting for world entry before arming Release PIX .wpix capture via LARP_PIX=1 + xray Ctrl+Alt+F12 (CaptureNextFrame -> $runDir)..." -ForegroundColor Cyan
            }
            $worldReady = Wait-ForWorld -Proc $proc -LogPath $stderrLog -TimeoutSeconds 360
            $earlyPasses = Get-ChildItem -LiteralPath $runDir -Recurse -Filter "passes.json" -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
            if (-not $worldReady -and -not $earlyPasses) {
                Write-DiagnosticTail -Label "pix-xray" -Paths @($stderrLog, $stdoutLog)
                throw "larp.exe did not enter world before Release PIX .wpix capture."
            }
            if (-not $effectiveXrayFrame) {
                if ($tourMode) {
                    Write-Host "[buttercream-profile] Tour active ($Tour): waiting 8s for initial city teleport..."
                    Start-Sleep -Seconds 8
                } else {
                    Start-Sleep -Seconds 3
                    Append-Pad ("hold={0} rx=0.65" -f 15)
                }
                $null = Focus-LarpForPresentMon $proc
                Write-Host "[buttercream-profile] Sending Ctrl+Alt+F12 to PID $($proc.Id) to arm Release xray + WinPixGpuCapturer CaptureNextFrame..." -ForegroundColor Cyan
                try { [LarpWinShow]::SendCtrlAltF12($proc.Id) } catch { Write-Warning "SendCtrlAltF12 failed: $_" }
            }
            $swPix = [System.Diagnostics.Stopwatch]::StartNew()
            $passesJsonFile = $null
            $wpixFile = $null
            $lastWpixBytes = -1L
            $stableTicks = 0
            $hotkeyRetries = 0
            $nextRetryS = 4.0
            while ($swPix.Elapsed.TotalSeconds -lt $pixXrayTimeoutSec) {
                if (-not $passesJsonFile) {
                    $passesJsonFile = Get-ChildItem -LiteralPath $runDir -Recurse -Filter "passes.json" -File -ErrorAction SilentlyContinue |
                        Where-Object { $_.Length -gt 0 } |
                        Sort-Object LastWriteTimeUtc -Descending |
                        Select-Object -First 1
                }
                if (-not $passesJsonFile -and -not $effectiveXrayFrame -and -not $proc.HasExited -and $hotkeyRetries -lt 3 -and $swPix.Elapsed.TotalSeconds -ge $nextRetryS) {
                    $hotkeyRetries++
                    Write-Host "[buttercream-profile] Retrying Ctrl+Alt+F12 xray trigger ($hotkeyRetries/3)..." -ForegroundColor Yellow
                    $null = Focus-LarpForPresentMon $proc
                    try { [LarpWinShow]::SendCtrlAltF12($proc.Id) } catch {}
                    $nextRetryS = $swPix.Elapsed.TotalSeconds + 4.0
                }
                $wpixCand = Get-ChildItem -LiteralPath $runDir -Recurse -Filter "*.wpix" -File -ErrorAction SilentlyContinue |
                    Sort-Object LastWriteTimeUtc -Descending |
                    Select-Object -First 1
                if ($wpixCand -and $wpixCand.Length -gt 0) {
                    if ($wpixCand.Length -eq $lastWpixBytes) {
                        $stableTicks++
                    } else {
                        $lastWpixBytes = $wpixCand.Length
                        $stableTicks = 0
                    }
                    if ($passesJsonFile -and $stableTicks -ge 2) {
                        $wpixFile = $wpixCand
                        break
                    }
                }
                if ($proc.HasExited) {
                    if ($wpixCand -and $wpixCand.Length -gt 0) { $wpixFile = $wpixCand }
                    break
                }
                Start-Sleep -Seconds 1
            }
            try { if (-not $proc.HasExited) { $proc.CloseMainWindow() | Out-Null; $null = $proc.WaitForExit(8000) } } catch {}
            try { if (-not $proc.HasExited) { $proc.Kill(); $null = $proc.WaitForExit(3000) } } catch {}
            $proc = $null

            if (-not $passesJsonFile) {
                $passesJsonFile = Get-ChildItem -LiteralPath $runDir -Recurse -Filter "passes.json" -File -ErrorAction SilentlyContinue |
                    Where-Object { $_.Length -gt 0 } |
                    Sort-Object LastWriteTimeUtc -Descending |
                    Select-Object -First 1
            }
            if (-not $wpixFile) {
                $wpixFile = Get-ChildItem -LiteralPath $runDir -Recurse -Filter "*.wpix" -File -ErrorAction SilentlyContinue |
                    Where-Object { $_.Length -gt 0 } |
                    Sort-Object LastWriteTimeUtc -Descending |
                    Select-Object -First 1
            }
            $manifest = $null
            if ($passesJsonFile) {
                try { $manifest = Get-Content -LiteralPath $passesJsonFile.FullName -Raw -Encoding UTF8 | ConvertFrom-Json } catch {}
            }
            if (-not $passesJsonFile -or -not $manifest -or -not [bool]$manifest.wpix_triggered -or -not $wpixFile -or $wpixFile.Length -le 0) {
                $note = if ($manifest -and $manifest.wpix_note) { $manifest.wpix_note } else { "no passes.json / .wpix emitted" }
                Write-DiagnosticTail -Label "pix-xray" -Paths @($stderrLog, $stdoutLog)
                throw "Release PIX xray .wpix capture failed (passes_json=$([bool]$passesJsonFile), wpix_triggered=$(if ($manifest) { $manifest.wpix_triggered } else { 'n/a' }), wpix=$(if ($wpixFile) { $wpixFile.FullName } else { 'missing' }), note=$note)."
            }
            $wpixMb = [Math]::Round($wpixFile.Length / 1MB, 2)
            $pixSummary = @(
                "# Microsoft PIX Release GPU Capture ($Mode / $Label)",
                "",
                "- **Method:** Native Release ``LARP_PIX=1`` + ``xray.rs`` ``CaptureNextFrame`` (PIX 2612.02)",
                "- **Capture File:** ``$($wpixFile.FullName)`` (**$wpixMb MB**)",
                "- **Manifest:** ``$($passesJsonFile.FullName)``",
                "- **Frame:** ``$($manifest.frame)`` | **PIX Loaded:** ``$($manifest.pix_capturer_loaded)`` | **Triggered:** ``$($manifest.wpix_triggered)``",
                "- **Note:** ``$($manifest.wpix_note)``",
                "- **Passes / Snapshots:** ``$(@($manifest.passes).Count)`` passes, ``$(@($manifest.snapshots).Count)`` PNG snapshots"
            )
            [System.IO.File]::WriteAllText($summaryMd, ($pixSummary -join "`r`n") + "`r`n", (New-Object System.Text.UTF8Encoding($false)))
            Write-Host "[buttercream-profile] Release PIX .wpix capture saved: $($wpixFile.FullName) ($wpixMb MB; $($manifest.wpix_note))" -ForegroundColor Green
        } elseif ($usePixToolGpu) {
            if (-not $inv.Tools.pixtool) {
                throw "Microsoft PIX (pixtool.exe) is not installed. Run $workspaceRoot\tools\Install-Profiling-Tools-Admin.cmd (as Admin) or use default -PixCapture gpu (LARP_PIX=1 + xray.rs)."
            }
            $shortGame = (New-Object -ComObject Scripting.FileSystemObject).GetFile($gameExe).ShortPath
            $pixLarpArgs = (@("run", $shortGame, "--execute") + $consoleArgs) -join " "
            $padJob = Start-PadFeederJob -PadPath $padFile -TotalSeconds ([Math]::Max(120, $DelaySeconds + $DurationSeconds)) -MenuOnly:$tourMode
            $pixLog = Join-Path $runDir "pixtool.log"
            $pixArgStr = "launch `"$exePath`" --command-line=`"$pixLarpArgs`" --working-directory=`"$binDir`" programmatic-capture save-capture `"$wpix`""
            Write-Host "[buttercream-profile] Launching under pixtool.exe GPU programmatic-capture (in-world frame $CaptureAfterFrames -> $wpix)..." -ForegroundColor Cyan
            $pixProc = Start-Process -FilePath $inv.Tools.pixtool -ArgumentList $pixArgStr -NoNewWindow -RedirectStandardOutput $pixLog -RedirectStandardError $stderrLog -PassThru
            $pixProc.WaitForExit()
            if (Test-Path -LiteralPath $pixLog) { Get-Content -LiteralPath $pixLog }
            if (-not (Test-NonEmptyOutputFile $wpix)) {
                Write-DiagnosticTail -Label "pixtool-gpu" -Paths @($pixLog, $stderrLog, $stdoutLog)
                throw "pixtool.exe programmatic-capture failed to produce non-empty $wpix (exit $($pixProc.ExitCode))."
            }
            Write-Host "[buttercream-profile] PIX GPU capture saved to $wpix ($([Math]::Round((Get-Item -LiteralPath $wpix).Length / 1MB, 2)) MB)" -ForegroundColor Green
        } else {
            if (-not $inv.Tools.pixtool) {
                throw "Microsoft PIX (pixtool.exe) is not installed. Run $workspaceRoot\tools\Install-Profiling-Tools-Admin.cmd (as Admin) or download from https://devblogs.microsoft.com/pix/download/"
            }
            $pixLog = Join-Path $runDir "pixtool.log"
            $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -WindowStyle Normal -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
            Write-Host "[buttercream-profile] Waiting for world entry before attaching PIX Timing Capture (${durMs} ms)..." -ForegroundColor Cyan
            if (-not (Wait-ForWorld -Proc $proc -LogPath $stderrLog -TimeoutSeconds 360)) {
                Write-DiagnosticTail -Label "pix-timing" -Paths @($stderrLog, $stdoutLog)
                throw "larp.exe did not enter world before PIX timing capture."
            }
            if ($tourMode) {
                Write-Host "[buttercream-profile] Tour active ($Tour): waiting 8s for initial city teleport..."
                Start-Sleep -Seconds 8
            } else {
                Start-Sleep -Seconds 3
                Append-Pad ("hold={0} rx=0.65" -f ($DurationSeconds + 2))
            }
            Write-Host "[buttercream-profile] Attaching pixtool to PID $($proc.Id) for ${durMs} ms timing capture -> $wpix" -ForegroundColor Cyan
            $oldEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            & $inv.Tools.pixtool attach "$($proc.Id)" take-new-timing-capture $wpix "--duration=$durMs" 2>&1 | Tee-Object -FilePath $pixLog
            $pixTimingExit = $LASTEXITCODE
            $ErrorActionPreference = $oldEap
            try { if (-not $proc.HasExited) { $proc.CloseMainWindow() | Out-Null; Start-Sleep -Seconds 2 } } catch {}
            try { if (-not $proc.HasExited) { $proc.Kill() } } catch {}
            $proc = $null
            if (-not (Test-NonEmptyOutputFile $wpix)) {
                Write-DiagnosticTail -Label "pix-timing" -Paths @($pixLog, $stderrLog, $stdoutLog)
                throw "PIX timing capture failed to produce non-empty $wpix (pixtool exit $pixTimingExit)."
            }
            $wpixMb = [Math]::Round((Get-Item -LiteralPath $wpix).Length / 1MB, 2)
            $pixTimingSummary = @(
                "# Microsoft PIX Timing Capture ($Mode / $Label)",
                "",
                "- **Method:** ``pixtool.exe attach`` + ``LARP_PIX=1`` (``WinPixTimingCapturer.dll``)",
                "- **Capture File:** ``$wpix`` (**$wpixMb MB**)",
                "- **Duration:** ``${durMs} ms``"
            )
            [System.IO.File]::WriteAllText($summaryMd, ($pixTimingSummary -join "`r`n") + "`r`n", (New-Object System.Text.UTF8Encoding($false)))
            Write-Host "[buttercream-profile] PIX timing capture saved to $wpix ($wpixMb MB)" -ForegroundColor Green
        }
    }
    elseif ($selectedTool -eq "presentmon") {
        if (-not $inv.Tools.presentmon) {
            throw "Intel PresentMon (PresentMon.exe) is not installed. Expected under $workspaceRoot\tools\presentmon-2.6.1\."
        }
        if (-not $inv.IsAdmin) {
            Write-Warning "Live PresentMon ETW capture normally requires Administrator privileges (or membership in 'Performance Log Users'). If capture fails, re-run from an Admin shell or use -Tool etw."
        }
        $pmCsv = Join-Path $runDir "presentmon.csv"
        $pmLog = Join-Path $runDir "presentmon_cli.log"
        $pmRc = -1
        for ($attempt = 1; $attempt -le 2; $attempt++) {
            if ($attempt -gt 1) {
                Write-Warning "[buttercream-profile] Retrying PresentMon capture (attempt $attempt/2)..."
                if (Test-Path -LiteralPath $pmCsv) { Remove-Item -LiteralPath $pmCsv -Force -ErrorAction SilentlyContinue }
                Backup-AttemptLogs -Paths @($pmLog, $stderrLog, $stdoutLog) -Attempt ($attempt - 1)
                "" | Set-Content -LiteralPath $padFile -Encoding ASCII
                Start-Sleep -Seconds 2
            }
            $pmFail = $null
            $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -WindowStyle Normal -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
            Write-Host "[buttercream-profile] Waiting for world entry before starting PresentMon v2.6 capture (attempt $attempt/2)..."
            if (-not (Wait-ForWorld -Proc $proc -LogPath $stderrLog)) {
                $pmFail = "larp.exe did not enter world before PresentMon capture window"
            } else {
                if ($tourMode) {
                    Write-Host "[buttercream-profile] Tour active ($Tour): waiting 6s for initial scene transition..."
                    Start-Sleep -Seconds 6
                } else {
                    Start-Sleep -Seconds 3
                    Append-Pad ("hold={0} rx=0.65" -f ($DurationSeconds + 2))
                }
                $null = Focus-LarpForPresentMon $proc
                Write-Host "[buttercream-profile] Capturing PresentMon v2.6 WDDM/DWM display pacing for ${DurationSeconds}s -> $pmCsv" -ForegroundColor Cyan
                $oldEap = $ErrorActionPreference
                try {
                    $ErrorActionPreference = "Continue"
                    & $inv.Tools.presentmon --process_name larp.exe --output_file $pmCsv --timed $DurationSeconds --terminate_after_timed --no_console_stats --v2_metrics --stop_existing_session 2>&1 | Tee-Object -FilePath $pmLog
                    $pmRc = $LASTEXITCODE
                } finally {
                    $ErrorActionPreference = $oldEap
                }
                Write-Host "[buttercream-profile] PresentMon attempt $attempt/2 finished (exit $pmRc)."
            }
            try { if ($proc -and -not $proc.HasExited) { $proc.CloseMainWindow() | Out-Null; Start-Sleep -Seconds 2 } } catch {}
            try { if ($proc -and -not $proc.HasExited) { $proc.Kill() } } catch {}
            $proc = $null

            if (-not $pmFail -and (Test-CsvHasDataRows $pmCsv)) {
                Invoke-Analyzer @("--title", "PresentMon Display-Pacing Profile ($Mode / $Label)", "--presentmon-csv", $pmCsv, "--out", $summaryMd)
                break
            }
            if (-not $pmFail) {
                $pmFail = if (-not (Test-Path -LiteralPath $pmCsv)) { "missing $pmCsv" } elseif ((Get-Item -LiteralPath $pmCsv).Length -eq 0) { "0-byte $pmCsv" } else { "header-only $pmCsv" }
            }
            Write-Warning "[buttercream-profile] PresentMon validation failed on attempt $attempt/2 ($pmFail, exit $pmRc)."
            Write-DiagnosticTail -Label "presentmon (attempt $attempt/2)" -Paths @($pmLog, $stderrLog, $stdoutLog)
            if ($attempt -ge 2) {
                throw "PresentMon failed to produce valid CSV with data rows ($pmCsv) after 2 attempts ($pmFail, last exit $pmRc). Check $pmLog"
            }
        }
    }
    elseif ($selectedTool -eq "uprof") {
        if (-not $inv.Tools.uprof) {
            throw "AMD uProf (AMDuProfCLI.exe) is not installed. Download AMDuProf-6.x.exe from https://www.amd.com/en/developer/uprof.html and run $workspaceRoot\tools\Install-Profiling-Tools-Admin.cmd (as Admin)."
        }
        if (-not $inv.IsAdmin) {
            throw "AMD uProf hardware PMC profiling requires an Administrator shell (for the AMDuProfSys kernel driver)."
        }
        $uprofOut = Join-Path $runDir "uprof"
        $uprofLog = Join-Path $runDir "uprof_cli.log"
        $uprofReportLog = Join-Path $runDir "uprof_report.log"
        for ($attempt = 1; $attempt -le 2; $attempt++) {
            if ($attempt -gt 1) {
                Write-Warning "[buttercream-profile] Retrying AMD uProf capture (attempt $attempt/2)..."
                if (Test-Path -LiteralPath $uprofOut) { Remove-Item -LiteralPath $uprofOut -Recurse -Force -ErrorAction SilentlyContinue }
                Backup-AttemptLogs -Paths @($uprofLog, $uprofReportLog, $stderrLog, $stdoutLog) -Attempt ($attempt - 1)
                "" | Set-Content -LiteralPath $padFile -Encoding ASCII
                Start-Sleep -Seconds 2
            }
            New-Item -ItemType Directory -Path $uprofOut -Force | Out-Null
            $uprofFail = $null
            $uprofCsv = $null
            $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -WindowStyle Normal -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
            Write-Host "[buttercream-profile] Waiting for world entry before attaching AMD uProf ($UProfConfig PMCs, attempt $attempt/2)..."
            if (-not (Wait-ForWorld -Proc $proc -LogPath $stderrLog)) {
                $uprofFail = "larp.exe did not enter world before AMD uProf capture window"
            } else {
                if ($tourMode) {
                    Write-Host "[buttercream-profile] Tour active ($Tour): waiting 6s for initial scene transition..."
                    Start-Sleep -Seconds 6
                } else {
                    Start-Sleep -Seconds 3
                    Append-Pad ("hold={0} rx=0.65" -f ($DurationSeconds + 2))
                }
                Write-Host "[buttercream-profile] Attaching AMD uProf ($UProfConfig PMCs) to PID $($proc.Id) for ${DurationSeconds}s..." -ForegroundColor Cyan
                $uprofArgs = @(
                    "collect",
                    "--config", $UProfConfig,
                    "-p", "$($proc.Id)",
                    "--duration", "$DurationSeconds",
                    "--output-dir", $uprofOut
                )
                $oldEap = $ErrorActionPreference
                try {
                    $ErrorActionPreference = "Continue"
                    & $inv.Tools.uprof @uprofArgs 2>&1 | Tee-Object -FilePath $uprofLog
                    $uprofCollectRc = $LASTEXITCODE
                } finally {
                    $ErrorActionPreference = $oldEap
                }
                try { if ($proc -and -not $proc.HasExited) { $proc.CloseMainWindow() | Out-Null; Start-Sleep -Seconds 2 } } catch {}
                try { if ($proc -and -not $proc.HasExited) { $proc.Kill() } } catch {}
                $proc = $null

                $sessionDir = Get-ChildItem -LiteralPath $uprofOut -Directory -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
                if (-not $sessionDir) {
                    $uprofFail = "no uProf session directory produced (collect exit $uprofCollectRc)"
                } else {
                    Write-Host "[buttercream-profile] Generating AMD uProf CSV report from $($sessionDir.FullName) (cutoff=$UProfCutoff)..."
                    $oldEap = $ErrorActionPreference
                    try {
                        $ErrorActionPreference = "Continue"
                        & $inv.Tools.uprof report --input-dir $sessionDir.FullName --symbol-path $binDir --show-percentage --cutoff $UProfCutoff --report-output $uprofOut *> $uprofReportLog
                        $uprofReportRc = $LASTEXITCODE
                    } finally {
                        $ErrorActionPreference = $oldEap
                    }
                    $reportCsvPath = Join-Path $uprofOut "report.csv"
                    $uprofCsv = if (Test-Path -LiteralPath $reportCsvPath -PathType Leaf) {
                        Get-Item -LiteralPath $reportCsvPath
                    } else {
                        Get-ChildItem -LiteralPath $uprofOut -Recurse -Filter "*.csv" -ErrorAction SilentlyContinue | Sort-Object Length -Descending | Select-Object -First 1
                    }
                    if (-not $uprofCsv) {
                        $uprofFail = "missing report.csv (report exit $uprofReportRc)"
                    } elseif ($uprofCsv.Length -eq 0) {
                        $uprofFail = "0-byte $($uprofCsv.Name) (report exit $uprofReportRc)"
                    } elseif (-not (Test-CsvHasDataRows -Path $uprofCsv.FullName -UProfReport)) {
                        $uprofFail = "header-only/no-data $($uprofCsv.Name) (report exit $uprofReportRc)"
                    }
                }
            }
            try { if ($proc -and -not $proc.HasExited) { $proc.CloseMainWindow() | Out-Null; Start-Sleep -Seconds 2 } } catch {}
            try { if ($proc -and -not $proc.HasExited) { $proc.Kill() } } catch {}
            $proc = $null

            if (-not $uprofFail -and $uprofCsv) {
                Invoke-Analyzer @("--title", "AMD uProf $UProfConfig Profile ($Mode / $Label)", "--uprof-csv", $uprofCsv.FullName, "--out", $summaryMd)
                break
            }
            Write-Warning "[buttercream-profile] AMD uProf validation failed on attempt $attempt/2 ($uprofFail)."
            Write-DiagnosticTail -Label "uprof (attempt $attempt/2)" -Paths @($uprofLog, $uprofReportLog, $stderrLog, $stdoutLog)
            if ($attempt -ge 2) {
                throw "AMD uProf failed to produce valid report.csv with data rows after 2 attempts ($uprofFail). Check $uprofLog and $uprofReportLog"
            }
        }
    }
    elseif ($selectedTool -eq "ngfx") {
        if (-not $inv.Tools.ngfx -and -not $inv.Tools.ngfx_ui) {
            throw "NVIDIA Nsight Graphics is not installed. Download from https://developer.nvidia.com/nsight-graphics and run $workspaceRoot\tools\Install-Profiling-Tools-Admin.cmd (as Admin)."
        }
        $ngfxHostDir = Split-Path -Parent $(if ($inv.Tools.ngfx) { $inv.Tools.ngfx } else { $inv.Tools.ngfx_ui })
        $oldQtPlugin = $env:QT_PLUGIN_PATH
        $oldQtPlatform = $env:QT_QPA_PLATFORM_PLUGIN_PATH
        $oldNomadCachedPso = [System.Environment]::GetEnvironmentVariable("NOMAD_D3D12_ENABLE_CACHED_PIPELINE_STATE_SUPPORT", "Process")
        $nomadCachedPso = if ($envMap.ContainsKey("NOMAD_D3D12_ENABLE_CACHED_PIPELINE_STATE_SUPPORT")) {
            $envMap["NOMAD_D3D12_ENABLE_CACHED_PIPELINE_STATE_SUPPORT"]
        } elseif (-not [string]::IsNullOrWhiteSpace($oldNomadCachedPso)) {
            $oldNomadCachedPso
        } else {
            "1"
        }
        $envMap["NOMAD_D3D12_ENABLE_CACHED_PIPELINE_STATE_SUPPORT"] = $nomadCachedPso
        $env:QT_PLUGIN_PATH = Join-Path $ngfxHostDir "Plugins"
        $env:QT_QPA_PLATFORM_PLUGIN_PATH = Join-Path $ngfxHostDir "Plugins\platforms"
        [System.Environment]::SetEnvironmentVariable("NOMAD_D3D12_ENABLE_CACHED_PIPELINE_STATE_SUPPORT", $nomadCachedPso, "Process")
        try {
            if ($NgfxUi -or -not $inv.Tools.ngfx) {
                $uiExe = if ($inv.Tools.ngfx_ui) { $inv.Tools.ngfx_ui } else { $inv.Tools.ngfx }
                Write-Host "[buttercream-profile] Launching NVIDIA Nsight Graphics GUI ($uiExe) with LARP_PIX_MARKERS=1..." -ForegroundColor Cyan
                Write-Host "  Target exe : $exePath"
                Write-Host "  Work dir   : $binDir"
                Write-Host "  Args       : $($larpArgList -join ' ')"
                Write-Host "  Activity   : Choose 'GPU Trace Profiler' for SM occupancy / warp stalls / barrier bubbles / RT core analysis."
                Start-Process -FilePath $uiExe -WorkingDirectory $ngfxHostDir
            } else {
                $shortGame = (New-Object -ComObject Scripting.FileSystemObject).GetFile($gameExe).ShortPath
                $ngfxLarpArgs = (@("run", $shortGame, "--execute") + $consoleArgs) -join " "
                $ngfxEnvParts = @()
                foreach ($k in $envMap.Keys) {
                    $ngfxEnvParts += "$k=$($envMap[$k])"
                }
                $ngfxEnvStr = ($ngfxEnvParts -join "; ") + ";"
                $ngfxArgs = @(
                    "--verbose",
                    "--activity", "GPU Trace Profiler",
                    "--exe", $exePath,
                    "--dir", $binDir,
                    "--args", $ngfxLarpArgs,
                    "--env", $ngfxEnvStr,
                    "--output-dir", $runDir,
                    "--limit-to-frames", "1",
                    "--allocated-event-buffer-memory-kb", "65536",
                    "--set-gpu-clocks", "unaltered",
                    "--disable-collect-shader-pipelines",
                    "--auto-export"
                )
                if ($NgfxHotkey) {
                    $ngfxArgs += @("--start-after-hotkey", "--keep-going")
                    Write-Host "[buttercream-profile] Launching under NVIDIA Nsight Graphics CLI GPU Trace Profiler (hotkey mode)..." -ForegroundColor Cyan
                    Write-Host "  Press F11 in-world to capture a GPU Trace into $runDir." -ForegroundColor White
                } else {
                    $delayMs = [Math]::Max(5000, $DelaySeconds * 1000)
                    $ngfxArgs += @("--start-after-ms", "$delayMs", "--trace-timeout", "120")
                    $padJob = Start-PadFeederJob -PadPath $padFile -TotalSeconds ([Math]::Max(90, $DelaySeconds + 30)) -MenuOnly:$tourMode
                    Write-Host "[buttercream-profile] Launching unattended NVIDIA Nsight Graphics CLI GPU Trace Profiler (start after ${delayMs}ms, 1 frame -> $runDir)..." -ForegroundColor Cyan
                }
                $oldEap = $ErrorActionPreference
                $ErrorActionPreference = "Continue"
                & $inv.Tools.ngfx @ngfxArgs 2>&1 | Tee-Object -FilePath $stderrLog
                $ErrorActionPreference = $oldEap
                Write-Host "[buttercream-profile] GPU Trace captures saved under $runDir (open in $($inv.Tools.ngfx_ui))." -ForegroundColor Green
            }
        } finally {
            $env:QT_PLUGIN_PATH = $oldQtPlugin
            $env:QT_QPA_PLATFORM_PLUGIN_PATH = $oldQtPlatform
            [System.Environment]::SetEnvironmentVariable("NOMAD_D3D12_ENABLE_CACHED_PIPELINE_STATE_SUPPORT", $oldNomadCachedPso, "Process")
        }
    }
    elseif ($selectedTool -eq "renderdoc") {
        if (-not $inv.Tools.renderdoc) {
            throw "RenderDoc (renderdoccmd.exe) is not installed. Expected under $workspaceRoot\tools\renderdoc-1.47\."
        }
        $rdcPrefix = Join-Path $runDir "capture"
        $rdocCacheInfo = if ($envMap.ContainsKey("LARP_CACHE_DIR")) { $envMap["LARP_CACHE_DIR"] } else { $env:LARP_CACHE_DIR }
        $rdocWarmInfo = if ($envMap.ContainsKey("LARP_WARM")) { $envMap["LARP_WARM"] } else { $env:LARP_WARM }
        if ($CaptureAfterFrames -gt 0) {
            $padJob = Start-PadFeederJob -PadPath $padFile -TotalSeconds ([Math]::Max(90, $DelaySeconds + 30)) -MenuOnly:$tourMode
            Write-Host "[buttercream-profile] Launching unattended RenderDoc capture (in-world frame $CaptureAfterFrames, cache=$rdocCacheInfo, LARP_WARM=$rdocWarmInfo -> ${rdcPrefix}_frame*.rdc)..." -ForegroundColor Cyan
        } else {
            Write-Host "[buttercream-profile] Launching under RenderDoc ($($inv.Tools.renderdoc), LARP_PIX_MARKERS=1, isolated -rdoc blob scope, cache=$rdocCacheInfo, LARP_WARM=$rdocWarmInfo)..." -ForegroundColor Cyan
            Write-Host "  Press F12 or PrintScreen in-world to capture a frame -> ${rdcPrefix}_frame*.rdc" -ForegroundColor White
        }
        $rdArgs = @("capture", "-d", $binDir, "-c", $rdcPrefix, "-w", $exePath, "run", $gameExe, "--execute") + $consoleArgs
        $oldEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $inv.Tools.renderdoc @rdArgs 2>&1 | Tee-Object -FilePath $stderrLog
        $ErrorActionPreference = $oldEap
        $qrd = Join-Path (Split-Path -Parent $inv.Tools.renderdoc) "qrenderdoc.exe"
        Write-Host "[buttercream-profile] Captures saved under $runDir (inspect with $qrd)." -ForegroundColor Green
    }
    elseif ($selectedTool -eq "rgp") {
        if (-not $inv.Tools.rds_cli -and -not $inv.Tools.rgp) {
            throw "AMD Radeon Developer Tool Suite (RGP/RMV/RRA/RGA) is not installed. Download from https://gpuopen.com/tools/"
        }
        Write-Host "[buttercream-profile] AMD RDTS detected:"
        Write-Host "  RGP     : $($inv.Tools.rgp)"
        Write-Host "  RDS CLI : $($inv.Tools.rds_cli)"
        Write-Host "  RMV     : $($inv.Tools.rmv)"
        Write-Host "  RRA     : $($inv.Tools.rra)"
        Write-Host "  Start RadeonDeveloperPanel / RadeonDeveloperServiceCLI, enable RGP/RMV/RRA profiling, then launch $exePath and press Ctrl+Shift+C in-world."
    }

    if (Test-Path -LiteralPath $summaryMd) {
        Write-Host ""
        Write-Host "=== PROFILE SUMMARY ($summaryMd) ==="
        Get-Content -LiteralPath $summaryMd | Select-Object -First 60 | ForEach-Object { Write-Host $_ }
    }
}
finally {
    if ($wprActive -and $inv.Tools.wpr) {
        try { & $inv.Tools.wpr -cancel *> $null } catch {}
    }
    if ($padJob) {
        try { Stop-Job $padJob -ErrorAction SilentlyContinue; Remove-Job $padJob -Force -ErrorAction SilentlyContinue } catch {}
    }
    if ($gpuProc) {
        try { if (-not $gpuProc.HasExited) { $gpuProc.Kill() } } catch {}
    }
    if ($tracyProc) {
        try { if (-not $tracyProc.HasExited) { $tracyProc.Kill() } } catch {}
    }
    if ($proc) {
        try { if (-not $proc.HasExited) { $proc.Kill() } } catch {}
    }
    foreach ($k in $savedEnv.Keys) {
        [System.Environment]::SetEnvironmentVariable($k, $savedEnv[$k], "Process")
    }
}
