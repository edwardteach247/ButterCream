<#
.SYNOPSIS
    Automated profile-first diagnostic harness for ButterCreme.
    Auto-discovers installed CPU/GPU profilers (Nsight Systems, Windows ETW/WPR/xperf,
    Tracy, Built-in CardTimes/Diag, Microsoft PIX, AMD RDTS/RGP/RMV/RRA/uProf, RenderDoc),
    drives hands-free gameplay, captures traces, and produces an agent-ready
    `profile_summary.md` under `C:\projects\GTAVI CL\runs\buttercreme-profiles`.

.EXAMPLE
    # Show all installed vs missing profilers on this PC
    .\scripts\profile\buttercreme-profile.ps1 -Tool inventory

    # Auto-pick best profiler for Release MaxFPS (CPU/D3D12 bottleneck)
    .\scripts\profile\buttercreme-profile.ps1 -Tool auto -Mode maxfps -Label cpu-check

    # NVIDIA Nsight Systems trace (DX12 + GPU workloads; run elevated for CPU stacks + WDDM VRAM)
    .\scripts\profile\buttercreme-profile.ps1 -Tool nsys -Mode maxfps -DelaySeconds 55 -DurationSeconds 20 -Label maxfps-nsys

    # Built-in GPU pass ranking + lock attribution (works non-elevated on NVIDIA & AMD)
    .\scripts\profile\buttercreme-profile.ps1 -Tool cardtimes -Mode 1440p -DurationSeconds 30 -Label gpu-1440p

    # Windows ETW CPU+GPU sampling (requires Administrator shell)
    .\scripts\profile\buttercreme-profile.ps1 -Tool etw -Mode maxfps -DurationSeconds 20 -Label cpu-etw

    # Tracy client launch (+ auto tracy-capture/csvexport if installed)
    .\scripts\profile\buttercreme-profile.ps1 -Tool tracy -Mode maxfps -DurationSeconds 20 -Label tracy-run
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "inventory", "nsys", "etw", "cardtimes", "tracy", "pix", "rgp")]
    [string]$Tool = "inventory",
    [ValidateSet("maxfps", "1440p", "default")]
    [string]$Mode = "maxfps",
    [ValidateSet("release", "diag", "tracy")]
    [string]$Profile = "release",
    [string]$Label = "profile",
    [int]$DelaySeconds = 55,
    [int]$DurationSeconds = 20,
    [int]$HitchMs = 40,
    [switch]$TracyFine,
    [string]$GameDir = "C:\projects\GTAVI CL\GTAVI XboxCL\GTA6.Xbox.v1.0.2.1-CYBERLEEK",
    [string]$OutRoot = "C:\projects\GTAVI CL\runs\buttercreme-profiles",
    [hashtable]$ExtraEnv = @{}
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$analyzerPy = Join-Path $PSScriptRoot "analyze_profile.py"
$gameExe = Join-Path $GameDir "game_scarlett_master.exe"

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
        "C:\Tools\Tracy*",
        "C:\Program Files\Tracy*",
        "C:\projects\GTAVI CL\tools\tracy*",
        "$env:USERPROFILE\Downloads\tracy*"
    )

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
        pixtool    = Find-Exe "pixtool.exe" @(
            "C:\Program Files\Microsoft PIX\*\pixtool.exe",
            "$env:LOCALAPPDATA\Programs\Microsoft PIX\*\pixtool.exe"
        )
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
            "C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe"
        )
        renderdoc  = Find-Exe "renderdoccmd.exe" @(
            "C:\Program Files\RenderDoc\renderdoccmd.exe"
        )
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
    Write-Host "=== ButterCreme Profiling Tool Inventory ==="
    Write-Host ("  Elevated (Admin) : {0}" -f $inv.IsAdmin)
    Write-Host ("  GPU Vendor       : {0}" -f $inv.GpuVendor)
    foreach ($g in $inv.Gpus) {
        Write-Host ("  GPU              : {0} (Driver {1})" -f $g.Name, $g.Driver)
    }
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
    foreach ($prof in @("release", "diag", "tracy")) {
        $p = Join-Path $repoRoot "target\$prof\larp.exe"
        $st = if (Test-Path -LiteralPath $p) { "READY" } else { "not built" }
        Write-Host ("    target\{0}\larp.exe : {1}" -f $prof, $st)
    }
    if (-not $inv.IsAdmin) {
        Write-Host ""
        Write-Host "  NOTE: Non-elevated shell. Tracy and CardTimes work without Admin."
        Write-Host "        Run from an Administrator shell to unlock ETW (wpr/xperf) and injection-free nsys (CPU call-stacks + WDDM VRAM + GPU metrics)."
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
        # CPU-bound MaxFPS
        if ($inv.IsAdmin -and $inv.GpuVendor -eq "NVIDIA" -and $inv.Tools.nsys) {
            $selectedTool = "nsys"
        } elseif ($inv.IsAdmin -and $inv.Tools.wpr) {
            $selectedTool = "etw"
        } elseif ($inv.Tools.tracy_cap -and (Test-Path (Join-Path $repoRoot "target\tracy\larp.exe"))) {
            $selectedTool = "tracy"
        } else {
            $selectedTool = "cardtimes"
            Write-Host "[buttercreme-profile] TIP: Run from an Administrator shell to unlock Release CPU call-stack + WDDM tracing (nsys/etw), or install Tracy 0.14.1 for non-elevated Release CPU+GPU zones."
        }
    }
    Write-Host "[buttercreme-profile] Auto-selected tool: $selectedTool (vendor=$($inv.GpuVendor), admin=$($inv.IsAdmin), mode=$Mode)"
}

# Pick build profile matching tool
$effectiveProfile = $Profile
if ($selectedTool -eq "cardtimes") { $effectiveProfile = "diag" }
elseif ($selectedTool -eq "tracy") { $effectiveProfile = "tracy" }

$binDir = Join-Path $repoRoot "target\$effectiveProfile"
$exePath = Join-Path $binDir "larp.exe"
if (-not (Test-Path -LiteralPath $exePath)) {
    $hint = switch ($effectiveProfile) {
        "diag"  { "cargo build --profile diag -p larp --features diagnostics" }
        "tracy" { "cargo build --profile tracy -p larp --features tracy" }
        default { "cargo build --release -p larp" }
    }
    throw "Missing $exePath. Build first: $hint"
}
if (-not (Test-Path -LiteralPath $gameExe)) {
    throw "Missing game executable: $gameExe"
}

$ts = Get-Date -Format "yyyyMMdd-HHmmss"
$safeLabel = ($Label -replace '[^a-zA-Z0-9._-]', '_')
$runDir = Join-Path $OutRoot ("{0}-{1}-{2}-{3}" -f $ts, $selectedTool, $Mode, $safeLabel)
New-Item -ItemType Directory -Path $runDir -Force | Out-Null

$stdoutLog = Join-Path $runDir "stdout.log"
$stderrLog = Join-Path $runDir "stderr.log"
$padFile = Join-Path $runDir "pad_commands.txt"
$frameCsv = Join-Path $runDir "frame_times.csv"
$summaryMd = Join-Path $runDir "profile_summary.md"
"" | Set-Content -LiteralPath $padFile -Encoding ASCII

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

# Build child env
$envMap = @{
    "LARP_SHADER_REPLACE"   = (Join-Path $binDir "shader-replace")
    "LARP_FSR_PATH"         = (Join-Path $binDir "fsr")
    "LARP_DLSS_PATH"        = $binDir
    "LARP_PAD_FILE"         = $padFile
    "LARP_FRAME_TIMES_FILE" = $frameCsv
    "LARP_HITCH_MS"         = "$HitchMs"
    "LARP_PERF_OVERLAY"     = "1"
}
if ($Mode -eq "maxfps") {
    $envMap["LARP_RESOLUTION"] = "1280x720"
    $envMap["LARP_FRAME_RATE"] = "144"
    $envMap["LARP_UPSCALER"] = "dlss"
    $envMap["LARP_UPSCALER_SCALE"] = "0.333"
    $envMap["LARP_REFLEX"] = "off"
} elseif ($Mode -eq "1440p") {
    $envMap["LARP_RESOLUTION"] = "2560x1440"
    $envMap["LARP_FRAME_RATE"] = "144"
    $envMap["LARP_UPSCALER"] = "dlss"
    $envMap["LARP_UPSCALER_SCALE"] = "0.58"
    $envMap["LARP_REFLEX"] = "off"
}
if ($effectiveProfile -eq "diag") {
    $envMap["LARP_LOG"] = "info,larp=debug,larp_hle::modules::audio=info,larp_hle::modules::apu=info"
    $envMap["LARP_CARD_TIMES"] = "1"
    $envMap["LARP_MEM_MAP"] = "0"
} else {
    $envMap["LARP_LOG"] = "info"
}
if ($effectiveProfile -eq "tracy") {
    $envMap["LARP_TRACY_WAIT"] = "15"
    if ($TracyFine) { $envMap["LARP_TRACY_FINE"] = "1" }
}
foreach ($k in $ExtraEnv.Keys) {
    $envMap[$k] = [string]$ExtraEnv[$k]
}

$savedEnv = @{}
foreach ($k in $envMap.Keys) {
    $savedEnv[$k] = [System.Environment]::GetEnvironmentVariable($k, "Process")
    [System.Environment]::SetEnvironmentVariable($k, $envMap[$k], "Process")
}

$consoleArgs = @()
if ($Mode -eq "maxfps") { $consoleArgs = @("--console", "series-s") }
elseif ($Mode -eq "1440p") { $consoleArgs = @("--console", "series-x") }

$larpArgList = @("run", ('"{0}"' -f $gameExe), "--execute") + $consoleArgs

function Start-PadFeederJob {
    param([string]$PadPath, [int]$TotalSeconds)
    return Start-Job -ScriptBlock {
        param($p, $tot)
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
        Start-Sleep -Seconds 15
        # Press A periodically (LARP_PAD_FILE syntax: "<control> <seconds>") to enter world
        for ($i = 0; $i -lt 16; $i++) {
            Add-Line $p "A 0.25"
            Start-Sleep -Seconds 3.5
        }
        # Gentle right-stick orbit in-world so streaming/culling/RT stay active
        $elapsed = 71
        while ($elapsed -lt ($tot + 30)) {
            Add-Line $p "rx=0.65 2.0"
            Start-Sleep -Seconds 2
            $elapsed += 2
        }
    } -ArgumentList $PadPath, $TotalSeconds
}

$script:hostRegex = [regex]'larp_gpu::host:\s+([\d.]+)\s+fps,.*?(\d+)\s+draws/frame;.*?\((\d+)\s+being made\)'
$script:ansiRegex = [regex]'\x1b\[[0-9;]*m'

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

    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSeconds -and -not $Proc.HasExited) {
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
            Write-Host ("[buttercreme-profile] World entered at {0:F1}s (draws={1}, fps={2:F1})!" -f $sw.Elapsed.TotalSeconds, $latestDraws, $latestFps)
            return $true
        }
        if ($firstHost -and $sw.Elapsed.TotalSeconds -ge $nextPress) {
            if ($latestMaking -gt 0) {
                Write-Host ("[buttercreme-profile]   Prewarming pipelines ({0} left) at {1:F1}s..." -f $latestMaking, $sw.Elapsed.TotalSeconds)
            } else {
                $presses++
                Append-Pad "A 0.25"
                Write-Host ("[buttercreme-profile]   Menu press #{0} (A 0.25s) at {1:F1}s (draws={2}, fps={3:F1})" -f $presses, $sw.Elapsed.TotalSeconds, $latestDraws, $latestFps)
            }
            $nextPress = $sw.Elapsed.TotalSeconds + 3.5
        }
        Start-Sleep -Milliseconds 250
    }
    return $false
}

$padJob = $null
$proc = $null
$tracyProc = $null

try {
    Write-Host "[buttercreme-profile] Tool=$selectedTool Profile=$effectiveProfile Mode=$Mode Out=$runDir"

    if ($selectedTool -eq "nsys") {
        if (-not $inv.Tools.nsys) { throw "nsys.exe not found. Install NVIDIA Nsight Systems." }
        if (-not $inv.IsAdmin) {
            throw "nsys requires an Administrator shell for ButterCreme: user-mode DLL injection (--trace=dx12) crashes larp.exe at startup (0xC0000005), so nsys must run injection-free via kernel ETW (--trace=wddm --sample=process-tree --cpuctxsw=process-tree --gpu-metrics-devices=all). Run from an elevated shell, or use -Tool cardtimes / -Tool tracy when non-elevated."
        }
        $nsysBase = Join-Path $runDir "trace"
        $nsysArgs = @(
            "profile",
            "--force-overwrite=true",
            "-o", $nsysBase,
            "--delay=$DelaySeconds",
            "--duration=$DurationSeconds",
            "--kill=true",
            "--trace=wddm",
            "--wddm-memory-trace=true",
            "--sample=process-tree",
            "--cpuctxsw=process-tree",
            "--gpu-metrics-devices=all"
        )
        $nsysArgs += @($exePath, "run", $gameExe, "--execute") + $consoleArgs
        Write-Host "[buttercreme-profile] Elevated injection-free nsys: CPU call-stacks + context switches + WDDM GPU queues/VRAM + hardware GPU metrics."

        $padJob = Start-PadFeederJob -PadPath $padFile -TotalSeconds ($DelaySeconds + $DurationSeconds)
        Push-Location $binDir
        try {
            $oldEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            & $inv.Tools.nsys @nsysArgs *> $stderrLog
            $nsysRc = $LASTEXITCODE
            $ErrorActionPreference = $oldEap
        } finally {
            Pop-Location
        }
        Write-Host "[buttercreme-profile] nsys exited with code $nsysRc"

        $repFile = "$nsysBase.nsys-rep"
        if (Test-Path -LiteralPath $repFile) {
            $sqliteFile = "$nsysBase.sqlite"
            Write-Host "[buttercreme-profile] Exporting SQLite & stats from $repFile..."
            $oldEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            & $inv.Tools.nsys export --type sqlite --force-overwrite=true -o $sqliteFile $repFile *> (Join-Path $runDir "nsys_export.log")
            $statsTxt = Join-Path $runDir "nsys_stats.txt"
            & $inv.Tools.nsys stats --report wddm_queue_sum $repFile *> $statsTxt
            $ErrorActionPreference = $oldEap
            python $analyzerPy --title "Nsight Systems Profile ($Mode / $Label)" --nsys-sqlite $sqliteFile --out $summaryMd
        } else {
            Write-Warning "Expected $repFile was not produced; check $stderrLog"
        }
    }
    elseif ($selectedTool -eq "etw") {
        if (-not $inv.IsAdmin) {
            throw "ETW profiling (wpr/xperf) requires an Administrator PowerShell/CMD shell."
        }
        if (-not $inv.Tools.wpr) { throw "wpr.exe not found." }
        $etlFile = Join-Path $runDir "trace.etl"
        $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
        Write-Host "[buttercreme-profile] Waiting for world entry before starting ETW CPU+GPU trace..."
        if (-not (Wait-ForWorld -Proc $proc -LogPath $stderrLog)) {
            throw "larp.exe did not enter world before ETW trace window."
        }
        Start-Sleep -Seconds 5
        & $inv.Tools.wpr -start CPU -start GPU -filemode
        if ($LASTEXITCODE -ne 0) { throw "wpr -start failed ($LASTEXITCODE)" }
        Write-Host "[buttercreme-profile] Recording ETW in-world for ${DurationSeconds}s..."
        Append-Pad ("hold={0} rx=0.65" -f ($DurationSeconds + 2))
        Start-Sleep -Seconds $DurationSeconds
        & $inv.Tools.wpr -stop $etlFile
        try { if (-not $proc.HasExited) { $proc.Kill() } } catch {}

        if ((Test-Path -LiteralPath $etlFile) -and $inv.Tools.xperf) {
            $xperfTxt = Join-Path $runDir "etw_cpu_summary.txt"
            $env:_NT_SYMBOL_PATH = "$binDir;srv*C:\Symbols*https://msdl.microsoft.com/download/symbols"
            Write-Host "[buttercreme-profile] Symbolicating ETW CPU profile with xperf..."
            & $inv.Tools.xperf -i $etlFile -symbols -o $xperfTxt -a profile -detail 2>&1 | Out-Null
            python $analyzerPy --title "ETW CPU+GPU Profile ($Mode / $Label)" --xperf-txt $xperfTxt --out $summaryMd
        }
    }
    elseif ($selectedTool -eq "cardtimes") {
        $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
        Write-Host "[buttercreme-profile] Waiting for world entry (diag CardTimes)..."
        if (-not (Wait-ForWorld -Proc $proc -LogPath $stderrLog)) {
            Write-Warning "Timed out waiting for world entry; analyzing partial log anyway."
        } else {
            Write-Host "[buttercreme-profile] Capturing in-world CardTimes & lock stats for ${DurationSeconds}s..."
            Append-Pad ("hold={0} rx=0.65" -f ($DurationSeconds + 2))
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            while ($sw.Elapsed.TotalSeconds -lt $DurationSeconds -and -not $proc.HasExited) {
                Start-Sleep -Seconds 1
            }
        }
        try { if (-not $proc.HasExited) { $proc.CloseMainWindow() | Out-Null; Start-Sleep -Seconds 3 } } catch {}
        try { if (-not $proc.HasExited) { $proc.Kill() } } catch {}
        python $analyzerPy --title "Diag GPU Pass & Lock Profile ($Mode / $Label)" --cardtimes-log $stderrLog --out $summaryMd
    }
    elseif ($selectedTool -eq "tracy") {
        $tracyOut = Join-Path $runDir "trace.tracy"
        $tracyCsv = Join-Path $runDir "tracy_zones.csv"
        if ($inv.Tools.tracy_cap) {
            Write-Host "[buttercreme-profile] Starting tracy-capture -> $tracyOut"
            $tracyProc = Start-Process -FilePath $inv.Tools.tracy_cap -ArgumentList "-a 127.0.0.1 -f -s $($DelaySeconds + $DurationSeconds) -o `"$tracyOut`"" -NoNewWindow -PassThru
            $padJob = Start-PadFeederJob -PadPath $padFile -TotalSeconds ($DelaySeconds + $DurationSeconds)
            $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
            $tracyProc.WaitForExit()
            try { if (-not $proc.HasExited) { $proc.Kill() } } catch {}
            if ((Test-Path -LiteralPath $tracyOut) -and $inv.Tools.tracy_csv) {
                & $inv.Tools.tracy_csv $tracyOut | Out-File -FilePath $tracyCsv -Encoding UTF8
                python $analyzerPy --title "Tracy Profile ($Mode / $Label)" --tracy-csv $tracyCsv --out $summaryMd
            }
        } else {
            Write-Host "[buttercreme-profile] tracy-capture.exe not found on PATH (or LARP_TRACY_DIR)."
            Write-Host "  Download Tracy 0.14.1 (matching tracy-client 0.19.0) from https://github.com/wolfpld/tracy/releases"
            Write-Host "  Launching target\tracy\larp.exe now with LARP_TRACY_WAIT=15; connect tracy-profiler to 127.0.0.1:8086."
            $proc = Start-Process -FilePath $exePath -ArgumentList ($larpArgList -join " ") -WorkingDirectory $binDir -PassThru
            $proc.WaitForExit()
        }
    }
    elseif ($selectedTool -eq "pix") {
        if (-not $inv.Tools.pixtool) {
            throw "Microsoft PIX (pixtool.exe) is not installed. Install Microsoft PIX for Windows from https://devblogs.microsoft.com/pix/download/"
        }
        $wpix = Join-Path $runDir "capture.wpix"
        $pixArgs = "launch `"$exePath`" --command-line=`"$($larpArgList -join ' ')`" --working-directory=`"$binDir`" take-capture --frames=3 save-capture `"$wpix`""
        Write-Host "[buttercreme-profile] Launching under PIX: $pixArgs"
        $proc = Start-Process -FilePath $inv.Tools.pixtool -ArgumentList $pixArgs -PassThru
        $proc.WaitForExit()
        Write-Host "[buttercreme-profile] PIX capture saved to $wpix"
    }
    elseif ($selectedTool -eq "rgp") {
        if (-not $inv.Tools.rds_cli -and -not $inv.Tools.rgp) {
            throw "AMD Radeon Developer Tool Suite (RGP/RMV/RRA/RGA) is not installed. Download from https://gpuopen.com/tools/"
        }
        Write-Host "[buttercreme-profile] AMD RDTS detected:"
        Write-Host "  RGP     : $($inv.Tools.rgp)"
        Write-Host "  RDS CLI : $($inv.Tools.rds_cli)"
        Write-Host "  RMV     : $($inv.Tools.rmv)"
        Write-Host "  RRA     : $($inv.Tools.rra)"
        Write-Host "  Start RadeonDeveloperPanel / RadeonDeveloperServiceCLI, enable RGP/RMV/RRA profiling, then launch target\release\larp.exe and press Ctrl+Shift+C in-world."
    }

    if (Test-Path -LiteralPath $summaryMd) {
        Write-Host ""
        Write-Host "=== PROFILE SUMMARY ($summaryMd) ==="
        Get-Content -LiteralPath $summaryMd | Select-Object -First 60 | ForEach-Object { Write-Host $_ }
    }
}
finally {
    if ($padJob) {
        try { Stop-Job $padJob -ErrorAction SilentlyContinue; Remove-Job $padJob -Force -ErrorAction SilentlyContinue } catch {}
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
