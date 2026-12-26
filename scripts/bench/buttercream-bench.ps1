<#
.SYNOPSIS
    Automated hands-free benchmark runner for ButterCream.
    Drives native Xbox controller input via LARP_PAD_FILE, captures exact
    per-frame microsecond intervals (LARP_FRAME_TIMES_FILE) + single-frame
    hitch attribution (LARP_HITCH_MS), and writes reports + cycle_ledger.md
    outside git under $env:BUTTERCREAM_ROOT\runs\buttercreme-bench.

.EXAMPLE
    .\scripts\bench\buttercream-bench.ps1 -Preset counselor-5m -Cycle 1 -Label baseline
    .\scripts\bench\buttercream-bench.ps1 -Preset quick -WarmupSeconds 5 -StandSeconds 10 -MotionSeconds 10 -Cycle 0 -Label smoke
#>
[CmdletBinding()]
param(
    [string]$Preset = "counselor-5m",
    [string]$Tour = "",
    [ValidateSet("release", "diag", "fast-rel", "diag-fast")]
    [string]$Profile = "release",
    [ValidateSet("maxfps", "ultrahighfps", "infgpu", "1440p", "default")]
    [string]$Mode = "maxfps",
    [int]$Cycle = 0,
    [string]$Label = "run",
    [string]$BaselineDir = "",
    [int]$HitchMs = 40,
    [int]$StandSeconds = -1,
    [int]$MotionSeconds = -1,
    [int]$WarmupSeconds = -1,
    [string]$GameDir = $(if ($env:LARP_GAME_DIR) { $env:LARP_GAME_DIR } else { "" }),
    [string]$OutRoot = $(if ($env:BUTTERCREAM_ROOT) { Join-Path $env:BUTTERCREAM_ROOT "runs\buttercreme-bench" } else { Join-Path (Split-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) -Parent) "runs\buttercreme-bench" }),
    [hashtable]$ExtraEnv = @{},
    [string[]]$ExtraArgs = @(),
    [string]$ProfileScene = "",
    [switch]$CaptureWorld
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$binDir = Join-Path $repoRoot "target\$Profile"
$exePath = Join-Path $binDir "larp.exe"
$gameExe = Join-Path $GameDir "game_scarlett_master.exe"
$presetPath = Join-Path $PSScriptRoot "presets\$Preset.json"
$analyzerPath = Join-Path $PSScriptRoot "analyze_run.py"
$tourMode = -not [string]::IsNullOrWhiteSpace($Tour)
$tourPath = ""
if ($tourMode) {
    if (Test-Path -LiteralPath $Tour) {
        $tourPath = (Resolve-Path -LiteralPath $Tour).Path
    } else {
        $named = if ($Tour.EndsWith(".txt")) { $Tour } else { "$Tour.txt" }
        $cand = Join-Path $PSScriptRoot "tours\$named"
        if (-not (Test-Path -LiteralPath $cand)) { throw "Missing tour file: $Tour (checked $cand)" }
        $tourPath = (Resolve-Path -LiteralPath $cand).Path
    }
}

if (-not (Test-Path -LiteralPath $exePath)) { throw "Missing $exePath. Build first." }
# Auto-seed runtime SDK DLLs & shader-replace into fast-rel / diag-fast / diag from target\release if missing
if ($Profile -in @("fast-rel", "diag-fast", "diag")) {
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
if (-not (Test-Path -LiteralPath $gameExe)) { throw "Missing $gameExe." }
if (-not (Test-Path -LiteralPath $presetPath)) { throw "Missing preset $presetPath." }

$cfg = Get-Content -LiteralPath $presetPath -Raw | ConvertFrom-Json
$warmupS = if ($WarmupSeconds -ge 0) { $WarmupSeconds } else { [int]$cfg.warmupSeconds }
$standS = if ($StandSeconds -ge 0) { $StandSeconds } else { [int]$cfg.standSeconds }
$motionS = if ($MotionSeconds -ge 0) { $MotionSeconds } else { [int]$cfg.motionSeconds }
$sampleS = if ($cfg.sampleIntervalSeconds) { [int]$cfg.sampleIntervalSeconds } else { 2 }

$boot = $cfg.boot
$winTimeoutS = [int]$boot.windowTimeoutSeconds
$menuWaitS = [double]$boot.menuInitialWaitSeconds
$menuCtrl = [string]$boot.menuPressControl
$menuHoldS = [double]$boot.menuPressHoldSeconds
$menuRetryS = [double]$boot.menuRetryIntervalSeconds
$worldDraws = [int]$boot.worldDrawsThreshold
$worldTimeoutS = [int]$boot.worldLoadTimeoutSeconds

$gitHead = (git -C $repoRoot rev-parse --short HEAD 2>$null)
if (-not $gitHead) { $gitHead = "unknown" }

$ts = Get-Date -Format "yyyyMMdd-HHmmss"
$safeLabel = ($Label -replace '[^a-zA-Z0-9._-]', '_')
$runTag = if ($tourMode) { "tour-" + ([IO.Path]::GetFileNameWithoutExtension($tourPath) -replace '[^a-zA-Z0-9._-]', '_') } else { $Preset }
$runName = "cycle{0}-{1}-{2}-{3}" -f $Cycle, $runTag, $safeLabel, $ts
$runDir = Join-Path $OutRoot $runName
New-Item -ItemType Directory -Path $runDir -Force | Out-Null

$stdoutLog = Join-Path $runDir "stdout.log"
$stderrLog = Join-Path $runDir "stderr.log"
$logFile = Join-Path $runDir "buttercreme.log"
$padFile = Join-Path $runDir "pad_commands.txt"
$frameCsv = Join-Path $runDir "frame_times.csv"
$samplesCsv = Join-Path $runDir "samples.csv"
$gpuCsv = Join-Path $runDir "gpu_samples.csv"
$phasesJson = Join-Path $runDir "phases.json"

"" | Set-Content -LiteralPath $padFile -Encoding ASCII
"wall_s,phase,private_mb,ws_mb,cpu_s" | Set-Content -LiteralPath $samplesCsv -Encoding ASCII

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

$script:hostRegex = [regex]'larp_gpu::host:\s+([\d.]+)\s+fps,.*?(\d+)\s+draws/frame;.*?\((\d+)\s+being made\)'
$script:ansiRegex = [regex]'\x1b\[[0-9;]*m'

Add-Type -ErrorAction SilentlyContinue @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class LarpBenchWinShow {
    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowTextW(IntPtr hWnd, StringBuilder lpString, int nMaxCount);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    public static IntPtr EnsureVisible(int pid) {
        IntPtr found = IntPtr.Zero;
        EnumWindows((hWnd, lParam) => {
            uint p;
            GetWindowThreadProcessId(hWnd, out p);
            if ((int)p == pid) {
                var sb = new StringBuilder(64);
                GetWindowTextW(hWnd, sb, sb.Capacity);
                if (sb.ToString() == "larp") {
                    if (!IsWindowVisible(hWnd)) {
                        ShowWindow(hWnd, 1); // SW_SHOWNORMAL
                    }
                    SetForegroundWindow(hWnd);
                    found = hWnd;
                    return false;
                }
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }
}
"@
$script:logState = @{
    FirstHostLine = $false
    WorldEntered = $false
    LatestFps = 0.0
    LatestDraws = 0
    LatestMaking = 0
    OutPos = 0L
    ErrPos = 0L
}

function Poll-Logs {
    foreach ($pair in @(@($stderrLog, "ErrPos"), @($stdoutLog, "OutPos"))) {
        $path = $pair[0]
        $key = $pair[1]
        if (-not (Test-Path -LiteralPath $path)) { continue }
        try {
            $fs = [System.IO.File]::Open($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
            $pos = [int64]$script:logState[$key]
            if ($fs.Length -le $pos) { $fs.Dispose(); continue }
            $fs.Seek($pos, [System.IO.SeekOrigin]::Begin) | Out-Null
            $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8, $false)
            $chunk = $sr.ReadToEnd()
            $script:logState[$key] = $fs.Position
            $sr.Dispose()
            $fs.Dispose()
            foreach ($line in ($chunk -split "`r?`n")) {
                if (-not $line) { continue }
                if ($line.IndexOf("draws/frame") -lt 0) { continue }
                $clean = $script:ansiRegex.Replace($line, "")
                $m = $script:hostRegex.Match($clean)
                if ($m.Success) {
                    $script:logState.FirstHostLine = $true
                    $script:logState.LatestFps = [double]$m.Groups[1].Value
                    $draws = [int]$m.Groups[2].Value
                    $making = [int]$m.Groups[3].Value
                    $script:logState.LatestDraws = $draws
                    $script:logState.LatestMaking = $making
                    if ($draws -ge $worldDraws) {
                        $script:logState.WorldEntered = $true
                    }
                }
            }
        } catch {}
    }
}

function Sample-Process($Proc, [System.Diagnostics.Stopwatch]$Sw, [string]$Phase) {
    try {
        $Proc.Refresh()
        if ($Proc.HasExited) { return }
        $priv = [Math]::Round($Proc.PrivateMemorySize64 / 1MB, 1)
        $ws = [Math]::Round($Proc.WorkingSet64 / 1MB, 1)
        $cpu = [Math]::Round($Proc.TotalProcessorTime.TotalSeconds, 2)
        $line = "{0:F2},{1},{2},{3},{4}" -f $Sw.Elapsed.TotalSeconds, $Phase, $priv, $ws, $cpu
        Add-Content -LiteralPath $samplesCsv -Value $line -Encoding ASCII
    } catch {}
}

# Prepare child environment (save and restore on exit)
$envMap = @{
    "LARP_SHADER_REPLACE"   = (Join-Path $binDir "shader-replace")
    "LARP_FSR_PATH"         = (Join-Path $binDir "fsr")
    "LARP_DLSS_PATH"        = $binDir
    "LARP_PAD_FILE"         = $padFile
    "LARP_FRAME_TIMES_FILE" = $frameCsv
    "LARP_HITCH_MS"         = "$HitchMs"
    "LARP_PERF_OVERLAY"     = "1"
    # Prevent auto-armed 5-start DRED breadcrumbs/page-faults from a prior TDR/RenderDoc timeout
    # silently costing ~8% GPU during clean benchmarks (override via -ExtraEnv if diagnosing a TDR).
    "LARP_D3D12_DRED"       = "0"
    # Wait for post-HOLD BG_GFX/BG_COMPUTE PSO compiles to drain before tour measurement starts
    # (override via -ExtraEnv @{ LARP_BENCH_WAIT_BG_PSO = "0" } if testing cold mid-compile overlap).
    "LARP_BENCH_WAIT_BG_PSO" = "1"
}
# Unify default LARP_CACHE_DIR to %LOCALAPPDATA%\larp\cache (matching larp.exe & buttercream-profile.ps1)
# unless the caller already set LARP_CACHE_DIR (or overrides it via -ExtraEnv below).
if ([string]::IsNullOrWhiteSpace($env:LARP_CACHE_DIR) -and -not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
    $envMap["LARP_CACHE_DIR"] = (Join-Path $env:LOCALAPPDATA "larp\cache")
}
if ($Mode -eq "maxfps") {
    $envMap["LARP_RESOLUTION"] = "1280x720"
    $envMap["LARP_FRAME_RATE"] = "1000"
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
    # TEST-ONLY CPU-ceiling mode: keeps RT enabled in reduced mode (RTGI + RT reflections + BVH/TLAS/BLAS ON),
    # drops DLSS internal render scale below 0.333, and trims non-RT GPU pixel cost to expose the CPU cap.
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
if ($Profile -in @("diag", "diag-fast")) {
    $envMap["LARP_LOG"] = "info,larp=debug,larp_hle::modules::audio=info,larp_hle::modules::apu=info"
    $envMap["LARP_CARD_TIMES"] = "1"
    $envMap["LARP_MEM_MAP"] = "0"
} else {
    $envMap["LARP_LOG"] = "info"
}
if ($CaptureWorld) {
    $capDir = Join-Path $runDir "captures"
    New-Item -ItemType Directory -Path $capDir -Force | Out-Null
    $envMap["LARP_CAPTURE"] = $capDir
    $envMap["LARP_CAPTURE_WORLD"] = if ($tourMode) { "checkpoint" } else { "1" }
}
if (-not [string]::IsNullOrWhiteSpace($ProfileScene)) {
    $envMap["LARP_BENCH_PROFILE_SCENE"] = $ProfileScene.Trim()
}
if ($tourMode) {
    $envMap["LARP_BENCH"] = $tourPath
    $envMap["LARP_BENCH_PHASES_OUT"] = $phasesJson
    $envMap["LARP_BENCH_AUTO_EXIT"] = "1"
    $envMap["LARP_SKIP_INTRO"] = "1"
    $envMap["LARP_SKIP_BINK"] = "1"
    $envMap["VIPER_OFF"] = "1"
    $envMap["LARP_NO_MODS"] = "1"
}
foreach ($k in $ExtraEnv.Keys) {
    $envMap[$k] = [string]$ExtraEnv[$k]
}

$savedEnv = @{}
foreach ($k in $envMap.Keys) {
    $savedEnv[$k] = [System.Environment]::GetEnvironmentVariable($k, "Process")
    [System.Environment]::SetEnvironmentVariable($k, $envMap[$k], "Process")
}

$cliArgs = @("run", ('"{0}"' -f $gameExe), "--execute")
if ($Mode -eq "maxfps" -or $Mode -eq "ultrahighfps" -or $Mode -eq "infgpu") {
    $cliArgs += @("--console", "series-s")
} elseif ($Mode -eq "1440p") {
    $cliArgs += @("--console", "series-x")
}
if ($ExtraArgs) {
    $cliArgs += $ExtraArgs
}

Write-Host "[buttercream-bench] Starting $runName (profile=$Profile mode=$Mode hitch=${HitchMs}ms stand=${standS}s motion=${motionS}s)"
Write-Host "[buttercream-bench] Output: $runDir"

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$worldEnteredS = -1.0
$standStartMs = 0L
$standEndMs = 0L
$motionStartMs = 0L
$motionEndMs = 0L
$exitCode = -1
$proc = $null
$gpuProc = $null

try {
    $nvSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
    if ($nvSmi) {
        try {
            $gpuProc = Start-Process -FilePath $nvSmi.Source `
                -ArgumentList "--query-gpu=timestamp,utilization.gpu,clocks.gr,memory.used --format=csv,noheader,nounits -l 1" `
                -RedirectStandardOutput $gpuCsv -NoNewWindow -PassThru
        } catch {}
    }
    $proc = Start-Process -FilePath $exePath -ArgumentList ($cliArgs -join " ") -WorkingDirectory $binDir -WindowStyle Normal -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
    $null = $proc.Handle

    # 1. Wait for startup
    Write-Host "[buttercream-bench] Waiting for game startup..."
    while ($sw.Elapsed.TotalSeconds -lt $winTimeoutS -and -not $proc.HasExited) {
        Poll-Logs
        $proc.Refresh()
        $shown = [IntPtr]::Zero
        try { $shown = [LarpBenchWinShow]::EnsureVisible($proc.Id) } catch {}
        if ($shown -ne [IntPtr]::Zero -or $proc.MainWindowHandle -ne [IntPtr]::Zero -or $script:logState.FirstHostLine) { break }
        Start-Sleep -Milliseconds 250
    }
    if ($proc.HasExited) { throw "larp.exe exited during boot (code=$($proc.ExitCode))" }
    try { $null = [LarpBenchWinShow]::EnsureVisible($proc.Id) } catch {}

    # 2. Wait for startup pipeline prewarm to settle, then press A until draws >= worldDraws
    Write-Host ("[buttercream-bench] Boot detected at {0:F1}s; waiting {1}s before menu input..." -f $sw.Elapsed.TotalSeconds, $menuWaitS)
    $waitUntil = $sw.Elapsed.TotalSeconds + $menuWaitS
    while ($sw.Elapsed.TotalSeconds -lt $waitUntil -and -not $proc.HasExited -and -not $script:logState.WorldEntered) {
        Poll-Logs
        Start-Sleep -Milliseconds 250
    }

    $presses = 0
    $nextPress = $sw.Elapsed.TotalSeconds
    $shownWin = $false
    while (-not $script:logState.WorldEntered -and $sw.Elapsed.TotalSeconds -lt $worldTimeoutS -and -not $proc.HasExited) {
        if (-not $shownWin) {
            try { if ([LarpBenchWinShow]::EnsureVisible($proc.Id) -ne [IntPtr]::Zero) { $shownWin = $true } } catch {}
        }
        Poll-Logs
        if ($script:logState.WorldEntered) { break }
        if ($sw.Elapsed.TotalSeconds -ge $nextPress) {
            if ($script:logState.LatestMaking -gt 0 -and $sw.Elapsed.TotalSeconds -lt 30.0) {
                Write-Host ("[buttercream-bench]   Prewarming pipelines ({0} left) at {1:F1}s..." -f $script:logState.LatestMaking, $sw.Elapsed.TotalSeconds)
            } else {
                $presses++
                Append-Pad ("{0} {1}" -f $menuCtrl, $menuHoldS.ToString("0.###", [System.Globalization.CultureInfo]::InvariantCulture))
                Write-Host ("[buttercream-bench] Press #{0} ({1} {2}s) at {3:F1}s (draws={4}, fps={5:F1}, making={6})" -f $presses, $menuCtrl, $menuHoldS, $sw.Elapsed.TotalSeconds, $script:logState.LatestDraws, $script:logState.LatestFps, $script:logState.LatestMaking)
            }
            $nextPress = $sw.Elapsed.TotalSeconds + $menuRetryS
        }
        Start-Sleep -Milliseconds 250
    }
    if ($proc.HasExited) { throw "larp.exe exited before entering world (code=$($proc.ExitCode))" }
    if (-not $script:logState.WorldEntered) { throw "Timed out waiting for world (draws >= $worldDraws) after ${worldTimeoutS}s (last draws=$($script:logState.LatestDraws))" }

    $worldEnteredS = [Math]::Round($sw.Elapsed.TotalSeconds, 2)
    if ($tourMode) {
        Write-Host ("[buttercream-bench] World entered at {0}s (draws={1}, fps={2:F1})! Handing off to viper_bench tour ({3})..." -f $worldEnteredS, $script:logState.LatestDraws, $script:logState.LatestFps, (Split-Path $tourPath -Leaf))
        $tourDeadline = $sw.Elapsed.TotalSeconds + 900
        $nextTourLog = $sw.Elapsed.TotalSeconds + 15
        while (-not $proc.HasExited -and $sw.Elapsed.TotalSeconds -lt $tourDeadline) {
            Poll-Logs
            Sample-Process $proc $sw "tour"
            if ($sw.Elapsed.TotalSeconds -ge $nextTourLog) {
                Write-Host ("[buttercream-bench]   Tour running ({0:F0}s elapsed, fps={1:F1}, draws={2}, making={3})" -f $sw.Elapsed.TotalSeconds, $script:logState.LatestFps, $script:logState.LatestDraws, $script:logState.LatestMaking)
                $nextTourLog = $sw.Elapsed.TotalSeconds + 15
            }
            Start-Sleep -Seconds $sampleS
        }
        if (-not $proc.HasExited) {
            Write-Host "[buttercream-bench] Tour timed out after 900s; shutting down."
            $proc.Kill()
            $null = $proc.WaitForExit(5000)
        }
        try { $null = $proc.WaitForExit(5000) } catch {}
        $exitCode = $proc.ExitCode
    } else {
        Write-Host ("[buttercream-bench] World entered at {0}s (draws={1}, fps={2:F1})! Starting {3}s warmup..." -f $worldEnteredS, $script:logState.LatestDraws, $script:logState.LatestFps, $warmupS)

        # 3. Warmup phase
        $phaseEnd = $sw.Elapsed.TotalSeconds + $warmupS
        while ($sw.Elapsed.TotalSeconds -lt $phaseEnd -and -not $proc.HasExited) {
            Poll-Logs
            Sample-Process $proc $sw "warmup"
            Start-Sleep -Seconds $sampleS
        }
        if ($proc.HasExited) { throw "larp.exe exited during warmup" }

        # 4. Standing / Counselor phase
        $standWallStart = $sw.Elapsed.TotalSeconds
        $standStartMs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
        Poll-Logs
        Write-Host ("[buttercream-bench] Phase STAND starting ({0}s, unix_ms={1}, fps={2:F1}, draws={3})..." -f $standS, $standStartMs, $script:logState.LatestFps, $script:logState.LatestDraws)

        $nextLog = $sw.Elapsed.TotalSeconds + 30
        $phaseEnd = $standWallStart + $standS
        while ($sw.Elapsed.TotalSeconds -lt $phaseEnd -and -not $proc.HasExited) {
            Poll-Logs
            Sample-Process $proc $sw "stand"
            if ($sw.Elapsed.TotalSeconds -ge $nextLog) {
                $rem = [Math]::Max(0, [int]($phaseEnd - $sw.Elapsed.TotalSeconds))
                Write-Host ("[buttercream-bench]   STAND progress: {0}s left (fps={1:F1}, draws={2}, making={3})" -f $rem, $script:logState.LatestFps, $script:logState.LatestDraws, $script:logState.LatestMaking)
                $nextLog = $sw.Elapsed.TotalSeconds + 30
            }
            $sleepMs = [Math]::Min($sampleS * 1000, [Math]::Max(100, [int](($phaseEnd - $sw.Elapsed.TotalSeconds) * 1000)))
            Start-Sleep -Milliseconds $sleepMs
        }
        if ($proc.HasExited) { throw "larp.exe exited during STAND phase" }

        $standEndMs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()

        # 5. Motion / Boat Drive Chaos phase
        $motionStartMs = $standEndMs + 1
        $motionWallStart = $sw.Elapsed.TotalSeconds
        $motionWallEnd = $motionWallStart + $motionS
        Write-Host ("[buttercream-bench] Phase MOTION (Boat RT + 360 camera) starting ({0}s, unix_ms={1})..." -f $motionS, $motionStartMs)

        Append-Pad "clear"
        $heldTokens = New-Object System.Collections.Generic.List[string]
        if ($cfg.motionHeldControls) {
            foreach ($c in $cfg.motionHeldControls) { $heldTokens.Add([string]$c) }
        }
        if ($heldTokens.Count -gt 0) {
            $holdDur = ($motionS + 3).ToString("0.0", [System.Globalization.CultureInfo]::InvariantCulture)
            Append-Pad ("hold={0} {1}" -f $holdDur, ($heldTokens -join " "))
        }

        $steps = @($cfg.motionSteps)
        $stepIdx = 0
        $lastSample = $sw.Elapsed.TotalSeconds
        while ($sw.Elapsed.TotalSeconds -lt $motionWallEnd -and -not $proc.HasExited) {
            $st = $steps[$stepIdx % $steps.Count]
            $stepIdx++
            $remS = $motionWallEnd - $sw.Elapsed.TotalSeconds
            if ($remS -le 0.05) { break }
            $hold = [Math]::Min([double]$st.holdSeconds, $remS)
            $inv = [System.Globalization.CultureInfo]::InvariantCulture
            $parts = New-Object System.Collections.Generic.List[string]
            $parts.Add(("hold={0}" -f $hold.ToString("0.###", $inv)))
            foreach ($h in $heldTokens) { $parts.Add($h) }
            if ($null -ne $st.lx) { $parts.Add(("lx={0}" -f ([double]$st.lx).ToString("0.###", $inv))) }
            if ($null -ne $st.ly) { $parts.Add(("ly={0}" -f ([double]$st.ly).ToString("0.###", $inv))) }
            if ($null -ne $st.rx) { $parts.Add(("rx={0}" -f ([double]$st.rx).ToString("0.###", $inv))) }
            if ($null -ne $st.ry) { $parts.Add(("ry={0}" -f ([double]$st.ry).ToString("0.###", $inv))) }
            if ($null -ne $st.lt) { $parts.Add(("lt={0}" -f ([double]$st.lt).ToString("0.###", $inv))) }
            if ($null -ne $st.rt) { $parts.Add(("rt={0}" -f ([double]$st.rt).ToString("0.###", $inv))) }
            if ($st.btn) { $parts.Add(("btn={0}" -f [string]$st.btn)) }
            Append-Pad ($parts -join " ")

            $stepEnd = $sw.Elapsed.TotalSeconds + $hold
            while ($sw.Elapsed.TotalSeconds -lt $stepEnd -and -not $proc.HasExited) {
                if (($sw.Elapsed.TotalSeconds - $lastSample) -ge $sampleS) {
                    Poll-Logs
                    Sample-Process $proc $sw "motion"
                    $lastSample = $sw.Elapsed.TotalSeconds
                }
                Start-Sleep -Milliseconds 150
            }
            if ($st.pauseAfterSeconds -and $st.pauseAfterSeconds -gt 0 -and -not $proc.HasExited) {
                $pause = [Math]::Min([double]$st.pauseAfterSeconds, [Math]::Max(0, $motionWallEnd - $sw.Elapsed.TotalSeconds))
                if ($pause -gt 0) { Start-Sleep -Milliseconds ([int]($pause * 1000)) }
            }
        }
        Append-Pad "clear"
        $motionEndMs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
        Write-Host ("[buttercream-bench] Phase MOTION complete at unix_ms={0}. Waiting 5.5s for final frame_times flush..." -f $motionEndMs)
        Start-Sleep -Milliseconds 5500

        # 6. Clean shutdown
        Write-Host "[buttercream-bench] Requesting clean shutdown..."
        if (-not $proc.HasExited) {
            $null = $proc.CloseMainWindow()
            if (-not $proc.WaitForExit(10000)) {
                Write-Host "[buttercream-bench] Process still open after 10s; terminating cleanly."
                $proc.Kill()
                $null = $proc.WaitForExit(5000)
            }
        }
        try { $null = $proc.WaitForExit(5000) } catch {}
        $exitCode = $proc.ExitCode
    }
}
finally {
    if ($gpuProc -and -not $gpuProc.HasExited) {
        try { $gpuProc.Kill(); $gpuProc.WaitForExit(2000) | Out-Null } catch {}
    }
    if ($proc -and -not $proc.HasExited) {
        try { $proc.Kill(); $proc.WaitForExit(3000) | Out-Null } catch {}
    }
    foreach ($k in $savedEnv.Keys) {
        [System.Environment]::SetEnvironmentVariable($k, $savedEnv[$k], "Process")
    }
    if ($proc) {
        try { $proc.WaitForExit(5000) | Out-Null } catch {}
    }
    Start-Sleep -Milliseconds 600
    # Combine stdout + stderr cleanly into buttercreme.log (ReadWrite share avoids transient handle hold)
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $outStream = New-Object System.IO.StreamWriter($logFile, $false, $utf8)
    try {
        foreach ($src in @($stdoutLog, $stderrLog)) {
            if (Test-Path -LiteralPath $src) {
                $fsIn = [System.IO.File]::Open($src, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
                $sr = New-Object System.IO.StreamReader($fsIn, [System.Text.Encoding]::UTF8, $true)
                try {
                    while ($null -ne ($ln = $sr.ReadLine())) { $outStream.WriteLine($ln) }
                } finally {
                    $sr.Dispose()
                    $fsIn.Dispose()
                }
            }
        }
    } finally { $outStream.Dispose() }
}

$tourHadPhases = $tourMode -and (Test-Path -LiteralPath $phasesJson)
if ($tourHadPhases) {
    # Enrich host-written tour-v1 phases.json with harness run metadata.
    $tourObj = Get-Content -LiteralPath $phasesJson -Raw | ConvertFrom-Json
    $tourObj | Add-Member -NotePropertyName "run_name" -NotePropertyValue $runName -Force
    $tourObj | Add-Member -NotePropertyName "cycle" -NotePropertyValue $Cycle -Force
    $tourObj | Add-Member -NotePropertyName "label" -NotePropertyValue $Label -Force
    $tourObj | Add-Member -NotePropertyName "preset" -NotePropertyValue $runTag -Force
    $tourObj | Add-Member -NotePropertyName "profile" -NotePropertyValue $Profile -Force
    $tourObj | Add-Member -NotePropertyName "mode" -NotePropertyValue $Mode -Force
    $tourObj | Add-Member -NotePropertyName "git_head" -NotePropertyValue $gitHead -Force
    $tourObj | Add-Member -NotePropertyName "exit_code" -NotePropertyValue $exitCode -Force
    $tourObj | Add-Member -NotePropertyName "world_entered_s" -NotePropertyValue $worldEnteredS -Force
    $tourObj | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $phasesJson -Encoding UTF8
} else {
    $phasesObj = [ordered]@{
        run_name = $runName
        cycle = $Cycle
        label = $Label
        preset = $runTag
        profile = $Profile
        mode = $Mode
        git_head = $gitHead
        exit_code = $exitCode
        world_entered_s = $worldEnteredS
        warmup_s = $warmupS
        stand_s = $standS
        motion_s = $motionS
        stand_start_ms = $standStartMs
        stand_end_ms = $standEndMs
        motion_start_ms = $motionStartMs
        motion_end_ms = $motionEndMs
    }
    $phasesObj | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $phasesJson -Encoding UTF8
}

$pyArgs = @($analyzerPath, "--run-dir", $runDir, "--out-root", $OutRoot)
if ($BaselineDir) {
    $pyArgs += @("--baseline-dir", $BaselineDir)
}
& python @pyArgs
if ($LASTEXITCODE -ne 0) {
    throw "analyze_run.py failed with code $LASTEXITCODE"
}
if ($tourMode -and (-not $tourHadPhases -or ($null -ne $exitCode -and $exitCode -ne 0))) {
    throw "Tour run failed/incomplete (exit_code=$exitCode, phases_written=$tourHadPhases). See $stderrLog"
}
