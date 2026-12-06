<#
.SYNOPSIS
    Automated hands-free benchmark runner for EdwardTeach-Varp.
    Drives native Xbox controller input via LARP_PAD_FILE, captures exact
    per-frame microsecond intervals (LARP_FRAME_TIMES_FILE) + single-frame
    hitch attribution (LARP_HITCH_MS), and writes reports + cycle_ledger.md
    outside git under C:\projects\GTAVI CL\runs\varp-bench.

.EXAMPLE
    .\scripts\bench\varp-bench.ps1 -Preset counselor-5m -Cycle 1 -Label baseline
    .\scripts\bench\varp-bench.ps1 -Preset quick -Cycle 0 -Label smoke
#>
[CmdletBinding()]
param(
    [string]$Preset = "counselor-5m",
    [ValidateSet("release", "diag")]
    [string]$Profile = "release",
    [ValidateSet("maxfps", "default")]
    [string]$Mode = "maxfps",
    [int]$Cycle = 0,
    [string]$Label = "run",
    [string]$BaselineDir = "",
    [int]$HitchMs = 40,
    [int]$StandSeconds = -1,
    [int]$MotionSeconds = -1,
    [int]$WarmupSeconds = -1,
    [string]$GameDir = "C:\projects\GTAVI CL\GTAVI XboxCL\GTA6.Xbox.v1.0.2.1-CYBERLEEK",
    [string]$OutRoot = "C:\projects\GTAVI CL\runs\varp-bench",
    [hashtable]$ExtraEnv = @{},
    [string[]]$ExtraArgs = @(),
    [switch]$CaptureWorld
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$binDir = Join-Path $repoRoot "target\$Profile"
$exePath = Join-Path $binDir "larp.exe"
$gameExe = Join-Path $GameDir "game_scarlett_master.exe"
$presetPath = Join-Path $PSScriptRoot "presets\$Preset.json"
$analyzerPath = Join-Path $PSScriptRoot "analyze_run.py"

if (-not (Test-Path -LiteralPath $exePath)) { throw "Missing $exePath. Build first." }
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
$menuMaxPresses = [Math]::Max([int]$boot.menuMaxPresses, 24)
$worldDraws = [int]$boot.worldDrawsThreshold
$worldTimeoutS = [int]$boot.worldLoadTimeoutSeconds

$gitHead = (git -C $repoRoot rev-parse --short HEAD 2>$null)
if (-not $gitHead) { $gitHead = "unknown" }

$ts = Get-Date -Format "yyyyMMdd-HHmmss"
$safeLabel = ($Label -replace '[^a-zA-Z0-9._-]', '_')
$runName = "cycle{0}-{1}-{2}-{3}" -f $Cycle, $Preset, $safeLabel, $ts
$runDir = Join-Path $OutRoot $runName
New-Item -ItemType Directory -Path $runDir -Force | Out-Null

$logFile = Join-Path $runDir "varp.log"
$padFile = Join-Path $runDir "pad_commands.txt"
$frameCsv = Join-Path $runDir "frame_times.csv"
$samplesCsv = Join-Path $runDir "samples.csv"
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

function Get-LatestFrameTimeMs {
    if (-not (Test-Path -LiteralPath $frameCsv)) { return 0 }
    try {
        $fs = [System.IO.File]::Open($frameCsv, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        if ($fs.Length -lt 24) { $fs.Dispose(); return 0 }
        $seek = [Math]::Max(0, $fs.Length - 256)
        $fs.Seek($seek, [System.IO.SeekOrigin]::Begin) | Out-Null
        $sr = New-Object System.IO.StreamReader($fs)
        $tail = $sr.ReadToEnd()
        $sr.Dispose()
        $fs.Dispose()
        $lines = $tail -split "`r?`n" | Where-Object { $_ -match '^\d+,\d+,\d+$' }
        if ($lines.Count -gt 0) {
            return [int64](($lines[-1] -split ',')[0])
        }
    } catch {}
    return 0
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

# Build ProcessStartInfo
$cliArgs = New-Object System.Collections.Generic.List[string]
$cliArgs.Add("run")
$cliArgs.Add(('"{0}"' -f $gameExe))
$cliArgs.Add("--execute")
if ($Mode -eq "maxfps") {
    $cliArgs.Add("--console")
    $cliArgs.Add("series-s")
}
foreach ($a in $ExtraArgs) { $cliArgs.Add($a) }

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $exePath
$psi.Arguments = ($cliArgs -join " ")
$psi.WorkingDirectory = $binDir
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.CreateNoWindow = $false

# Required runtime paths
$psi.EnvironmentVariables["LARP_SHADER_REPLACE"] = (Join-Path $binDir "shader-replace")
$psi.EnvironmentVariables["LARP_FSR_PATH"] = (Join-Path $binDir "fsr")
$psi.EnvironmentVariables["LARP_DLSS_PATH"] = $binDir
$psi.EnvironmentVariables["LARP_PAD_FILE"] = $padFile
$psi.EnvironmentVariables["LARP_FRAME_TIMES_FILE"] = $frameCsv
$psi.EnvironmentVariables["LARP_HITCH_MS"] = "$HitchMs"
$psi.EnvironmentVariables["LARP_PERF_OVERLAY"] = "1"

if ($Mode -eq "maxfps") {
    $psi.EnvironmentVariables["LARP_RESOLUTION"] = "1280x720"
    $psi.EnvironmentVariables["LARP_FRAME_RATE"] = "60"
    $psi.EnvironmentVariables["LARP_UPSCALER"] = "dlss"
    $psi.EnvironmentVariables["LARP_UPSCALER_SCALE"] = "0.333"
    $psi.EnvironmentVariables["LARP_REFLEX"] = "boost"
}

if ($Profile -eq "diag") {
    $psi.EnvironmentVariables["LARP_LOG"] = "info,larp=debug,larp_hle::modules::audio=info,larp_hle::modules::apu=info"
    $psi.EnvironmentVariables["LARP_CARD_TIMES"] = "1"
    $psi.EnvironmentVariables["LARP_MEM_MAP"] = "0"
} else {
    $psi.EnvironmentVariables["LARP_LOG"] = "info"
}

if ($CaptureWorld) {
    $capDir = Join-Path $runDir "captures"
    New-Item -ItemType Directory -Path $capDir -Force | Out-Null
    $psi.EnvironmentVariables["LARP_CAPTURE"] = $capDir
    $psi.EnvironmentVariables["LARP_CAPTURE_WORLD"] = "1"
}

foreach ($k in $ExtraEnv.Keys) {
    $psi.EnvironmentVariables[$k] = [string]$ExtraEnv[$k]
}

Write-Host "[varp-bench] Starting $runName (profile=$Profile mode=$Mode hitch=${HitchMs}ms stand=${standS}s motion=${motionS}s)"
Write-Host "[varp-bench] Output: $runDir"

# Shared state updated from async stdout/stderr log reader
$sync = [hashtable]::Synchronized(@{
    LatestDraws = 0
    LatestFps = 0.0
    LatestMaking = 0
    FirstHostLine = $false
    WorldEntered = $false
    LogLines = 0
})

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$logWriter = [System.IO.TextWriter]::Synchronized((New-Object System.IO.StreamWriter($logFile, $false, $utf8NoBom)))
$hostRegex = [regex]'larp_gpu::host:\s+([\d.]+)\s+fps,.*?(\d+)\s+draws/frame;.*?\((\d+)\s+being made\)'
$ansiRegex = [regex]'\x1b\[[0-9;]*m'

$evtData = [hashtable]::Synchronized(@{
    Sync = $sync
    LogWriter = $logWriter
    HostRegex = $hostRegex
    AnsiRegex = $ansiRegex
    WorldDraws = $worldDraws
})

$proc = New-Object System.Diagnostics.Process
$proc.StartInfo = $psi
$proc.EnableRaisingEvents = $true

$handler = {
    $d = $Event.MessageData
    $line = $EventArgs.Data
    if ($null -eq $line) { return }
    $d.LogWriter.WriteLine($line)
    $d.LogWriter.Flush()
    $d.Sync.LogLines++
    $clean = $d.AnsiRegex.Replace($line, "")
    $m = $d.HostRegex.Match($clean)
    if ($m.Success) {
        $d.Sync.FirstHostLine = $true
        $d.Sync.LatestFps = [double]$m.Groups[1].Value
        $draws = [int]$m.Groups[2].Value
        $making = [int]$m.Groups[3].Value
        $d.Sync.LatestDraws = $draws
        $d.Sync.LatestMaking = $making
        if ($draws -ge $d.WorldDraws) {
            $d.Sync.WorldEntered = $true
        }
    }
}

$outSub = Register-ObjectEvent -InputObject $proc -EventName OutputDataReceived -Action $handler -MessageData $evtData
$errSub = Register-ObjectEvent -InputObject $proc -EventName ErrorDataReceived -Action $handler -MessageData $evtData

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$worldEnteredS = -1.0
$standStartMs = 0L
$standEndMs = 0L
$motionStartMs = 0L
$motionEndMs = 0L
$exitCode = -1

try {
    $null = $proc.Start()
    $proc.BeginOutputReadLine()
    $proc.BeginErrorReadLine()

    # 1. Wait for window or first GPU host line
    Write-Host "[varp-bench] Waiting for game startup..."
    while ($sw.Elapsed.TotalSeconds -lt $winTimeoutS -and -not $proc.HasExited) {
        $proc.Refresh()
        if ($proc.MainWindowHandle -ne [IntPtr]::Zero -or $sync.FirstHostLine) { break }
        Start-Sleep -Milliseconds 250
    }
    if ($proc.HasExited) { throw "larp.exe exited during boot (code=$($proc.ExitCode))" }

    # 2. Auto-enter world by pressing A cleanly until draws >= worldDrawsThreshold
    Write-Host ("[varp-bench] Boot detected at {0:F1}s; waiting {1}s before pressing {2}..." -f $sw.Elapsed.TotalSeconds, $menuWaitS, $menuCtrl)
    $waitUntil = $sw.Elapsed.TotalSeconds + $menuWaitS
    while ($sw.Elapsed.TotalSeconds -lt $waitUntil -and -not $proc.HasExited -and -not $sync.WorldEntered) {
        Start-Sleep -Milliseconds 250
    }

    $presses = 0
    $nextPress = $sw.Elapsed.TotalSeconds
    while (-not $sync.WorldEntered -and $sw.Elapsed.TotalSeconds -lt $worldTimeoutS -and -not $proc.HasExited) {
        if ($sw.Elapsed.TotalSeconds -ge $nextPress -and $presses -lt $menuMaxPresses) {
            $presses++
            Append-Pad ("{0} {1}" -f $menuCtrl, $menuHoldS.ToString("0.###", [System.Globalization.CultureInfo]::InvariantCulture))
            Write-Host ("[varp-bench] Press #{0} ({1} {2}s) at {3:F1}s (draws={4}, making={5})" -f $presses, $menuCtrl, $menuHoldS, $sw.Elapsed.TotalSeconds, $sync.LatestDraws, $sync.LatestMaking)
            $nextPress = $sw.Elapsed.TotalSeconds + $menuRetryS
        }
        Start-Sleep -Milliseconds 250
    }
    if ($proc.HasExited) { throw "larp.exe exited before entering world (code=$($proc.ExitCode))" }
    if (-not $sync.WorldEntered) { throw "Timed out waiting for world (draws >= $worldDraws) after ${worldTimeoutS}s (last draws=$($sync.LatestDraws))" }

    $worldEnteredS = [Math]::Round($sw.Elapsed.TotalSeconds, 2)
    Write-Host ("[varp-bench] World entered at {0}s (draws={1}, fps={2:F1})! Starting {3}s warmup..." -f $worldEnteredS, $sync.LatestDraws, $sync.LatestFps, $warmupS)

    # 3. Warmup phase
    $phaseEnd = $sw.Elapsed.TotalSeconds + $warmupS
    while ($sw.Elapsed.TotalSeconds -lt $phaseEnd -and -not $proc.HasExited) {
        Sample-Process $proc $sw "warmup"
        Start-Sleep -Seconds $sampleS
    }
    if ($proc.HasExited) { throw "larp.exe exited during warmup" }

    # 4. Standing / Counselor phase
    $standWallStart = $sw.Elapsed.TotalSeconds
    $standStartMs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    Write-Host ("[varp-bench] Phase STAND starting ({0}s, unix_ms={1}, fps={2:F1}, draws={3})..." -f $standS, $standStartMs, $sync.LatestFps, $sync.LatestDraws)

    $nextLog = $sw.Elapsed.TotalSeconds + 30
    $phaseEnd = $standWallStart + $standS
    while ($sw.Elapsed.TotalSeconds -lt $phaseEnd -and -not $proc.HasExited) {
        Sample-Process $proc $sw "stand"
        if ($sw.Elapsed.TotalSeconds -ge $nextLog) {
            $rem = [Math]::Max(0, [int]($phaseEnd - $sw.Elapsed.TotalSeconds))
            Write-Host ("[varp-bench]   STAND progress: {0}s left (fps={1:F1}, draws={2}, making={3})" -f $rem, $sync.LatestFps, $sync.LatestDraws, $sync.LatestMaking)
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
    Write-Host ("[varp-bench] Phase MOTION (Boat RT + 360 camera) starting ({0}s, unix_ms={1})..." -f $motionS, $motionStartMs)

    Append-Pad "clear"
    $heldTokens = New-Object System.Collections.Generic.List[string]
    if ($cfg.motionHeldControls) {
        foreach ($c in $cfg.motionHeldControls) {
            $heldTokens.Add([string]$c)
        }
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
    Write-Host ("[varp-bench] Phase MOTION complete at unix_ms={0}. Waiting 5.5s for final frame_times flush..." -f $motionEndMs)
    Start-Sleep -Milliseconds 5500

    # 6. Clean shutdown
    Write-Host "[varp-bench] Requesting clean shutdown..."
    if (-not $proc.HasExited) {
        $null = $proc.CloseMainWindow()
        if (-not $proc.WaitForExit(10000)) {
            Write-Host "[varp-bench] Process still open after 10s; terminating cleanly."
            $proc.Kill()
            $null = $proc.WaitForExit(5000)
        }
    }
    $exitCode = $proc.ExitCode
}
finally {
    if ($proc -and -not $proc.HasExited) {
        try { $proc.Kill(); $proc.WaitForExit(3000) | Out-Null } catch {}
    }
    Start-Sleep -Milliseconds 400
    try { Unregister-Event -SourceIdentifier $outSub.Name -ErrorAction SilentlyContinue } catch {}
    try { Unregister-Event -SourceIdentifier $errSub.Name -ErrorAction SilentlyContinue } catch {}
    try { $logWriter.Flush(); $logWriter.Dispose() } catch {}
}

# Re-align stand/motion ms using actual last CSV row if offset shifted slightly
$finalCsvMs = Get-LatestFrameTimeMs
$phasesObj = [ordered]@{
    run_name = $runName
    cycle = $Cycle
    label = $Label
    preset = $Preset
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
    final_csv_ms = $finalCsvMs
}
$phasesObj | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $phasesJson -Encoding UTF8

# Run Python analyzer
$pyArgs = @($analyzerPath, "--run-dir", $runDir, "--out-root", $OutRoot)
if ($BaselineDir) {
    $pyArgs += @("--baseline-dir", $BaselineDir)
}
& python @pyArgs
if ($LASTEXITCODE -ne 0) {
    throw "analyze_run.py failed with code $LASTEXITCODE"
}
