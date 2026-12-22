param(
    [ValidateSet('release', 'maxfps', 'diag')]
    [string]$Mode = 'release',

    [int]$TimeoutSeconds = 40,

    [switch]$WaitForPipelines,

    [switch]$KeepOpen
)

$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class ButterCremeWin32 {
    [StructLayout(LayoutKind.Sequential)]
    public struct RECT {
        public int Left;
        public int Top;
        public int Right;
        public int Bottom;
    }

    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

    [DllImport("user32.dll")]
    public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);

    [DllImport("user32.dll")]
    public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);

    [DllImport("user32.dll")]
    public static extern bool GetWindowRect(IntPtr hWnd, out RECT rect);

    [DllImport("user32.dll")]
    public static extern bool IsWindowVisible(IntPtr hWnd);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    public static extern int GetWindowText(IntPtr hWnd, StringBuilder lpString, int nMaxCount);

    [DllImport("user32.dll")]
    public static extern bool PostMessage(IntPtr hWnd, uint Msg, IntPtr wParam, IntPtr lParam);

    public const uint WM_CLOSE = 0x0010;

    public static IntPtr FindProcessWindow(int pid) {
        IntPtr best = IntPtr.Zero;
        long bestArea = 0;
        EnumWindows((hwnd, lParam) => {
            uint wpid = 0;
            GetWindowThreadProcessId(hwnd, out wpid);
            if ((int)wpid == pid && IsWindowVisible(hwnd)) {
                RECT r;
                if (GetWindowRect(hwnd, out r)) {
                    long area = (long)(r.Right - r.Left) * (long)(r.Bottom - r.Top);
                    if (area > bestArea && (r.Right - r.Left) >= 200 && (r.Bottom - r.Top) >= 200) {
                        bestArea = area;
                        best = hwnd;
                    }
                }
            }
            return true;
        }, IntPtr.Zero);
        return best;
    }

    public static string GetTitle(IntPtr hwnd) {
        var sb = new StringBuilder(256);
        GetWindowText(hwnd, sb, sb.Capacity);
        return sb.ToString();
    }
}
"@

function Analyze-Png {
    param([string]$Path)
    $bmp = [System.Drawing.Bitmap]::FromFile($Path)
    try {
        $w = $bmp.Width
        $h = $bmp.Height
        $nonBlack = 0
        $total = 0
        $sumLuma = 0.0
        for ($gy = 0; $gy -lt 36; $gy++) {
            $y = [int](($h - 1) * $gy / 35.0)
            for ($gx = 0; $gx -lt 64; $gx++) {
                $x = [int](($w - 1) * $gx / 63.0)
                $px = $bmp.GetPixel($x, $y)
                $luma = 0.299 * $px.R + 0.587 * $px.G + 0.114 * $px.B
                $sumLuma += $luma
                if ($px.R -gt 12 -or $px.G -gt 12 -or $px.B -gt 12) {
                    $nonBlack++
                }
                $total++
            }
        }
        return [PSCustomObject]@{
            Path = $Path
            Width = $w
            Height = $h
            NonBlackPct = [Math]::Round(100.0 * $nonBlack / [Math]::Max($total, 1), 2)
            AvgLuma = [Math]::Round($sumLuma / [Math]::Max($total, 1), 2)
        }
    } finally {
        $bmp.Dispose()
    }
}

$root = Split-Path -Parent $PSScriptRoot
$binSub = if ($Mode -eq 'diag') { 'target\diag' } else { 'target\release' }
$bin = Join-Path $root $binSub
$exe = Join-Path $bin 'larp.exe'
$gameDir = if ($env:LARP_GAME_DIR) { $env:LARP_GAME_DIR } else { throw 'Set LARP_GAME_DIR to your v1.0.2.1 game files folder.' }
$gameExe = Join-Path $gameDir 'game_scarlett_master.exe'
$ts = Get-Date -Format 'yyyyMMdd-HHmmss'
$outDir = if ($env:BUTTERCREAM_ROOT) { Join-Path $env:BUTTERCREAM_ROOT "runs\ButterCreme-verify\$Mode-$ts" } else { Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) "runs\ButterCreme-verify\$Mode-$ts" }
$capDir = Join-Path $outDir 'gpu-frames'
New-Item -ItemType Directory -Path $capDir -Force | Out-Null
$logFile = Join-Path $outDir "verify-$Mode.log"
$errFile = Join-Path $outDir "verify-$Mode.err.log"

$env:LARP_GAME_DIR = $gameDir
$env:LARP_SHADER_REPLACE = Join-Path $bin 'shader-replace'
$env:LARP_FSR_PATH = Join-Path $bin 'fsr'
$env:LARP_DLSS_PATH = $bin
$env:LARP_PERF_OVERLAY = '1'
$env:LARP_INPUT_SCRIPT = Join-Path $PSScriptRoot 'auto-enter.txt'
$env:LARP_CAPTURE = $capDir
$env:LARP_CAPTURE_FRAMES = '450,700,1000,1300'
$env:LARP_CAPTURE_WORLD = '1'
$env:LARP_CAPTURE_WORLD_EVERY = '64'

if (-not $WaitForPipelines) {
    $env:LARP_PIPELINE_WAIT = '0'
} else {
    Remove-Item Env:LARP_PIPELINE_WAIT -ErrorAction SilentlyContinue
}

$argsList = @('run', "`"$gameExe`"", '--execute')
if ($Mode -eq 'maxfps') {
    $env:LARP_RESOLUTION = '1280x720'
    $env:LARP_FRAME_RATE = '60'
    $env:LARP_UPSCALER = 'dlss'
    $env:LARP_UPSCALER_SCALE = '0.333'
    $env:LARP_REFLEX = 'boost'
    $argsList += @('--console', 'series-s')
} elseif ($Mode -eq 'diag') {
    $env:LARP_LOG = 'info,larp=debug'
    $env:LARP_CARD_TIMES = '1'
} else {
    Remove-Item Env:LARP_CARD_TIMES -ErrorAction SilentlyContinue
    Remove-Item Env:LARP_RESOLUTION -ErrorAction SilentlyContinue
    Remove-Item Env:LARP_UPSCALER -ErrorAction SilentlyContinue
    Remove-Item Env:LARP_UPSCALER_SCALE -ErrorAction SilentlyContinue
    Remove-Item Env:LARP_REFLEX -ErrorAction SilentlyContinue
}

Write-Host "Starting ButterCream live verification ($Mode)..."
Write-Host "  Exe    : $exe"
Write-Host "  OutDir : $outDir"
Write-Host "  Script : $env:LARP_INPUT_SCRIPT (LARP_PIPELINE_WAIT=$($env:LARP_PIPELINE_WAIT))"

$proc = Start-Process -FilePath $exe -ArgumentList $argsList -WorkingDirectory $bin `
    -RedirectStandardOutput $logFile -RedirectStandardError $errFile -PassThru

$sw = [Diagnostics.Stopwatch]::StartNew()
$enteredWorld = $false
$sawMenu = $false
$enteredLoading = $false
$hwnd = [IntPtr]::Zero

try {
    while (-not $proc.HasExited -and $sw.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
        Start-Sleep -Milliseconds 500
        if ($hwnd -eq [IntPtr]::Zero -or -not [ButterCremeWin32]::IsWindowVisible($hwnd)) {
            $hwnd = [ButterCremeWin32]::FindProcessWindow($proc.Id)
            if ($hwnd -ne [IntPtr]::Zero) {
                Write-Host ("  [t={0,4:F1}s] Window ready HWND=0x{1:X} title='{2}'" -f $sw.Elapsed.TotalSeconds, $hwnd.ToInt64(), ([ButterCremeWin32]::GetTitle($hwnd)))
            }
        }
        if (Test-Path -LiteralPath $errFile) {
            $tail = Get-Content -LiteralPath $errFile -Tail 40 -ErrorAction SilentlyContinue
            foreach ($line in $tail) {
                if ($line -match '(\d+)\s+draws/frame') {
                    $d = [int]$Matches[1]
                    if ($d -ge 10 -and -not $sawMenu) {
                        $sawMenu = $true
                        Write-Host ("  [t={0,4:F1}s] Menu/splash active ({1} draws/frame)" -f $sw.Elapsed.TotalSeconds, $d)
                    } elseif ($sawMenu -and $d -ge 4 -and $d -le 8 -and -not $enteredLoading -and $sw.Elapsed.TotalSeconds -gt 15) {
                        $enteredLoading = $true
                        Write-Host ("  [t={0,4:F1}s] Menu accepted A/Start -> entering world load ({1} draws/frame)" -f $sw.Elapsed.TotalSeconds, $d)
                    }
                    if ($d -ge 200 -and -not $enteredWorld) {
                        $enteredWorld = $true
                        Write-Host ("  [t={0,4:F1}s] Entered 3D game world ({1} draws/frame)!" -f $sw.Elapsed.TotalSeconds, $d)
                        Start-Sleep -Seconds 8
                        break
                    }
                }
            }
            if ($enteredWorld) { break }
        }
    }
} finally {
    if (-not $KeepOpen -and -not $proc.HasExited) {
        if ($hwnd -ne [IntPtr]::Zero) {
            [void][ButterCremeWin32]::PostMessage($hwnd, [ButterCremeWin32]::WM_CLOSE, [IntPtr]::Zero, [IntPtr]::Zero)
            $null = $proc.WaitForExit(4000)
        }
        if (-not $proc.HasExited) {
            $proc.Kill()
        }
    }
}

Start-Sleep -Milliseconds 600
$gpuShots = @()
foreach ($f in (Get-ChildItem -Path $capDir -Filter '*.png' -ErrorAction SilentlyContinue | Sort-Object Length -Descending | Select-Object -First 8)) {
    $gpuShots += Analyze-Png -Path $f.FullName
}

Write-Host "`n=== Verification Summary ($Mode) ==="
Write-Host "  OutDir         : $outDir"
Write-Host "  SawMenu        : $sawMenu"
Write-Host "  EnteredLoading : $enteredLoading"
Write-Host "  EnteredWorld   : $enteredWorld"
Write-Host "  TopGpuFrames   : $($gpuShots.Count)"
$maxGpuNonBlack = 0.0
foreach ($s in $gpuShots) {
    Write-Host ("    [GPU] {0}: {1}x{2} non-black={3}% avgLuma={4}" -f (Split-Path -Leaf $s.Path), $s.Width, $s.Height, $s.NonBlackPct, $s.AvgLuma)
    if ($s.NonBlackPct -gt $maxGpuNonBlack) { $maxGpuNonBlack = $s.NonBlackPct }
}

Write-Host "`n=== Key log milestones ==="
if (Test-Path -LiteralPath $errFile) {
    Select-String -Path $errFile -Pattern 'draws/frame|prompts:|FidelityFX|DLSS: feature made|WP-6\.5|host ray tracing: on|input script|every queued one|render phases|ERROR|panicked' | Select-Object -Last 25 | ForEach-Object { $_.Line }
}

if ($gpuShots.Count -eq 0 -or $maxGpuNonBlack -lt 10.0) {
    Write-Error "BLACK SCREEN DETECTED (gpuShots=$($gpuShots.Count), maxNonBlack=$maxGpuNonBlack%)"
    exit 2
}
Write-Host "`nPASS: Non-black rendered frames verified ($maxGpuNonBlack% non-black pixels)."
exit 0
