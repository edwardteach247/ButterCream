<#
.SYNOPSIS
  Interactive NVIDIA Shader Heap (0x001ABC0F) setup helper for EdwardTeach-Varp.
  Prevents 0x887A0005 (DXGI_ERROR_DEVICE_REMOVED) crashes caused by NVIDIA's default 512 MiB shader heap.
#>
[CmdletBinding()]
param(
    [switch]$Status,
    [switch]$Remove
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot

function Find-LarpExe {
    $candidates = @(
        (Join-Path $RepoRoot 'target\release\larp.exe'),
        (Join-Path $RepoRoot 'target\diag\larp.exe'),
        (Join-Path $RepoRoot 'bin\larp.exe'),
        'C:\projects\GTAVI CL\larp-main\target\release\larp.exe'
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    return $null
}

function Test-IsAdmin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $pr = New-Object Security.Principal.WindowsPrincipal($id)
    return $pr.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-NvidiaGpuInfo {
    # 1. Preferred: nvidia-smi reports exact dedicated VRAM in MiB (no 4 GB 32-bit WMI overflow)
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if (-not $smi) {
        $fallback = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
        if (Test-Path -LiteralPath $fallback) { $smi = $fallback }
    }
    if ($smi) {
        try {
            $exe = if ($smi -is [string]) { $smi } else { $smi.Source }
            $raw = & $exe --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null
            if ($LASTEXITCODE -eq 0 -and $raw) {
                $first = ($raw | Select-Object -First 1).ToString().Trim()
                $parts = $first -split ','
                if ($parts.Count -ge 2) {
                    $name = $parts[0].Trim()
                    $mib  = [double]($parts[1].Trim())
                    return [PSCustomObject]@{
                        Name   = $name
                        VramGb = [math]::Round($mib / 1024.0, 1)
                        VramMb = [int]$mib
                        Source = 'nvidia-smi'
                    }
                }
            }
        } catch { }
    }

    # 2. Fallback: 64-bit registry qwMemorySize under Display class key
    try {
        $regPath = 'HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*'
        $items = Get-ItemProperty -Path $regPath -ErrorAction SilentlyContinue |
            Where-Object { $_.DriverDesc -match 'NVIDIA' -and $_.'HardwareInformation.qwMemorySize' }
        $gpu = $items | Select-Object -First 1
        if ($gpu) {
            $bytes = [double]$gpu.'HardwareInformation.qwMemorySize'
            return [PSCustomObject]@{
                Name   = $gpu.DriverDesc
                VramGb = [math]::Round($bytes / 1GB, 1)
                VramMb = [int]($bytes / 1MB)
                Source = 'registry'
            }
        }
    } catch { }

    return $null
}

Write-Host '=====================================================================' -ForegroundColor Cyan
Write-Host '  EdwardTeach-Varp - NVIDIA Shader Heap Fix (0x001ABC0F)' -ForegroundColor Cyan
Write-Host '=====================================================================' -ForegroundColor Cyan
Write-Host ''

$larpExe = Find-LarpExe
if (-not $larpExe) {
    Write-Host '[ERROR] Could not find larp.exe in target\release\ or target\diag\.' -ForegroundColor Red
    Write-Host '        Build EdwardTeach-Varp first (`cargo build --release -p larp`).' -ForegroundColor Yellow
    exit 1
}
Write-Host "Using executable : $larpExe"

$isAdmin = Test-IsAdmin
if (-not $isAdmin) {
    Write-Host ''
    Write-Host '[!] NOTICE: This script is NOT running as Administrator.' -ForegroundColor Yellow
    Write-Host '    NVIDIA driver profiles require Administrator rights to save changes.' -ForegroundColor Yellow
    Write-Host '    (You can right-click Fix-NvidiaShaderHeap.cmd -> "Run as administrator",' -ForegroundColor Yellow
    Write-Host '     or press Y below to elevate automatically via Windows UAC.)' -ForegroundColor Yellow
    Write-Host ''
}

$gpu = Get-NvidiaGpuInfo
$recMb = 2048
if ($gpu) {
    Write-Host ("Detected GPU     : {0} ({1} GB / {2} MiB VRAM via {3})" -f $gpu.Name, $gpu.VramGb, $gpu.VramMb, $gpu.Source) -ForegroundColor Green
    if ($gpu.VramGb -lt 11.5) {
        $recMb = 1024
    } else {
        $recMb = 2048
    }
    Write-Host ("Recommended heap : {0} MiB (1024 MiB for 8-10 GB cards; 2048 MiB for 12 GB+ cards)" -f $recMb) -ForegroundColor Green
} else {
    Write-Host '[!] Could not auto-detect an NVIDIA GPU VRAM size.' -ForegroundColor Yellow
    Write-Host '    If you have an NVIDIA GPU, enter your VRAM size below (e.g., 8, 12, 16, 24).' -ForegroundColor Yellow
    $vramInput = Read-Host 'Enter your NVIDIA GPU VRAM in GB (or press Enter for 12 GB default)'
    if ([string]::IsNullOrWhiteSpace($vramInput)) {
        $recMb = 2048
    } elseif ([double]::TryParse($vramInput, [ref]$null) -and ([double]$vramInput) -lt 11.5) {
        $recMb = 1024
    } else {
        $recMb = 2048
    }
}

Write-Host ''
Write-Host 'Current NVIDIA driver profile status:' -ForegroundColor Cyan
& $larpExe nv-profile
Write-Host ''

if ($Status) {
    exit $LASTEXITCODE
}

if ($Remove) {
    if (-not $isAdmin) {
        Write-Host 'Re-launching as Administrator to remove profile...' -ForegroundColor Yellow
        Start-Process powershell.exe -Verb RunAs -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Remove"
        exit 0
    }
    & $larpExe nv-profile --remove
    exit $LASTEXITCODE
}

Write-Host 'Choose an action:' -ForegroundColor Cyan
Write-Host "  [Y] Apply recommended setting ($recMb MiB)  <-- default"
Write-Host '  [1] Apply 1024 MiB (recommended for 8-10 GB VRAM cards)'
Write-Host '  [2] Apply 2048 MiB (recommended for 12 GB+ VRAM cards)'
Write-Host '  [R] Remove profile (restore NVIDIA default 512 MiB)'
Write-Host '  [Q] Cancel / Quit'
Write-Host ''
$choice = Read-Host "Selection [Y/1/2/R/Q] (Enter = Y)"
if ([string]::IsNullOrWhiteSpace($choice)) { $choice = 'Y' }

$action = $null
$targetMb = $recMb
switch ($choice.Trim().ToUpperInvariant()) {
    'Y' { $action = 'install'; $targetMb = $recMb }
    '1' { $action = 'install'; $targetMb = 1024 }
    '2' { $action = 'install'; $targetMb = 2048 }
    'R' { $action = 'remove' }
    'Q' { Write-Host 'Cancelled.'; exit 0 }
    default { Write-Host "Unrecognized choice '$choice'. Cancelled." -ForegroundColor Yellow; exit 0 }
}

if (-not $isAdmin) {
    Write-Host ''
    Write-Host 'Administrator privilege is required to save the NVIDIA driver profile.' -ForegroundColor Yellow
    $elev = Read-Host 'Request UAC elevation now and run the command? [Y/n]'
    if ([string]::IsNullOrWhiteSpace($elev) -or $elev.Trim().ToUpperInvariant() -eq 'Y') {
        $arg = if ($action -eq 'remove') { 'nv-profile --remove' } else { "nv-profile --mb $targetMb" }
        $psCmd = "& `"$larpExe`" $arg; Write-Host ''; Write-Host 'Verification:'; & `"$larpExe`" nv-profile; Write-Host ''; Read-Host 'Press Enter to close'"
        Start-Process powershell.exe -Verb RunAs -ArgumentList "-NoProfile -ExecutionPolicy Bypass -Command `"$psCmd`""
        exit 0
    } else {
        Write-Host 'Please right-click Fix-NvidiaShaderHeap.cmd and choose "Run as administrator".' -ForegroundColor Yellow
        exit 1
    }
}

Write-Host ''
if ($action -eq 'remove') {
    & $larpExe nv-profile --remove
} else {
    Write-Host "Applying NVIDIA shader heap = $targetMb MiB..." -ForegroundColor Cyan
    & $larpExe nv-profile --mb $targetMb
}

Write-Host ''
Write-Host 'Updated status:' -ForegroundColor Cyan
& $larpExe nv-profile
