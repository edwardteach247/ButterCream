@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "ROOT=%~dp0"
set "BIN=%ROOT%target\diag"
set "LARP=%BIN%\larp.exe"
if not defined LOG_DIR set "LOG_DIR=%ROOT%runs\ButterCreme"

if not defined LARP_GAME_DIR (
  if exist "C:\projects\GTAVI CL\GTAVI XboxCL\GTA6.Xbox.v1.0.2.1-CYBERLEEK\game_scarlett_master.exe" (
    set "LARP_GAME_DIR=C:\projects\GTAVI CL\GTAVI XboxCL\GTA6.Xbox.v1.0.2.1-CYBERLEEK"
  ) else if exist "%ROOT%game_scarlett_master.exe" (
    set "LARP_GAME_DIR=%ROOT:~0,-1%"
  ) else if exist "%ROOT%game\game_scarlett_master.exe" (
    set "LARP_GAME_DIR=%ROOT%game"
  )
)
if not defined LARP_GAME_DIR (
  set /p "LARP_GAME_DIR=Enter path to folder containing game_scarlett_master.exe: "
)
if defined LARP_GAME_DIR set "LARP_GAME_DIR=%LARP_GAME_DIR:"=%"

set "LARP_SHADER_REPLACE=%BIN%\shader-replace"
set "LARP_FSR_PATH=%BIN%\fsr"
set "LARP_DLSS_PATH=%BIN%"

rem Diagnostics defaults (override by setting them before calling this script):
rem   LARP_LOG=...              -> periodic counter reports with noisy audio/apu DEBUG silenced
rem   LARP_CARD_TIMES=1         -> GPU timestamp sums per pass/shader (heaviest 40) without stalling CPU/GPU
rem   LARP_HITCH_MS=40          -> per-frame hitch breakdown + slow-call + mid-hitch stall snapshots
rem   LARP_MEM_MAP=0            -> disable periodic ~280 ms VirtualQuery memory-map walk during hitch profiling
rem   LARP_PERF_OVERLAY=1       -> show F9 perf/VRAM/RAM/Output/Scale/CPU-prep overlay from boot
if not defined LARP_LOG set "LARP_LOG=info,larp=debug,larp_hle::modules::audio=info,larp_hle::modules::apu=info"
if not defined LARP_CARD_TIMES set "LARP_CARD_TIMES=1"
if not defined LARP_HITCH_MS set "LARP_HITCH_MS=40"
if not defined LARP_MEM_MAP set "LARP_MEM_MAP=0"
if not defined LARP_PERF_OVERLAY set "LARP_PERF_OVERLAY=1"

if not exist "%LARP%" (
  echo Missing %LARP% - run: cargo build --profile diag -p larp --features diagnostics
  pause
  exit /b 1
)
if not exist "%BIN%\D3D12\D3D12Core.dll" (
  echo Missing %BIN%\D3D12\D3D12Core.dll ^(D3D12 Agility SDK 1.620.2^)
  pause
  exit /b 1
)
if not exist "%LARP_GAME_DIR%\game_scarlett_master.exe" (
  echo Missing "%LARP_GAME_DIR%\game_scarlett_master.exe"
  echo Set LARP_GAME_DIR to your game directory.
  pause
  exit /b 2
)

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
for /f %%T in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set "TS=%%T"
set "LOG_FILE=%LOG_DIR%\buttercreme-diag-%TS%.log"

echo Launching ButterCreme ^(a fork of larp^) [DIAGNOSTICS]...
echo   Exe  : %LARP%
echo   Game : %LARP_GAME_DIR%\game_scarlett_master.exe
echo   Log  : %LOG_FILE%
echo   Env  : LARP_LOG=%LARP_LOG%  LARP_CARD_TIMES=%LARP_CARD_TIMES%  LARP_PERF_OVERLAY=%LARP_PERF_OVERLAY%
echo   Keys : F9 = perf overlay ^(FPS / 1%% / 0.1%% / Output / Scale / CPU prep^), F10 = settings menu
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\launch-buttercreme.ps1" -ExePath "%LARP%" -GameExe "%LARP_GAME_DIR%\game_scarlett_master.exe" -LogFile "%LOG_FILE%" %*
set "RC=%ERRORLEVEL%"

echo.
echo Diagnostics log saved to: %LOG_FILE%
if not "%RC%"=="0" (
  echo ButterCreme diag exited with code %RC%.
  pause
)
exit /b %RC%
