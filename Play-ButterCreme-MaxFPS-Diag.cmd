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

rem Max-FPS CPU-ceiling + full hitch/GPU diagnostics preset for tester reports:
rem   --console series-s       -> lighter RT / GI / BVH / shadow budgets
rem   1280x720 + 0.333 scale   -> minimizes pixel shading load (auto-picks DLSS if available, else FSR 3.1)
rem   LARP_REFLEX=off          -> keeps CPU->GPU frame overlap fed for max GPU util & FPS (override on/boost for strict latency)
rem   LARP_HITCH_MS=40         -> per-frame hitch attribution + slow calls + mid-hitch stall snapshots
rem   LARP_CARD_TIMES=1        -> GPU pass/shader timestamp sums without stalling CPU/GPU
rem   LARP_MEM_MAP=0           -> disables ~280 ms periodic VirtualQuery memory walk during profiling
if not defined LARP_RESOLUTION set "LARP_RESOLUTION=1280x720"
if not defined LARP_FRAME_RATE set "LARP_FRAME_RATE=60"
if not defined LARP_UPSCALER_SCALE set "LARP_UPSCALER_SCALE=0.333"
if not defined LARP_REFLEX set "LARP_REFLEX=off"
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
set "LOG_FILE=%LOG_DIR%\buttercreme-maxfps-diag-%TS%.log"

echo Launching ButterCreme ^(a fork of larp^) [Max-FPS + DIAGNOSTICS]...
echo   NOTE : Diag build ^(--features diagnostics + LARP_CARD_TIMES=1 + debug log^) adds ~35-45%% CPU overhead
echo          and lowers GPU utilization. Use Play-ButterCreme-MaxFPS.cmd for full-speed gameplay!
echo   Exe  : %LARP%
echo   Game : %LARP_GAME_DIR%\game_scarlett_master.exe
echo   Log  : %LOG_FILE%
echo   Mode : --console series-s ^| %LARP_RESOLUTION% ^| %LARP_FRAME_RATE% FPS cap ^| scale=%LARP_UPSCALER_SCALE% ^| Reflex=%LARP_REFLEX%
echo   Diag : LARP_HITCH_MS=%LARP_HITCH_MS%  LARP_CARD_TIMES=%LARP_CARD_TIMES%  LARP_MEM_MAP=%LARP_MEM_MAP%
echo   Tip  : Press F10 -^> Upscaling -^> Detail -^> Ray tracing ^(reduced/off^) for extra GPU headroom.
echo   Keys : F9 = perf overlay ^(FPS / 1%% / 0.1%% / Output / Scale / CPU prep^), F10 = settings menu
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\launch-buttercreme.ps1" -ExePath "%LARP%" -GameExe "%LARP_GAME_DIR%\game_scarlett_master.exe" -LogFile "%LOG_FILE%" --console series-s %*
set "RC=%ERRORLEVEL%"

echo.
echo Max-FPS Diagnostics log saved to: %LOG_FILE%
if not "%RC%"=="0" (
  echo ButterCreme maxfps-diag exited with code %RC%.
  pause
)
exit /b %RC%
