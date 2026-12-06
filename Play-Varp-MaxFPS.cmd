@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "ROOT=%~dp0"
set "BIN=%ROOT%target\release"
set "LARP=%BIN%\larp.exe"
set "LOG_DIR=C:\projects\GTAVI CL\runs\varp"

if not defined LARP_GAME_DIR set "LARP_GAME_DIR=C:\projects\GTAVI CL\GTAVI XboxCL\GTA6.Xbox.v1.0.2.1-CYBERLEEK"
set "LARP_SHADER_REPLACE=%BIN%\shader-replace"
set "LARP_FSR_PATH=%BIN%\fsr"
set "LARP_DLSS_PATH=%BIN%"

rem Max-FPS CPU-ceiling preset (override any var before launching):
rem   --console series-s       -> lighter RT / GI / BVH / shadow budgets
rem   1280x720 + DLSS UltraPerf -> minimizes pixel shading load
rem   LARP_REFLEX=boost        -> pins GPU boost clocks and minimizes queue latency
if not defined LARP_RESOLUTION set "LARP_RESOLUTION=1280x720"
if not defined LARP_FRAME_RATE set "LARP_FRAME_RATE=60"
if not defined LARP_UPSCALER set "LARP_UPSCALER=dlss"
if not defined LARP_UPSCALER_SCALE set "LARP_UPSCALER_SCALE=ultra performance"
if not defined LARP_REFLEX set "LARP_REFLEX=boost"
if not defined LARP_PIPELINE_WAIT_MS set "LARP_PIPELINE_WAIT_MS=4"
if not defined LARP_PERF_OVERLAY set "LARP_PERF_OVERLAY=1"

if not exist "%LARP%" (
  echo Missing %LARP% - run: cargo build --release -p larp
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
set "LOG_FILE=%LOG_DIR%\varp-maxfps-%TS%.log"

echo Launching EdwardTeach-Varp ^(Max-FPS 720p / Series S preset^)...
echo   Exe  : %LARP%
echo   Game : %LARP_GAME_DIR%\game_scarlett_master.exe
echo   Log  : %LOG_FILE%
echo   Mode : --console series-s ^| %LARP_RESOLUTION% ^| %LARP_FRAME_RATE% FPS cap ^| %LARP_UPSCALER% ^(%LARP_UPSCALER_SCALE%^) ^| Reflex=%LARP_REFLEX%
echo   Tip  : For pure CPU-ceiling testing, press F10 -^> Untested and lower GI, Reflections, BVH, RT Shadows, and Volumetrics.
echo   Keys : F9 = perf overlay ^(FPS / 1%% / 0.1%% / CPU prep^), F10 = settings menu
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\launch-varp.ps1" -ExePath "%LARP%" -GameExe "%LARP_GAME_DIR%\game_scarlett_master.exe" -LogFile "%LOG_FILE%" --console series-s %*
set "RC=%ERRORLEVEL%"

echo.
echo Max-FPS log saved to: %LOG_FILE%
if not "%RC%"=="0" (
  echo EdwardTeach-Varp exited with code %RC%.
  pause
)
exit /b %RC%
