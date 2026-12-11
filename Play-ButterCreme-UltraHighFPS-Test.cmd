@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "ROOT=%~dp0"
set "BIN=%ROOT%target\release"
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

rem ============================================================================
rem TEST-ONLY Ultra-High-FPS CPU-Ceiling Harness (NOT for normal visual play!):
rem   LARP_ULTRA_HIGH_FPS_TEST=1  -> unlocks DLSS scale down to 0.15 + low pixel cost
rem   LARP_RAY_TRACING=reduced    -> keeps RTGI + RT reflections + BVH/TLAS/BLAS ON,
rem                                  turns off RT shadows + distant RT shadows
rem   1280x720 + 0.25 scale       -> 320x176 internal render (override 0.20 = 256x144)
rem   LARP_FRAME_RATE=1000        -> uncapped FPS target
rem ============================================================================
if not defined LARP_ULTRA_HIGH_FPS_TEST set "LARP_ULTRA_HIGH_FPS_TEST=1"
if not defined LARP_RESOLUTION set "LARP_RESOLUTION=1280x720"
if not defined LARP_FRAME_RATE set "LARP_FRAME_RATE=1000"
if not defined LARP_UPSCALER set "LARP_UPSCALER=dlss"
if not defined LARP_UPSCALER_SCALE set "LARP_UPSCALER_SCALE=0.25"
if not defined LARP_RAY_TRACING set "LARP_RAY_TRACING=reduced"
if not defined LARP_DISTANT_RT_SHADOWS set "LARP_DISTANT_RT_SHADOWS=0"
if not defined LARP_REFLECTION_RESOLUTION set "LARP_REFLECTION_RESOLUTION=half"
if not defined LARP_VRS_DOWNSAMPLE set "LARP_VRS_DOWNSAMPLE=1"
if not defined LARP_REFLEX set "LARP_REFLEX=off"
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
set "LOG_FILE=%LOG_DIR%\buttercreme-ultrahighfps-test-%TS%.log"

echo Launching ButterCreme [TEST-ONLY Ultra-High-FPS CPU-Ceiling Mode]...
echo   Exe  : %LARP%
echo   Game : %LARP_GAME_DIR%\game_scarlett_master.exe
echo   Log  : %LOG_FILE%
echo   Mode : --console series-s ^| %LARP_RESOLUTION% ^| uncapped ^(%LARP_FRAME_RATE%^) ^| DLSS scale=%LARP_UPSCALER_SCALE% ^| RT=%LARP_RAY_TRACING%
echo   Note : TEST-ONLY mode for measuring CPU/engine FPS ceilings with RT reduced ^(still active^).
echo   Keys : F9 = perf overlay ^(Off/Simple/Full^), F2 = Bottleneck Advisor, F10 = settings
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\launch-buttercreme.ps1" -ExePath "%LARP%" -GameExe "%LARP_GAME_DIR%\game_scarlett_master.exe" -LogFile "%LOG_FILE%" --console series-s %*
set "RC=%ERRORLEVEL%"

echo.
echo Ultra-High-FPS test log saved to: %LOG_FILE%
if not "%RC%"=="0" (
  echo ButterCreme exited with code %RC%.
  pause
)
exit /b %RC%
