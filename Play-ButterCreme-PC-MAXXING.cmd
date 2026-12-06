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

rem PC MAXXING preset:
rem   --console series-x     -> Series X profile
rem   3840x2160 + 1.0 scale  -> Native 4K output & render (DLAA / FSR Native AA)
rem   LARP_RAY_TRACING=full  -> MAX RT (RT reflections/GI + RT shadows)
rem   LARP_MAX_SETTINGS=1    -> Maxes all graphics/RT/shadow/LOD/water/volumetric settings for this run
if not defined LARP_RESOLUTION set "LARP_RESOLUTION=3840x2160"
if not defined LARP_FRAME_RATE set "LARP_FRAME_RATE=144"
if not defined LARP_UPSCALER_SCALE set "LARP_UPSCALER_SCALE=1.0"
if not defined LARP_RAY_TRACING set "LARP_RAY_TRACING=full"
if not defined LARP_TEXTURE_DETAIL set "LARP_TEXTURE_DETAIL=full"
if not defined LARP_REFLEX set "LARP_REFLEX=boost"
if not defined LARP_MAX_SETTINGS set "LARP_MAX_SETTINGS=1"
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
set "LOG_FILE=%LOG_DIR%\buttercreme-pc-maxxing-%TS%.log"

echo Launching ButterCreme ^(a fork of larp^) [PC MAXXING: 4K / MAX RT / Ultra Everything]...
echo   Exe  : %LARP%
echo   Game : %LARP_GAME_DIR%\game_scarlett_master.exe
echo   Log  : %LOG_FILE%
echo   Mode : --console series-x ^| %LARP_RESOLUTION% ^| scale=%LARP_UPSCALER_SCALE% ^(Native^) ^| RT=%LARP_RAY_TRACING% ^| MaxSettings=%LARP_MAX_SETTINGS% ^| %LARP_FRAME_RATE% FPS cap
echo   Keys : F9 = perf overlay ^(FPS / 1%% / 0.1%% / Output / Scale / CPU prep^), F10 = settings menu
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\launch-buttercreme.ps1" -ExePath "%LARP%" -GameExe "%LARP_GAME_DIR%\game_scarlett_master.exe" -LogFile "%LOG_FILE%" --console series-x %*
set "RC=%ERRORLEVEL%"

echo.
echo PC MAXXING log saved to: %LOG_FILE%
if not "%RC%"=="0" (
  echo ButterCreme exited with code %RC%.
  pause
)
exit /b %RC%
