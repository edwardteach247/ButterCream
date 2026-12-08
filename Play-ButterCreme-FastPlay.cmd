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

if not defined LARP_PERF_OVERLAY set "LARP_PERF_OVERLAY=1"
if not defined LARP_FAST_PLAY set "LARP_FAST_PLAY=1"
if not defined LARP_FAST_PLAY_BASE set "LARP_FAST_PLAY_BASE=512"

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
set "LOG_FILE=%LOG_DIR%\buttercreme-fastplay-%TS%.log"

echo Launching ButterCreme ^(a fork of larp^) [FAST-PLAY DEBUG MODE]...
echo   Exe  : %LARP%
echo   Game : %LARP_GAME_DIR%\game_scarlett_master.exe
echo   Log  : %LOG_FILE%
echo   Env  : LARP_FAST_PLAY=%LARP_FAST_PLAY% LARP_FAST_PLAY_BASE=%LARP_FAST_PLAY_BASE% LARP_PERF_OVERLAY=%LARP_PERF_OVERLAY%
echo   Note : Unlocks Play after base pipelines; compiles remaining pipelines in background on a few cores
echo          while reserving the rest of your CPU cores to priority-compile shaders needed during play.
echo   Keys : F9 = perf overlay, F10 = settings menu
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\launch-buttercreme.ps1" -ExePath "%LARP%" -GameExe "%LARP_GAME_DIR%\game_scarlett_master.exe" -LogFile "%LOG_FILE%" %*
set "RC=%ERRORLEVEL%"

echo.
echo Fast-Play log saved to: %LOG_FILE%
if not "%RC%"=="0" (
  echo ButterCreme exited with code %RC%.
  pause
)
exit /b %RC%
