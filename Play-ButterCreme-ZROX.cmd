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
set "LARP_ZROX=1"
set "LARP_TRAINER=1"
if not defined LARP_PERF_OVERLAY set "LARP_PERF_OVERLAY=1"

if not exist "%LARP%" (
  echo Missing %LARP% - run: cargo build --release -p larp
  pause
  exit /b 1
)
if not exist "%BIN%\zrox\zrox_trainer.dll" if not defined LARP_ZROX_DLL (
  echo Missing %BIN%\zrox\zrox_trainer.dll
  echo Place zrox_trainer.dll in target\release\zrox\ or set LARP_ZROX_DLL.
  pause
  exit /b 1
)

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
for /f %%T in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set "TS=%%T"
set "LOG_FILE=%LOG_DIR%\buttercreme-zrox-%TS%.log"

echo Launching ButterCreme with OPT-IN Z-ROX Trainer ^(credit: KLVS and Z-ROX, GPL-3.0-or-later^)...
echo   Note : F4 opens Z-ROX menu; F7/F9/F10 stay reserved for ButterCreme.
echo          Close F10 settings menu before opening F4 ^(and vice versa^).
echo          Disable Z-ROX ^(use Play-ButterCreme.cmd^) for clean perf/crash reports.
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\launch-buttercreme.ps1" -ExePath "%LARP%" -GameExe "%LARP_GAME_DIR%\game_scarlett_master.exe" -LogFile "%LOG_FILE%" %*
set "RC=%ERRORLEVEL%"

echo.
echo Z-ROX session log saved to: %LOG_FILE%
if not "%RC%"=="0" (
  echo ButterCreme exited with code %RC%.
  pause
)
exit /b %RC%
