@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "ROOT=%~dp0"
set "SCRIPT=%ROOT%scripts\bench\buttercream-bench.ps1"

echo ButterCream Deterministic Benchmark Tour ^(built on VIper Framework v0.3.12; credit: KLVS and Z-ROX, GPL-3.0-or-later^)
echo   Profile : release
echo   Mode    : maxfps ^(override by passing -Mode 1440p^)
echo   Tour    : standard ^(scripts\bench\tours\standard.txt^)
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" -Tour standard -Profile release -Mode maxfps -Cycle 0 -Label bench-release %*
set "RC=%ERRORLEVEL%"

echo.
if not "%RC%"=="0" (
  echo Benchmark exited with code %RC%.
)
pause
exit /b %RC%
