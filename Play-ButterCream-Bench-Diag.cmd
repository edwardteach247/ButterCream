@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "ROOT=%~dp0"
set "SCRIPT=%ROOT%scripts\bench\buttercream-bench.ps1"

echo ButterCream Deterministic Benchmark Tour [DIAG + CardTimes] ^(built on VIper Framework v0.3.12; credit: KLVS and Z-ROX, GPL-3.0-or-later^)
echo   Profile : diag ^(LARP_CARD_TIMES=1, full hitch attribution^)
echo   Mode    : 1440p
echo   Tour    : standard ^(scripts\bench\tours\standard.txt^)
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" -Tour standard -Profile diag -Mode 1440p -Cycle 0 -Label bench-diag %*
set "RC=%ERRORLEVEL%"

echo.
if not "%RC%"=="0" (
  echo Diagnostic benchmark exited with code %RC%.
)
pause
exit /b %RC%
