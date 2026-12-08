@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"

echo ===========================================================================
echo  ButterCreme Performance & Stutter Trace Collector (Tester Edition)
echo ===========================================================================
echo  Zero extra installs required. Works on NVIDIA, AMD, and Intel GPUs.
echo.
echo  TIP: For deep CPU / stutter traces, close this window and
echo       Right-click Collect-Perf-Trace.cmd -^> "Run as Administrator".
echo       (Captures Windows built-in ETW trace.etl alongside game logs.)
echo ===========================================================================
echo.

if not "%~1"=="" goto :run_with_args

echo Choose which preset to profile:
echo   [1] Default / 1440p (Series X)   - GPU / VRAM / hitch trace
echo   [2] MaxFPS  / 720p  (Series S)   - CPU / frame-pacing trace
echo   [3] Current settings (no overrides)
echo.
set "PICK="
set /p "PICK=Enter 1, 2, or 3 [default 1]: "
set "MODE=1440p"
if "%PICK%"=="2" set "MODE=maxfps"
if "%PICK%"=="3" set "MODE=default"

powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool tester -Mode %MODE% -Label tester
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%

:run_with_args
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool tester -Label tester %*
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%
