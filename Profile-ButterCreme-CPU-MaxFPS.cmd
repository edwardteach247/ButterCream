@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
echo ===========================================================================
echo  ButterCreme CPU / D3D12 Profiler (MaxFPS Release)
echo  TIP: Right-click -^> Run as Administrator to unlock full CPU call-stacks
echo       (PDB symbolicated), WDDM VRAM trace, and 1kHz hardware GPU metrics.
echo ===========================================================================
echo.

if not "%~1"=="" goto :run_args

echo Choose capture mode:
echo   [1] Automated 60s baseline  (hands-free; game closes automatically when done)
echo   [2] Automated 20s quick run (hands-free; game closes automatically when done)
echo   [3] Manual play (unlimited; press ENTER in-world for 30s ETW, or close when done)
echo.
set "PICK="
set /p "PICK=Enter 1, 2, or 3 [default 1]: "

if "%PICK%"=="2" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool auto -Mode maxfps -DurationSeconds 20 -Label cpu-maxfps-20s
) else if "%PICK%"=="3" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool tester -Mode maxfps -DurationSeconds 30 -Label cpu-maxfps-manual -SkipZip
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool auto -Mode maxfps -DurationSeconds 60 -Label cpu-maxfps-60s
)
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%

:run_args
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool auto -Mode maxfps -Label cpu-maxfps %*
if errorlevel 1 pause
exit /b %ERRORLEVEL%
