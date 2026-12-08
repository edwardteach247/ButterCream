@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
echo ===========================================================================
echo  ButterCreme GPU Pass ^& Lock Profiler (1440p)
echo  Works without Admin on NVIDIA, AMD, and Intel GPUs.
echo  Outputs Top-20 GPU passes/shaders + idle gaps + lock stats to Markdown.
echo ===========================================================================
echo.

if not "%~1"=="" goto :run_args

echo Choose capture mode:
echo   [1] Automated 60s baseline  (hands-free; game closes automatically when done)
echo   [2] Automated 20s quick run (hands-free; game closes automatically when done)
echo   [3] Manual play (unlimited; play as long as you want and close when done)
echo.
set "PICK="
set /p "PICK=Enter 1, 2, or 3 [default 1]: "

if "%PICK%"=="2" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool cardtimes -Mode 1440p -DurationSeconds 20 -Label gpu-1440p-20s
) else if "%PICK%"=="3" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool tester -Mode 1440p -DurationSeconds 30 -Label gpu-1440p-manual -SkipZip
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool cardtimes -Mode 1440p -DurationSeconds 60 -Label gpu-1440p-60s
)
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%

:run_args
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool cardtimes -Mode 1440p -Label gpu-1440p %*
if errorlevel 1 pause
exit /b %ERRORLEVEL%
