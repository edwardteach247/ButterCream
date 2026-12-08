@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
echo ===========================================================================
echo  ButterCreme CPU / D3D12 Profiler (MaxFPS Release)
echo  TIP: Right-click -> Run as Administrator to unlock full CPU call-stacks
echo       and WDDM VRAM paging traces in Nsight Systems / Windows ETW.
echo ===========================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool auto -Mode maxfps -Label cpu-maxfps %*
if errorlevel 1 pause
