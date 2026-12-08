@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
echo ===========================================================================
echo  ButterCreme Tracy Profiler Launcher (Tracy 0.14.1 on 127.0.0.1:8086)
echo  Set LARP_TRACY_FINE=1 before launching for hot per-draw/call zones.
echo  Build once with: cargo build --profile tracy -p larp --features tracy
echo ===========================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool tracy -Mode maxfps -Label tracy-maxfps %*
if errorlevel 1 pause
