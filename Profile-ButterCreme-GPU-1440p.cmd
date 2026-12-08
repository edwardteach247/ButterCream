@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
echo ===========================================================================
echo  ButterCreme GPU Pass & Lock Profiler (1440p CardTimes / Diag)
echo  Works without Admin on NVIDIA, AMD, and Intel GPUs.
echo  Outputs Top-20 GPU passes/shaders + idle gaps + lock stats to Markdown.
echo ===========================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\profile\buttercreme-profile.ps1" -Tool cardtimes -Mode 1440p -Label gpu-1440p %*
if errorlevel 1 pause
