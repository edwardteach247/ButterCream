@echo off
setlocal
title EdwardTeach-Varp - NVIDIA Shader Heap Setup (Run as Administrator)
echo.
echo NOTE: For one-click apply without a UAC prompt, right-click this file and
echo       select "Run as administrator". Otherwise it will detect your GPU VRAM
echo       and offer to elevate automatically when applying.
echo.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\fix-nvidia-shader-heap.ps1" %*
echo.
pause
endlocal
