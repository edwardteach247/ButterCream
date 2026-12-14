@echo off
setlocal EnableExtensions
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\finish-handoff.ps1" %*
exit /b %ERRORLEVEL%