@echo off
setlocal EnableExtensions
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\fast-iter.ps1" %*
exit /b %ERRORLEVEL%