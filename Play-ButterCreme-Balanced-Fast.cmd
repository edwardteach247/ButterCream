@echo off
setlocal EnableExtensions DisableDelayedExpansion

if not defined LARP_FAST_PLAY set "LARP_FAST_PLAY=1"
if not defined LARP_FAST_PLAY_BASE set "LARP_FAST_PLAY_BASE=512"

echo [Fast-Play] LARP_FAST_PLAY=%LARP_FAST_PLAY% LARP_FAST_PLAY_BASE=%LARP_FAST_PLAY_BASE%
call "%~dp0Play-ButterCreme-Balanced.cmd" %*
exit /b %ERRORLEVEL%
