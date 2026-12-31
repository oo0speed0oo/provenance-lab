@echo off
title Provenance Lab - browser edition (test copy)
cd /d "%~dp0web-static"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY echo Python was not found. Install it from https://www.python.org/downloads/ then double-click this file again.
if not defined PY pause
if not defined PY exit /b 1
echo This is only a local test copy of the website version: http://localhost:8080
echo Leave this window open while you use it. Close it to stop.
start "" cmd /c "timeout /t 2 >nul & start http://localhost:8080"
%PY% -m http.server 8080
pause
