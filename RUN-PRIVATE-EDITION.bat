@echo off
title Provenance Lab - private edition (power mode)
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY echo Python was not found. Install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), then double-click this file again.
if not defined PY pause
if not defined PY exit /b 1
if not exist ".venv\Scripts\python.exe" echo Setting up (first time only, a few minutes)...
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
call ".venv\Scripts\activate.bat"
python -m pip install -q --upgrade pip
pip install -q -e .
if errorlevel 1 echo Install failed. Scroll up to see why.
if errorlevel 1 pause
if errorlevel 1 exit /b 1
set PLAB_POWER=1
echo.
echo Provenance Lab is starting at http://127.0.0.1:8000  (power mode on)
echo Leave this window open while you use it. Close it to stop.
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8000"
plab serve
pause
