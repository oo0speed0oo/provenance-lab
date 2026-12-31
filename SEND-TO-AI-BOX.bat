@echo off
title Send Provenance Lab to your AI box (over Tailscale)
cd /d "%~dp0"
echo This copies Provenance Lab to your AI box and installs it there.
echo Your PC and the box must both be signed in to Tailscale.
echo.
set /p BOX=Tailscale name or IP of the box (like 100.101.102.103 or my-box): 
set /p USR=Username on the box: 
echo.
echo [1/3] Packing the project...
tar -czf "%TEMP%\provenance-lab.tgz" --exclude=.venv --exclude=__pycache__ --exclude=.git -C "%~dp0.." provenance-lab
if errorlevel 1 echo Packing failed.
if errorlevel 1 pause
if errorlevel 1 exit /b 1
echo [2/3] Sending (you may be asked for the box password)...
scp "%TEMP%\provenance-lab.tgz" %USR%@%BOX%:~/
if errorlevel 1 echo Could not reach the box. Check the name/IP, that Tailscale is on, and that SSH is enabled on the box.
if errorlevel 1 pause
if errorlevel 1 exit /b 1
echo [3/3] Installing on the box (first time takes a few minutes)...
ssh %USR%@%BOX% "tar -xzf provenance-lab.tgz && cd provenance-lab && python3 -m venv .venv && . .venv/bin/activate && pip install -q -e . && echo INSTALLED"
if errorlevel 1 echo Install failed. Scroll up for the reason. The box needs Python 3.10+ (and python3-venv on Ubuntu/Debian).
if errorlevel 1 pause
if errorlevel 1 exit /b 1
echo.
echo Done. To start it, run this (it listens only on the box's Tailscale address):
echo   ssh %USR%@%BOX% "cd provenance-lab && . .venv/bin/activate && PLAB_POWER=1 plab serve --host $(tailscale ip -4 | head -n1)"
echo Then open  http://%BOX%:8000  in your browser on this PC.
echo (For video, install ffmpeg on the box: sudo apt install ffmpeg)
echo.
pause
