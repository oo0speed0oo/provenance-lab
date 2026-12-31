@echo off
title Publish Provenance Lab to GitHub
cd /d "%~dp0"
where git >nul 2>nul || (echo Git is not installed. Get it from https://git-scm.com then run this again. & pause & exit /b 1)
where gh >nul 2>nul || (echo GitHub CLI is not installed. Get it from https://cli.github.com then run this again. & pause & exit /b 1)
gh auth status >nul 2>nul || (echo Sign in first: a browser will open. & gh auth login)
if not exist .git git init -b main
git add .
git commit -m "Initial commit: Provenance Lab" 
gh repo create provenance-lab --public --source=. --push
echo.
echo If it worked, your repo is at https://github.com/oo0speed0oo/provenance-lab
pause
