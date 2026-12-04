@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 (set "PYTHON=python") else (set "PYTHON=py")
%PYTHON% -m pip install -r requirements.txt
pause
