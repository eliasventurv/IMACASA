@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 (set "PYTHON=python") else (set "PYTHON=py")
%PYTHON% --version
if errorlevel 1 (
 echo Instala Python y vuelve a ejecutar este archivo.
 pause
 exit /b 1
)
%PYTHON% dashboard_server.py
pause
