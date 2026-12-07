@echo off
setlocal
cd /d "%~dp0"
set "demo_python=python"
if exist ".venv\Scripts\python.exe" set "demo_python=.venv\Scripts\python.exe"
"%demo_python%" "App\demo_launcher.py"
exit /b %errorlevel%
