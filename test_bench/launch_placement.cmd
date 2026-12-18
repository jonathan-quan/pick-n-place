@echo off
cd /d "%~dp0"
if defined SO101_PYTHON goto run
if not exist "%~dp0..\.venv\Scripts\python.exe" goto system_python
set "SO101_PYTHON=%~dp0..\.venv\Scripts\python.exe"
goto run
:system_python
set "SO101_PYTHON=python"
:run
"%SO101_PYTHON%" -B dashboard_placement.py %*
exit /b %errorlevel%