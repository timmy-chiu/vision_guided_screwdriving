@echo off
rem Starts the vision program and restarts it whenever it exits or crashes.
rem Switch to the production flow later by changing ENTRY below.
setlocal
title Vision Guided Screwdriving
cd /d "%~dp0"

set "ENTRY=flow_test_runner.py"
set "RESTART_DELAY_S=10"

set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"

:loop
echo [%date% %time%] starting %ENTRY%
"%PYTHON%" -u "%ENTRY%"
echo [%date% %time%] %ENTRY% exited with code %errorlevel%, restarting in %RESTART_DELAY_S% s
echo Close this window to stop.
timeout /t %RESTART_DELAY_S% /nobreak >nul
goto loop
