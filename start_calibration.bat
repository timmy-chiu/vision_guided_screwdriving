@echo off
rem Opens the calibration window (live picture, screw holes, robot position;
rem add --target for the printed target sheet).
rem Close pylon Viewer first: only one program can use the camera.
setlocal
title Calibration - close the calibration window, not this one
cd /d "%~dp0"

rem Conda environment used when there is no .venv in this folder.
set "CONDA_ENV=%USERPROFILE%\.conda\envs\lensvision"

set "PYTHON=python"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else if exist "%CONDA_ENV%\python.exe" (
    set "PYTHON=%CONDA_ENV%\python.exe"
    rem Same as conda activate: without Library\bin OpenCV misses its DLLs.
    set "PATH=%CONDA_ENV%;%CONDA_ENV%\Library\bin;%CONDA_ENV%\Scripts;%PATH%"
)

echo Close the calibration window to finish, not this one: otherwise pylon
echo Viewer shows no picture until TriggerMode is set to Off by hand.
echo.
"%PYTHON%" -u calibration_gui.py %*
if errorlevel 1 (
    echo.
    echo The calibration window stopped with an error, see above.
    pause
)
