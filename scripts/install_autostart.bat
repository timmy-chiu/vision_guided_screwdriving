@echo off
rem Run start_vision.bat whenever this user logs on, and keep the PC from sleeping.
rem No administrator rights needed. Undo with uninstall_autostart.bat.
setlocal
set "TARGET=%~dp0..\start_vision.bat"
for %%I in ("%TARGET%") do set "TARGET=%%~fI"
for %%I in ("%~dp0..") do set "WORKDIR=%%~fI"
set "LINK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\VisionGuidedScrewdriving.lnk"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:LINK);" ^
  "$s.TargetPath = $env:TARGET; $s.WorkingDirectory = $env:WORKDIR; $s.WindowStyle = 1;" ^
  "$s.Description = 'Vision Guided Screwdriving'; $s.Save()"
if errorlevel 1 (
  echo Failed to create the startup shortcut.
  pause
  exit /b 1
)
echo Startup shortcut created: %LINK%
echo   -^> %TARGET%

rem Never sleep or hibernate on AC power (screen may still turn off).
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
echo Sleep and hibernate on AC power disabled.

pause
