@echo off
rem Remove the startup shortcut created by install_autostart.bat.
set "LINK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\VisionGuidedScrewdriving.lnk"
if exist "%LINK%" (
  del "%LINK%"
  echo Startup shortcut removed.
) else (
  echo No startup shortcut found.
)
pause
