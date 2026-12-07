@echo off
rem ThermoTwin one-click launcher: double-click this file.
rem Optional: start.bat <port>   (default 18765)
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch.ps1" %*
if errorlevel 1 pause
