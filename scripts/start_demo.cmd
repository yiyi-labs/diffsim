@echo off
setlocal
pushd "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Project environment is missing. See README.md.
  popd
  exit /b 1
)
set "thermo_port=18765"
if not "%~1"=="" set "thermo_port=%~1"
echo ThermoTwin Studio: http://127.0.0.1:%thermo_port%
echo Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m uvicorn thermotwin.server:app --app-dir src --host 127.0.0.1 --port %thermo_port%
set "thermo_exit=%errorlevel%"
popd
exit /b %thermo_exit%
