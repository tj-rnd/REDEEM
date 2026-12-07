@echo off
setlocal
set "PILOT_HOME=%LOCALAPPDATA%\REDEEM\desktop-pilot\v1.0.1"
set "APP_PY=%PILOT_HOME%\venv\Scripts\pythonw.exe"
if not exist "%PILOT_HOME%\venv\REDEEM-pilot-ready" goto setup
if not exist "%APP_PY%" goto setup
set "PYTHONPATH=%~dp0Desktop;%~dp0Code\src"
set "PYTHONNOUSERSITE=1"
set "REDEEM_LOCAL_ROOT=%PILOT_HOME%"
set "REDEEM_RESOURCE_PROFILES="
set "REDEEM_RESOURCE_CATALOGUES="
start "" /D "%PILOT_HOME%" "%APP_PY%" -B -m redeem_desktop.prepare_data
exit /b %errorlevel%

:setup
echo Run Setup-REDEEM-Desktop.cmd from the extracted preview folder first.
pause
exit /b 1

