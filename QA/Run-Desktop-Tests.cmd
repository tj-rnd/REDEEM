@echo off
setlocal
set "PILOT_HOME=%LOCALAPPDATA%\REDEEM\desktop-pilot\v1.0.1"
set "APP_PY=%PILOT_HOME%\venv\Scripts\python.exe"
if not exist "%PILOT_HOME%\venv\REDEEM-pilot-ready" (
    echo Run Setup-REDEEM-Desktop.cmd --qa first.
    exit /b 1
)
set "PYTHONPATH=%~dp0..\Desktop;%~dp0..\Code\src"
set "PYTHONNOUSERSITE=1"
set "QT_QPA_PLATFORM=offscreen"
set "REDEEM_LOCAL_ROOT=%PILOT_HOME%"
set "REDEEM_RESOURCE_PROFILES="
set "REDEEM_RESOURCE_CATALOGUES="
"%APP_PY%" -B -m pytest "%~dp0..\Desktop\tests" -q -p no:cacheprovider
if errorlevel 1 exit /b 1
"%APP_PY%" -B "%~dp0smoke_synthetic.py"
exit /b %errorlevel%

