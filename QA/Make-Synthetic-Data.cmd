@echo off
setlocal
if "%~1"=="" (
    echo Usage: Make-Synthetic-Data.cmd ^<new output folder^>
    exit /b 2
)
set "APP_PY=%LOCALAPPDATA%\REDEEM\desktop-pilot\v1.0.0\venv\Scripts\python.exe"
if not exist "%APP_PY%" (
    echo Run Setup-REDEEM-Desktop.cmd --qa first.
    exit /b 1
)
set "PYTHONPATH=%~dp0..\Desktop;%~dp0..\Code\src;%~dp0..\Desktop\tests"
set "PYTHONNOUSERSITE=1"
"%APP_PY%" -B "%~dp0generate_synthetic.py" "%~1"
exit /b %errorlevel%

