@echo off
setlocal
if /I not "%PROCESSOR_ARCHITECTURE%"=="AMD64" (
    echo Use a native Windows x64 Command Prompt to set up REDEEM Desktop.
    exit /b 1
)
if not defined LOCALAPPDATA (
    echo Windows did not provide a per-user LocalAppData folder.
    exit /b 1
)
set "ADD_BM4D="
set "ADD_QA="
:options
if "%~1"=="" goto files
if /I "%~1"=="--with-bm4d" goto bm4d_option
if /I "%~1"=="--qa" goto qa_option
echo Usage: Setup-REDEEM-Desktop.cmd [--with-bm4d] [--qa]
exit /b 2
:bm4d_option
set "ADD_BM4D=1"
shift
goto options
:qa_option
set "ADD_QA=1"
shift
goto options

:files
set "PILOT_HOME=%LOCALAPPDATA%\REDEEM\desktop-pilot\v1.0.0"
set "PILOT_UV=%PILOT_HOME%\tools\uv.exe"
set "PILOT_ENV=%PILOT_HOME%\venv"
set "PILOT_PY=%PILOT_ENV%\Scripts\python.exe"
set "UV_CACHE_DIR=%PILOT_HOME%\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%PILOT_HOME%\python"
set "UV_PYTHON_INSTALL_MIRROR="
set "UV_PYTHON_DOWNLOADS_JSON_URL="
set "UV_OFFLINE="
set "UV_LINK_MODE=copy"
if defined ADD_BM4D (
    echo This optional install downloads BM4D from PyPI. Use is limited to the upstream terms.
    echo Read THIRD-PARTY.md and https://webpages.tuni.fi/foi/GCF-BM3D/legal_notice.html
    choice /C YN /N /M "Proceed with BM4D under its terms? [Y/N] "
    if errorlevel 2 exit /b 2
    if not errorlevel 1 exit /b 2
)

powershell.exe -NoProfile -Command ^
    "$ErrorActionPreference = 'Stop';" ^
    "function Get-Sha256($path) {" ^
    "    $stream = [IO.File]::OpenRead($path); $hasher = [Security.Cryptography.SHA256]::Create();" ^
    "    try { [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-','') }" ^
    "    finally { $hasher.Dispose(); $stream.Dispose() }" ^
    "};" ^
    "$exeHash = '9F9F3631112F847C81B2063637CE01F4DD8D65E8AC2A8F4BB1C121F7EFFA5C76';" ^
    "if ([IO.File]::Exists($env:PILOT_UV) -and (Get-Sha256 $env:PILOT_UV) -eq $exeHash) { exit 0 };" ^
    "$tools = [IO.Path]::GetDirectoryName($env:PILOT_UV);" ^
    "$scratch = [IO.Path]::Combine($tools, [guid]::NewGuid().ToString());" ^
    "[void][IO.Directory]::CreateDirectory($scratch);" ^
    "$zip = [IO.Path]::Combine($scratch,'uv.zip'); $exe = [IO.Path]::Combine($scratch,'uv.exe');" ^
    "$asset = 'uv/releases/download/0.13.10/uv-x86_64-pc-windows-msvc.zip';" ^
    "$origins = 'https://releases.astral.sh/github/', 'https://github.com/astral-sh/';" ^
    "try {" ^
    "    foreach ($origin in $origins) {" ^
    "        Write-Host ('Downloading verified uv from ' + $origin);" ^
    "        & curl.exe --fail --location --silent --show-error --connect-timeout 12 --max-time 45 --output $zip ($origin + $asset);" ^
    "        if ($LASTEXITCODE -eq 0) { break }" ^
    "    };" ^
    "    if ($LASTEXITCODE -ne 0) { throw 'Could not download Astral uv. Check the network and retry.' };" ^
    "    $zipHash = '297B3881FE1ADFB922BECC2C1613202ABB41DC83EA5FF43D472AA087CA1F8683';" ^
    "    if ((Get-Sha256 $zip) -ne $zipHash) { throw 'Astral uv ZIP checksum mismatch.' };" ^
    "    Add-Type -AssemblyName System.IO.Compression.FileSystem;" ^
    "    $archive = [IO.Compression.ZipFile]::OpenRead($zip);" ^
    "    try { [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry('uv.exe'), $exe) }" ^
    "    finally { $archive.Dispose() };" ^
    "    if ((Get-Sha256 $exe) -ne $exeHash) { throw 'Astral uv.exe checksum mismatch.' };" ^
    "    [IO.File]::Copy($exe, $env:PILOT_UV, $true)" ^
    "} finally { [IO.File]::Delete($zip); [IO.File]::Delete($exe); [IO.Directory]::Delete($scratch) }"
if errorlevel 1 goto failed

"%PILOT_UV%" --no-config python install --no-bin 3.12.16
if errorlevel 1 goto failed
"%PILOT_UV%" --no-config venv --allow-existing --python 3.12.16 --managed-python "%PILOT_ENV%"
if errorlevel 1 goto failed
"%PILOT_UV%" --no-config pip install --python "%PILOT_PY%" --no-index --no-deps --only-binary :all: --require-hashes -r "%~dp0requirements-win-pilot.txt"
if errorlevel 1 goto failed
if defined ADD_BM4D (
    "%PILOT_UV%" --no-config pip install --python "%PILOT_PY%" --no-index --no-deps --only-binary :all: --require-hashes -r "%~dp0requirements-win-bm4d.txt"
    if errorlevel 1 goto failed
)
if defined ADD_QA (
    "%PILOT_UV%" --no-config pip install --python "%PILOT_PY%" --no-index --no-deps --only-binary :all: --require-hashes -r "%~dp0QA\requirements-win-qa.txt"
    if errorlevel 1 goto failed
)
"%PILOT_UV%" --no-config pip check --python "%PILOT_PY%"
if errorlevel 1 goto failed
> "%PILOT_ENV%\REDEEM-pilot-ready" echo DEV-20261203-003 v1.0.0
if errorlevel 1 goto failed
echo Setup complete. Open REDEEM Desktop.cmd from the extracted preview folder.
exit /b 0

:failed
echo REDEEM setup stopped. Review the error above, then retry from this folder.
exit /b 1

