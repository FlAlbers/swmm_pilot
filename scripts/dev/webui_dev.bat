@echo off
setlocal

rem Start the SWMM Pilot web API and the frontend dev server in separate windows.
rem Uses python and npm from the active environment. Override with
rem SWMM_PILOT_PYTHON and NPM_BIN if needed.

set "REPO_ROOT=%~dp0..\..\"
set "FRONTEND_ROOT=%REPO_ROOT%frontend"
if "%SWMM_PILOT_PYTHON%"=="" (set "ENV_PYTHON=python") else (set "ENV_PYTHON=%SWMM_PILOT_PYTHON%")
if "%NPM_BIN%"=="" (set "ENV_NPM=npm") else (set "ENV_NPM=%NPM_BIN%")

if not exist "%FRONTEND_ROOT%\package.json" (
    echo Could not find frontend package.json:
    echo   %FRONTEND_ROOT%\package.json
    exit /b 1
)

where "%ENV_NPM%" >nul 2>&1 || if not exist "%ENV_NPM%" (
    echo Could not find npm. Install Node.js or set NPM_BIN.
    exit /b 1
)

start "SWMM Pilot API" cmd /k cd /d "%REPO_ROOT%" ^&^& "%ENV_PYTHON%" -m swmm_pilot.webapi
start "SWMM Pilot WebUI" cmd /k cd /d "%FRONTEND_ROOT%" ^&^& "%ENV_NPM%" run dev

endlocal
