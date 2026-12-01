@echo off
setlocal

rem Build the frontend and copy the compiled assets into src\swmm_pilot\webui_static.
rem Uses python from the active environment (override with SWMM_PILOT_PYTHON);
rem the build script finds npm on PATH or via NPM_BIN.

set "REPO_ROOT=%~dp0..\..\"
if "%SWMM_PILOT_PYTHON%"=="" (set "ENV_PYTHON=python") else (set "ENV_PYTHON=%SWMM_PILOT_PYTHON%")

if not exist "%REPO_ROOT%frontend\package.json" (
    echo Could not find frontend package.json:
    echo   %REPO_ROOT%frontend\package.json
    exit /b 1
)

cd /d "%REPO_ROOT%"
"%ENV_PYTHON%" -m scripts.web.build_webui_static

endlocal
