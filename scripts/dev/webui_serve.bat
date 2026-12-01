@echo off
setlocal

rem Start the packaged web UI from Python only.
rem Uses python from the active environment (override with SWMM_PILOT_PYTHON).

set "REPO_ROOT=%~dp0..\..\"
if "%SWMM_PILOT_PYTHON%"=="" (set "ENV_PYTHON=python") else (set "ENV_PYTHON=%SWMM_PILOT_PYTHON%")
set "STATIC_INDEX=%REPO_ROOT%src\swmm_pilot\webui_static\index.html"

if not exist "%STATIC_INDEX%" (
    echo Built web UI not found:
    echo   %STATIC_INDEX%
    echo Run scripts\dev\webui_build.bat first.
    exit /b 1
)

cd /d "%REPO_ROOT%"
"%ENV_PYTHON%" -m swmm_pilot.webui

endlocal
