@echo off
setlocal

pushd "%~dp0..\.."

rem Uses python from the active environment and the tracking store under
rem SWMM_PILOT_SHARED_ROOT (default: this repository).
if "%SWMM_PILOT_SHARED_ROOT%"=="" (set "SHARED_ROOT=%CD%") else (set "SHARED_ROOT=%SWMM_PILOT_SHARED_ROOT%")
set "TRACKING_DIR=%SHARED_ROOT%\tracking"
if not exist "%TRACKING_DIR%" mkdir "%TRACKING_DIR%"

start "" /b python -m mlflow ui --backend-store-uri sqlite:///%TRACKING_DIR:\=/%/mlflow.db --host 127.0.0.1 --port 5000
