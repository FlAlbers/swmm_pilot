@echo off
setlocal
pushd "%~dp0..\.."

set "TARGET_ENV=swmm_pilot"
set "FALLBACK_ENV=rl-env"

if /I "%CONDA_DEFAULT_ENV%"=="%TARGET_ENV%" goto build_docs
if /I "%CONDA_DEFAULT_ENV%"=="%FALLBACK_ENV%" goto build_docs

call conda activate %TARGET_ENV% >nul 2>&1
if errorlevel 1 (
    call conda activate %FALLBACK_ENV% >nul 2>&1
    if errorlevel 1 (
        echo.
        echo Could not activate Conda environment "%TARGET_ENV%" or "%FALLBACK_ENV%".
        echo Activate the project environment manually and retry.
        exit /b 1
    )
)

:build_docs
REM Build the Sphinx HTML documentation from the repository root.
if exist docs\_build\html (
    rmdir /s /q docs\_build\html
)

python -m sphinx -W --keep-going -b html docs docs\_build\html
if errorlevel 1 (
    echo.
    echo Docs build failed.
    exit /b %errorlevel%
)

echo.
echo Docs build complete. Open docs\_build\html\index.html

endlocal
