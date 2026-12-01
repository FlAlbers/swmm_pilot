@echo off
setlocal
pushd "%~dp0..\.."

REM Simple Windows entrypoint for the pytest suite.
REM Usage:
REM   scripts\dev\test.bat
REM   scripts\dev\test.bat unit
REM   scripts\dev\test.bat integration
REM   scripts\dev\test.bat all
REM   scripts\dev\test.bat verbose
REM   scripts\dev\test.bat <any extra pytest args>

set "MODE=%~1"
if "%MODE%"=="" set "MODE=all"

if /I "%MODE%"=="unit" (
    python -m pytest tests\unit -v
    goto :eof
)

if /I "%MODE%"=="integration" (
    python -m pytest tests\integration -v -s
    goto :eof
)

if /I "%MODE%"=="all" (
    python -m pytest tests -v
    goto :eof
)

if /I "%MODE%"=="verbose" (
    python -m pytest tests -vv -s
    goto :eof
)

REM Fall through: treat the full argument list as raw pytest args.
python -m pytest %*

