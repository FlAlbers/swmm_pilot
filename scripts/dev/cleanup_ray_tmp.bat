@echo off
setlocal

rem Remove stale Ray session folders. Refuses to run while Ray processes are active.
rem Ray's temp directory on Windows defaults to %TEMP%\ray; override with RAY_TMP_DIR.

if "%RAY_TMP_DIR%"=="" set "RAY_TMP_DIR=%TEMP%\ray"

if not exist "%RAY_TMP_DIR%" (
    echo Ray temp directory does not exist: %RAY_TMP_DIR%
    exit /b 0
)

tasklist /FI "IMAGENAME eq raylet.exe" | find /I "raylet.exe" >nul && goto :active
tasklist /FI "IMAGENAME eq gcs_server.exe" | find /I "gcs_server.exe" >nul && goto :active

echo Removing stale Ray sessions from %RAY_TMP_DIR%
for /d %%D in ("%RAY_TMP_DIR%\session_*") do (
    echo   %%D
    rmdir /s /q "%%D"
)
if exist "%RAY_TMP_DIR%\session_latest" rmdir /q "%RAY_TMP_DIR%\session_latest" 2>nul || del /q "%RAY_TMP_DIR%\session_latest" 2>nul
echo Cleanup finished.
exit /b 0

:active
echo Active Ray processes detected. Refusing to delete %RAY_TMP_DIR%.
exit /b 1
