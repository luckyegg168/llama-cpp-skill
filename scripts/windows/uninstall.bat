@echo off
setlocal EnableDelayedExpansion
:: =============================================================================
:: uninstall.bat - Remove llama.cpp + TurboQuant.cpp installation
:: =============================================================================

set "INSTALL_DIR=%USERPROFILE%\.llama-turbo"

echo.
echo  ============================================================
echo    llama.cpp + TurboQuant Uninstaller
echo  ============================================================
echo.
echo  This will remove: %INSTALL_DIR%
echo  WARNING: Models inside this folder will also be deleted.
echo.
set /p "confirm=Continue? [y/N]: "
if /i not "%confirm%"=="y" (
    echo [INFO] Cancelled.
    pause
    exit /b 0
)

:: Stop server first
echo [INFO] Stopping any running server...
call "%~dp0stop.bat" >nul 2>&1 || true

:: Remove installation directory
echo [INFO] Removing %INSTALL_DIR%...
if exist "%INSTALL_DIR%" (
    rd /s /q "%INSTALL_DIR%"
    echo [OK] Removed %INSTALL_DIR%
) else (
    echo [INFO] Directory not found: %INSTALL_DIR%
)

:: Remove from user PATH
echo [INFO] Removing from PATH...
powershell -Command "& {
    $binPath = '%INSTALL_DIR%\bin'
    $current = [System.Environment]::GetEnvironmentVariable('PATH','User')
    $entries = $current -split ';' | Where-Object { $_ -ne '' -and $_ -notlike '*llama-turbo*' }
    $newPath = $entries -join ';'
    [System.Environment]::SetEnvironmentVariable('PATH', $newPath, 'User')
    Write-Host '[OK] PATH cleaned.'
}" 2>nul

echo.
echo [OK] Uninstall complete. Open a new terminal to reload PATH.
pause
