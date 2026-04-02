@echo off
setlocal EnableDelayedExpansion
:: =============================================================================
:: stop.bat - Stop running llama-server
:: =============================================================================

set "PID_FILE=%TEMP%\llama-server.pid"

echo.
echo [INFO] Stopping llama-server...

if not exist "%PID_FILE%" goto :try_pgrep

set /p "PID="<"%PID_FILE%"
tasklist /FI "PID eq %PID%" 2>nul | find "llama" >nul && (
    echo [INFO] Killing PID %PID%...
    taskkill /PID %PID% /F >nul 2>&1
    del "%PID_FILE%" >nul 2>&1
    echo [OK] Server stopped.
    pause
    exit /b 0
)
echo [WARN] PID %PID% not found.
del "%PID_FILE%" >nul 2>&1

:try_pgrep
echo [INFO] Looking for llama-server.exe by name...
taskkill /IM llama-server.exe /F >nul 2>&1 && (
    echo [OK] Killed all llama-server.exe processes.
) || (
    echo [INFO] No llama-server.exe process found.
)
pause
