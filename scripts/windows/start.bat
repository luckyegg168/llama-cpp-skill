@echo off
setlocal EnableDelayedExpansion
:: =============================================================================
:: start.bat - Start llama-server as background process
:: =============================================================================

set "INSTALL_DIR=%USERPROFILE%\.llama-turbo"
set "MODELS_DIR=%INSTALL_DIR%\models"
set "PID_FILE=%TEMP%\llama-server.pid"
set "LOG_FILE=%TEMP%\llama-server.log"

set "PORT=%PORT%"
if "%PORT%"=="" set "PORT=8080"
set "HOST=%HOST%"
if "%HOST%"=="" set "HOST=127.0.0.1"
set "N_GPU_LAYERS=%N_GPU_LAYERS%"
if "%N_GPU_LAYERS%"=="" set "N_GPU_LAYERS=99"
set "CTX_SIZE=%CTX_SIZE%"
if "%CTX_SIZE%"=="" set "CTX_SIZE=8192"

:: Check if already running
if exist "%PID_FILE%" (
    set /p "OLD_PID="<"%PID_FILE%"
    tasklist /FI "PID eq !OLD_PID!" 2>nul | find "llama" >nul && (
        echo [WARN] Server already running with PID !OLD_PID!
        echo [INFO] Stop it first with: stop.bat
        pause
        exit /b 0
    )
)

:: Find model
set "MODEL=%MODEL%"
if "%MODEL%"=="" (
    :: Auto-select first GGUF
    for %%f in ("%MODELS_DIR%\*.gguf") do (
        set "MODEL=%%f"
        goto :found_model
    )
    echo [ERROR] No GGUF model found in %MODELS_DIR%
    echo [INFO]  Run download-models.bat first.
    pause
    exit /b 1
)
:found_model

echo.
echo [INFO] Starting llama-server...
echo [INFO] Model: %MODEL%
echo [INFO] Port : %HOST%:%PORT%
echo [INFO] Log  : %LOG_FILE%
echo.

:: Start as background process
start /B "" "%INSTALL_DIR%\bin\llama-server.exe" ^
    --model "%MODEL%" ^
    --host "%HOST%" ^
    --port "%PORT%" ^
    --n-gpu-layers "%N_GPU_LAYERS%" ^
    --ctx-size "%CTX_SIZE%" ^
    > "%LOG_FILE%" 2>&1

:: Save PID
powershell -Command "& {Start-Sleep 1; $id=(Get-WmiObject Win32_Process | Where-Object {$_.Name -like 'llama-server*'} | Select-Object -First 1 -ExpandProperty ProcessId); $id | Set-Content '%PID_FILE%'}" 2>nul

:: Wait for health check
echo [INFO] Waiting for server to be ready...
set /a MAX_WAIT=30
set /a WAITED=0
:health_loop
timeout /t 1 /nobreak >nul
curl -sf "http://%HOST%:%PORT%/health" >nul 2>&1 && goto :ready
set /a WAITED+=1
if %WAITED% GEQ %MAX_WAIT% (
    echo [ERROR] Server did not start within %MAX_WAIT% seconds.
    echo [INFO]  Check log: %LOG_FILE%
    pause
    exit /b 1
)
goto :health_loop

:ready
echo.
echo  ============================================================
echo  [OK] Server is running!
echo  WebUI : http://%HOST%:%PORT%
echo  API   : http://%HOST%:%PORT%/v1
echo  Logs  : %LOG_FILE%
echo  ============================================================
echo.
pause
