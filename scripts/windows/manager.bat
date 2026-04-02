@echo off
setlocal EnableDelayedExpansion
:: =============================================================================
:: manager.bat - Interactive management console for llama.cpp + TurboQuant
:: =============================================================================

set "INSTALL_DIR=%USERPROFILE%\.llama-turbo"
set "MODELS_DIR=%INSTALL_DIR%\models"
set "SCRIPTS_DIR=%~dp0"
set "PID_FILE=%TEMP%\llama-server.pid"

:main_menu
cls
echo.
echo  =======================================================
echo    llama.cpp + TurboQuant Management Console (Windows)
echo  =======================================================
echo.

:: Server status
set "STATUS=STOPPED"
set "STATUS_COLOR="
if exist "%PID_FILE%" (
    set /p "PID="<"%PID_FILE%"
    tasklist /FI "PID eq !PID!" 2>nul | find "llama" >nul && (
        set "STATUS=RUNNING (PID !PID!)"
    )
)
echo   Server status : !STATUS!

:: GPU info
for /f "tokens=*" %%g in ('nvidia-smi --query-gpu=name^,memory.used^,memory.total --format=csv^,noheader 2^>nul') do (
    echo   GPU           : %%g
)

:: RAM
for /f "skip=1 tokens=2" %%r in ('wmic OS get FreePhysicalMemory') do (
    set /a "FREE_MB=%%r/1024" 2>nul
    if defined FREE_MB echo   Free RAM      : !FREE_MB! MB
    goto :ram_done
)
:ram_done

echo.
echo   Actions:
echo   1) Start server
echo   2) Stop server
echo   3) Restart server
echo   4) List models
echo   5) Download a model
echo   6) TurboQuant operations
echo   7) View server logs
echo   8) Open WebUI in browser
echo   q) Quit
echo.
set /p "choice=  Select option: "

if /i "%choice%"=="q" (
    echo Bye!
    exit /b 0
)
if "%choice%"=="1" (
    call "%SCRIPTS_DIR%start.bat"
    goto :main_menu
)
if "%choice%"=="2" (
    call "%SCRIPTS_DIR%stop.bat"
    goto :main_menu
)
if "%choice%"=="3" (
    call "%SCRIPTS_DIR%stop.bat" >nul 2>&1
    timeout /t 2 /nobreak >nul
    call "%SCRIPTS_DIR%start.bat"
    goto :main_menu
)
if "%choice%"=="4" (
    echo.
    echo   Models in %MODELS_DIR%:
    echo.
    for %%f in ("%MODELS_DIR%\*.gguf") do (
        echo   %%~nxf
    )
    pause
    goto :main_menu
)
if "%choice%"=="5" (
    call "%SCRIPTS_DIR%download-models.bat"
    goto :main_menu
)
if "%choice%"=="6" goto :tq_menu
if "%choice%"=="7" (
    if exist "%TEMP%\llama-server.log" (
        echo.
        echo   --- Last 20 lines of server log ---
        powershell -Command "& {Get-Content '%TEMP%\llama-server.log' -Tail 20}"
        echo   -----------------------------------
    ) else (
        echo   No log file found.
    )
    pause
    goto :main_menu
)
if "%choice%"=="8" (
    start "" "http://127.0.0.1:8080"
    goto :main_menu
)
goto :main_menu

:tq_menu
cls
echo.
echo   TurboQuant Operations:
echo   1) Convert model (GGUF to TQ compressed)
echo   2) Analyze model (perplexity + KV stats)
echo   3) Benchmark KV configurations
echo   4) Recommend settings for my VRAM
echo   b) Back
echo.
set /p "tq_choice=  Select: "
if /i "%tq_choice%"=="b" goto :main_menu
if "%tq_choice%"=="1" call "%SCRIPTS_DIR%turboquant-model.bat" convert
if "%tq_choice%"=="2" call "%SCRIPTS_DIR%turboquant-model.bat" analyze
if "%tq_choice%"=="3" call "%SCRIPTS_DIR%turboquant-model.bat" benchmark
if "%tq_choice%"=="4" call "%SCRIPTS_DIR%turboquant-model.bat" recommend
goto :main_menu
