@echo off
setlocal EnableDelayedExpansion
:: =============================================================================
:: turboquant-model.bat - TurboQuant KV compression operations
:: Usage: turboquant-model.bat <convert|analyze|benchmark|recommend|list>
:: =============================================================================

set "INSTALL_DIR=%USERPROFILE%\.llama-turbo"
set "MODELS_DIR=%INSTALL_DIR%\models"
set "TQ_BIN=%INSTALL_DIR%\bin\tq_run.exe"

if "%1"=="" goto :usage

set "CMD=%1"
set "MODEL=%2"
set "KV_BITS=%KV_BITS%"
if "%KV_BITS%"=="" set "KV_BITS=1"
set "CTX_SIZE=%CTX_SIZE%"
if "%CTX_SIZE%"=="" set "CTX_SIZE=4096"

:: Verify TurboQuant
if not exist "%TQ_BIN%" (
    echo [ERROR] tq_run.exe not found at %TQ_BIN%
    echo [INFO]  Re-run install.bat first.
    pause
    exit /b 1
)

:: Interactive model selection if not specified
if "%MODEL%"=="" if not "%CMD%"=="list" (
    echo.
    echo [INFO] Available models:
    set /a idx=0
    for %%f in ("%MODELS_DIR%\*.gguf") do (
        set /a idx+=1
        set "MODEL_!idx!=%%f"
        echo   !idx!^) %%~nxf
    )
    if !idx!==0 (
        echo [ERROR] No GGUF models found. Run download-models.bat first.
        pause
        exit /b 1
    )
    set /p "sel=Select model [1-!idx!]: "
    call set "MODEL=%%MODEL_!sel!%%"
)

if /i "%CMD%"=="convert" goto :convert
if /i "%CMD%"=="analyze"  goto :analyze
if /i "%CMD%"=="benchmark" goto :benchmark
if /i "%CMD%"=="recommend" goto :recommend
if /i "%CMD%"=="list" goto :list
goto :usage

:convert
echo.
echo [INFO] Converting %MODEL% to TurboQuant format...
set "OUTPUT=%MODEL:~0,-5%_tq_k%KV_BITS%.gguf"
"%TQ_BIN%" --model "%MODEL%" --output "%OUTPUT%" --kv-bits "%KV_BITS%" --kv-type rht_lloyd_max --ctx-size "%CTX_SIZE%"
echo [OK] Output: %OUTPUT%
pause
exit /b 0

:analyze
echo.
echo [INFO] Running KV compression analysis on %MODEL%...
"%TQ_BIN%" --model "%MODEL%" --mode analyze --kv-bits "%KV_BITS%" --ctx-size "%CTX_SIZE%" --ppl
pause
exit /b 0

:benchmark
echo.
echo [INFO] Benchmarking KV configurations...
for %%b in (1 2 4 8) do (
    echo   KV=%%b-bit...
    "%TQ_BIN%" --model "%MODEL%" --mode bench --kv-bits %%b --ctx-size "%CTX_SIZE%" --bench-metric memory,ppl 2>nul | findstr /i "ppl memory"
)
pause
exit /b 0

:recommend
echo.
echo [INFO] Detecting VRAM...
set "VRAM=0"
for /f "tokens=*" %%v in ('nvidia-smi --query-gpu=memory.free --format=csv^,noheader^,nounits 2^>nul') do set "VRAM=%%v"
echo [INFO] VRAM free: %VRAM% MB
"%TQ_BIN%" --model "%MODEL%" --mode recommend --available-memory-mb "%VRAM%" --ctx-size "%CTX_SIZE%"
pause
exit /b 0

:list
echo.
echo [INFO] Models in %MODELS_DIR%:
echo.
for %%f in ("%MODELS_DIR%\*.gguf") do (
    echo %%~nxf  [%%~zf bytes]
)
pause
exit /b 0

:usage
echo.
echo  Usage: turboquant-model.bat ^<convert^|analyze^|benchmark^|recommend^|list^> [model.gguf]
echo.
echo  Commands:
echo    convert   ^<model.gguf^>  Convert GGUF to TurboQuant compressed format
echo    analyze   ^<model.gguf^>  Run perplexity + KV analysis
echo    benchmark ^<model.gguf^>  Benchmark 1/2/4/8-bit KV configs
echo    recommend ^<model.gguf^>  Recommend settings for your VRAM
echo    list                    List all downloaded models
echo.
echo  Environment:
echo    KV_BITS=1  (1^|2^|4^|8)
echo    CTX_SIZE=4096
echo.
pause
exit /b 1
