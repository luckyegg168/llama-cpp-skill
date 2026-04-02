@echo off
setlocal EnableDelayedExpansion
:: =============================================================================
:: download-models.bat - Download Qwen3.5 and Gemma3 GGUF models
:: =============================================================================

set "INSTALL_DIR=%USERPROFILE%\.llama-turbo"
set "MODELS_DIR=%INSTALL_DIR%\models"

if not exist "%MODELS_DIR%" mkdir "%MODELS_DIR%"

echo.
echo  ============================================================
echo    Model Downloader - llama.cpp + TurboQuant
echo  ============================================================
echo.
echo  Available models:
echo  1) Qwen3.5-0.5B-Instruct     Q4_K_M   ~400 MB  (CPU-friendly)
echo  2) Qwen3.5-1.7B-Instruct     Q4_K_M   ~1.2 GB
echo  3) Qwen3.5-4B-Instruct       Q4_K_M   ~2.6 GB
echo  4) Qwen3.5-7B-Instruct       Q4_K_M   ~4.7 GB
echo  5) Qwen3.5-7B-Instruct       Q8_0     ~8.1 GB
echo  6) Qwen3.5-14B-Instruct      Q4_K_M   ~9.2 GB
echo  7) Gemma3-4B-Instruct        Q4_K_M   ~2.5 GB
echo  8) Download all models
echo  q) Quit
echo.
set /p "choice=Select model [1-8 or q]: "

if /i "%choice%"=="q" exit /b 0
if "%choice%"=="1" call :download "Qwen/Qwen3.5-0.5B-Instruct-GGUF" "qwen3.5-0.5b-instruct-q4_k_m.gguf"
if "%choice%"=="2" call :download "Qwen/Qwen3.5-1.7B-Instruct-GGUF" "qwen3.5-1.7b-instruct-q4_k_m.gguf"
if "%choice%"=="3" call :download "Qwen/Qwen3.5-4B-Instruct-GGUF" "qwen3.5-4b-instruct-q4_k_m.gguf"
if "%choice%"=="4" call :download "Qwen/Qwen3.5-7B-Instruct-GGUF" "qwen3.5-7b-instruct-q4_k_m.gguf"
if "%choice%"=="5" call :download "Qwen/Qwen3.5-7B-Instruct-GGUF" "qwen3.5-7b-instruct-q8_0.gguf"
if "%choice%"=="6" call :download "Qwen/Qwen3.5-14B-Instruct-GGUF" "qwen3.5-14b-instruct-q4_k_m.gguf"
if "%choice%"=="7" call :download "google/gemma-3-4b-it-GGUF" "gemma-3-4b-it-q4_k_m.gguf"
if "%choice%"=="8" (
    call :download "Qwen/Qwen3.5-0.5B-Instruct-GGUF" "qwen3.5-0.5b-instruct-q4_k_m.gguf"
    call :download "Qwen/Qwen3.5-1.7B-Instruct-GGUF" "qwen3.5-1.7b-instruct-q4_k_m.gguf"
    call :download "Qwen/Qwen3.5-4B-Instruct-GGUF" "qwen3.5-4b-instruct-q4_k_m.gguf"
)

echo.
echo [INFO] Models directory: %MODELS_DIR%
echo [INFO] Listing downloaded models:
dir /b "%MODELS_DIR%\*.gguf" 2>nul || echo (none found)
pause
exit /b 0

:download
set "REPO=%~1"
set "FILE=%~2"
set "DEST=%MODELS_DIR%\%FILE%"
echo.
echo [INFO] Downloading %FILE%...
if exist "%DEST%" (
    echo [INFO] Already exists: %DEST%
    exit /b 0
)
:: Try huggingface-cli first
huggingface-cli download "%REPO%" "%FILE%" --local-dir "%MODELS_DIR%" 2>nul && (
    echo [OK] Downloaded: %FILE%
    exit /b 0
)
:: Fallback: llama-cli with -hf
"%INSTALL_DIR%\bin\llama-cli.exe" -hf "%REPO%/%FILE%" -o "%DEST%" 2>nul && (
    echo [OK] Downloaded: %FILE%
    exit /b 0
)
:: Last resort: PowerShell https
echo [INFO] Trying direct download...
powershell -Command "& {Invoke-WebRequest -Uri 'https://huggingface.co/%REPO%/resolve/main/%FILE%' -OutFile '%DEST%' -Headers @{Authorization='Bearer $env:HF_TOKEN'}}" 2>nul && (
    echo [OK] Downloaded: %FILE%
) || echo [ERROR] Download failed: %FILE%
exit /b 0
