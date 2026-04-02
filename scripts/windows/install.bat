@echo off
setlocal EnableDelayedExpansion
:: =============================================================================
:: install.bat - Install llama.cpp + TurboQuant.cpp on Windows
:: =============================================================================

set "INSTALL_DIR=%USERPROFILE%\.llama-turbo"
set "SRC_DIR=%INSTALL_DIR%\src"
set "MODELS_DIR=%INSTALL_DIR%\models"
set "VENV_DIR=%INSTALL_DIR%\venv"

echo.
echo  ============================================================
echo    llama.cpp + TurboQuant.cpp Installer for Windows
echo  ============================================================
echo.

:: Check prerequisites
echo [INFO] Checking prerequisites...

where git >nul 2>&1 || ( echo [ERROR] Git not found. Install from https://git-scm.com && pause && exit /b 1 )
where cmake >nul 2>&1 || ( echo [ERROR] CMake not found. Install from https://cmake.org && pause && exit /b 1 )
where python >nul 2>&1 || ( echo [ERROR] Python not found. Install from https://python.org && pause && exit /b 1 )

echo [OK] Git, CMake, Python found.

:: Detect GPU
set "CMAKE_EXTRA="
nvidia-smi >nul 2>&1 && (
    echo [INFO] NVIDIA GPU detected - enabling CUDA...
    set "CMAKE_EXTRA=-DGGML_CUDA=ON"
    set "TQ_EXTRA=-DTQ_BUILD_CUDA=ON"
) || (
    vulkaninfo >nul 2>&1 && (
        echo [INFO] Vulkan detected - enabling Vulkan backend...
        set "CMAKE_EXTRA=-DGGML_VULKAN=ON"
        set "TQ_EXTRA=-DTQ_BUILD_VULKAN=ON"
    ) || (
        echo [INFO] No GPU detected - using CPU backend...
        set "CMAKE_EXTRA="
        set "TQ_EXTRA="
    )
)

:: Create directories
echo [INFO] Creating installation directory: %INSTALL_DIR%
if not exist "%INSTALL_DIR%" mkdir "%INSTALL_DIR%"
if not exist "%SRC_DIR%" mkdir "%SRC_DIR%"
if not exist "%MODELS_DIR%" mkdir "%MODELS_DIR%"

:: Clone and build llama.cpp
echo [INFO] Cloning llama.cpp...
if not exist "%SRC_DIR%\llama.cpp" (
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "%SRC_DIR%\llama.cpp"
) else (
    echo [INFO] llama.cpp already cloned, pulling latest...
    git -C "%SRC_DIR%\llama.cpp" pull
)

echo [INFO] Building llama.cpp...
cd /d "%SRC_DIR%\llama.cpp"
if not exist build mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release %CMAKE_EXTRA% -DLLAMA_BUILD_SERVER=ON
cmake --build . --config Release --parallel

:: Copy binaries
echo [INFO] Installing binaries to %INSTALL_DIR%\bin...
if not exist "%INSTALL_DIR%\bin" mkdir "%INSTALL_DIR%\bin"
for %%f in (bin\Release\*.exe) do copy /Y "%%f" "%INSTALL_DIR%\bin\" >nul 2>&1
for %%f in (Release\*.exe) do copy /Y "%%f" "%INSTALL_DIR%\bin\" >nul 2>&1

:: Clone and build TurboQuant.cpp
echo [INFO] Cloning TurboQuant.cpp...
if not exist "%SRC_DIR%\TurboQuant.cpp" (
    git clone --depth 1 https://github.com/quantumaikr/TurboQuant.cpp "%SRC_DIR%\TurboQuant.cpp"
) else (
    git -C "%SRC_DIR%\TurboQuant.cpp" pull
)

echo [INFO] Building TurboQuant.cpp...
cd /d "%SRC_DIR%\TurboQuant.cpp"
if not exist build mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release %TQ_EXTRA%
cmake --build . --config Release --parallel
copy /Y "Release\tq_run.exe" "%INSTALL_DIR%\bin\" >nul 2>&1

:: Python venv
echo [INFO] Setting up Python virtual environment...
cd /d "%INSTALL_DIR%"
python -m venv "%VENV_DIR%"
call "%VENV_DIR%\Scripts\activate.bat"
pip install --quiet --upgrade pip
pip install --quiet llama-cpp-python huggingface_hub openai

:: Add to PATH via user environment
echo [INFO] Adding %INSTALL_DIR%\bin to user PATH...
for /f "tokens=3*" %%a in ('reg query HKCU\Environment /v PATH 2^>nul') do set "OLD_PATH=%%a %%b"
echo %OLD_PATH% | find /i "%INSTALL_DIR%\bin" >nul || (
    setx PATH "%INSTALL_DIR%\bin;%OLD_PATH%" >nul
)

echo.
echo  ============================================================
echo  [OK] Installation complete!
echo  Run:  .\scripts\windows\download-models.bat  to get models
echo  Run:  .\scripts\windows\start.bat            to start server
echo  ============================================================
echo.
pause
