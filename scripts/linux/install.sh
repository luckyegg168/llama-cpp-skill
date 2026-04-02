#!/usr/bin/env bash
# =============================================================================
# install.sh — Install llama.cpp + TurboQuant.cpp on Linux
# =============================================================================
set -euo pipefail

INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/llama-turbo}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
GPU_BACKEND="${GPU_BACKEND:-auto}"   # auto | cuda | vulkan | rocm | cpu

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERR]${NC}   $*"; exit 1; }

# ── Detect GPU ────────────────────────────────────────────────────────────────
detect_gpu() {
    if [[ "$GPU_BACKEND" != "auto" ]]; then return; fi
    if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null 2>&1; then
        GPU_BACKEND="cuda"; info "Detected NVIDIA GPU — using CUDA backend"
    elif command -v rocm-smi &>/dev/null; then
        GPU_BACKEND="rocm"; info "Detected AMD ROCm — using ROCm backend"
    elif lspci 2>/dev/null | grep -qi "amd\|radeon\|advanced micro"; then
        GPU_BACKEND="vulkan"; info "Detected AMD GPU — using Vulkan backend"
    else
        GPU_BACKEND="cpu"; info "No GPU detected — CPU-only build"
    fi
}

# ── Install system dependencies ───────────────────────────────────────────────
install_deps() {
    info "Installing system dependencies..."
    if command -v apt-get &>/dev/null; then
        sudo apt-get update -qq
        sudo apt-get install -y cmake build-essential git curl wget \
            libopenblas-dev python3 python3-pip python3-venv
        if [[ "$GPU_BACKEND" == "cuda" ]]; then
            sudo apt-get install -y nvidia-cuda-toolkit 2>/dev/null || \
                warn "CUDA toolkit not found in apt — install manually from https://developer.nvidia.com/cuda-downloads"
        fi
        if [[ "$GPU_BACKEND" == "vulkan" || "$GPU_BACKEND" == "auto" ]]; then
            sudo apt-get install -y libvulkan-dev vulkan-tools 2>/dev/null || true
        fi
    elif command -v dnf &>/dev/null; then
        sudo dnf install -y cmake gcc gcc-c++ git curl wget openblas-devel python3 python3-pip
    elif command -v pacman &>/dev/null; then
        sudo pacman -S --noconfirm cmake gcc git curl wget openblas python python-pip
    else
        warn "Unknown package manager — please install cmake, g++, git, openblas-dev manually"
    fi
    success "System dependencies installed"
}

# ── Build llama.cpp ────────────────────────────────────────────────────────────
build_llama() {
    info "Cloning llama.cpp..."
    mkdir -p "$INSTALL_DIR/src"

    if [[ -d "$INSTALL_DIR/src/llama.cpp" ]]; then
        info "llama.cpp already cloned — pulling latest"
        git -C "$INSTALL_DIR/src/llama.cpp" pull --ff-only
    else
        git clone --depth 1 https://github.com/ggml-org/llama.cpp \
            "$INSTALL_DIR/src/llama.cpp"
    fi

    info "Building llama.cpp (backend: $GPU_BACKEND)..."
    cd "$INSTALL_DIR/src/llama.cpp"

    CMAKE_ARGS=(
        -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
        -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR"
        -DGGML_BLAS=ON
    )

    case "$GPU_BACKEND" in
        cuda)   CMAKE_ARGS+=(-DGGML_CUDA=ON) ;;
        vulkan) CMAKE_ARGS+=(-DGGML_VULKAN=ON) ;;
        rocm)   CMAKE_ARGS+=(-DGGML_HIP=ON) ;;
        metal)  CMAKE_ARGS+=(-DGGML_METAL=ON) ;;
    esac

    cmake -B build "${CMAKE_ARGS[@]}"
    cmake --build build --config "$BUILD_TYPE" -j"$(nproc)"
    cmake --install build

    success "llama.cpp built and installed to $INSTALL_DIR"
}

# ── Build TurboQuant.cpp ───────────────────────────────────────────────────────
build_turboquant() {
    info "Cloning TurboQuant.cpp..."

    if [[ -d "$INSTALL_DIR/src/TurboQuant.cpp" ]]; then
        info "TurboQuant.cpp already cloned — pulling latest"
        git -C "$INSTALL_DIR/src/TurboQuant.cpp" pull --ff-only
    else
        git clone --depth 1 https://github.com/quantumaikr/TurboQuant.cpp \
            "$INSTALL_DIR/src/TurboQuant.cpp"
    fi

    info "Building TurboQuant.cpp (backend: $GPU_BACKEND)..."
    cd "$INSTALL_DIR/src/TurboQuant.cpp"

    CMAKE_ARGS=(
        -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
        -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR"
        -DTQ_BUILD_TESTS=ON
    )

    case "$GPU_BACKEND" in
        cuda)   CMAKE_ARGS+=(-DTQ_BUILD_CUDA=ON) ;;
        vulkan) CMAKE_ARGS+=(-DTQ_BUILD_VULKAN=ON) ;;
        rocm)   CMAKE_ARGS+=(-DTQ_BUILD_ROCM=ON) ;;
        metal)  CMAKE_ARGS+=(-DTQ_BUILD_METAL=ON) ;;
    esac

    cmake -B build "${CMAKE_ARGS[@]}"
    cmake --build build -j"$(nproc)"

    # Run tests
    info "Running TurboQuant tests..."
    if ctest --test-dir build --output-on-failure; then
        success "All TurboQuant tests passed"
    else
        warn "Some TurboQuant tests failed — continuing anyway"
    fi

    # Install binaries
    cp build/tq_run "$INSTALL_DIR/bin/" 2>/dev/null || true
    success "TurboQuant.cpp built"
}

# ── Python venv setup ──────────────────────────────────────────────────────────
setup_python() {
    info "Setting up Python virtual environment..."
    python3 -m venv "$INSTALL_DIR/venv"
    # shellcheck source=/dev/null
    source "$INSTALL_DIR/venv/bin/activate"
    pip install --upgrade pip --quiet
    pip install llama-cpp-python huggingface_hub openai --quiet
    deactivate
    success "Python venv ready at $INSTALL_DIR/venv"
}

# ── PATH setup ────────────────────────────────────────────────────────────────
setup_path() {
    SHELL_RC="$HOME/.bashrc"
    [[ "$SHELL" == */zsh ]] && SHELL_RC="$HOME/.zshrc"

    if ! grep -q "llama-turbo" "$SHELL_RC" 2>/dev/null; then
        {
            echo ""
            echo "# llama.cpp + TurboQuant.cpp"
            echo "export PATH=\"$INSTALL_DIR/bin:\$PATH\""
        } >> "$SHELL_RC"
        success "Added $INSTALL_DIR/bin to PATH in $SHELL_RC"
    fi
}

# ── Main ──────────────────────────────────────────────────────────────────────
main() {
    echo -e "\n${BLUE}╔══════════════════════════════════════════╗${NC}"
    echo -e "${BLUE}║  llama.cpp + TurboQuant.cpp Installer    ║${NC}"
    echo -e "${BLUE}╚══════════════════════════════════════════╝${NC}\n"

    detect_gpu
    install_deps
    mkdir -p "$INSTALL_DIR/bin" "$INSTALL_DIR/models"
    build_llama
    build_turboquant
    setup_python
    setup_path

    echo -e "\n${GREEN}═══════════════════════════════════════════${NC}"
    success "Installation complete!"
    echo -e "  Install dir : ${YELLOW}$INSTALL_DIR${NC}"
    echo -e "  Binaries    : ${YELLOW}$INSTALL_DIR/bin${NC}"
    echo -e "  Models dir  : ${YELLOW}$INSTALL_DIR/models${NC}"
    echo -e "  Python venv : ${YELLOW}$INSTALL_DIR/venv${NC}"
    echo -e "\n  Run ${YELLOW}source ~/.bashrc${NC} (or restart terminal)"
    echo -e "  Then: ${YELLOW}bash download-models.sh${NC}"
    echo -e "${GREEN}═══════════════════════════════════════════${NC}\n"
}

main "$@"
