#!/usr/bin/env bash
# =============================================================================
# download-models.sh — Download Qwen3.5 GGUF models from Hugging Face
# =============================================================================
set -euo pipefail

INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/llama-turbo}"
MODELS_DIR="${MODELS_DIR:-$INSTALL_DIR/models}"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }

mkdir -p "$MODELS_DIR"

# ── Model catalogue ────────────────────────────────────────────────────────────
declare -A MODELS=(
    [qwen3.5-0.8b-q4km]="Qwen/Qwen3.5-0.8B-Instruct-GGUF/Qwen3.5-0.8B-Instruct-Q4_K_M.gguf"
    [qwen3.5-0.8b-q8]="Qwen/Qwen3.5-0.8B-Instruct-GGUF/Qwen3.5-0.8B-Instruct-Q8_0.gguf"
    [qwen3.5-4b-q4km]="Qwen/Qwen3.5-4B-Instruct-GGUF/Qwen3.5-4B-Instruct-Q4_K_M.gguf"
    [qwen3.5-9b-q4km]="Qwen/Qwen3.5-9B-Instruct-GGUF/Qwen3.5-9B-Instruct-Q4_K_M.gguf"
    [qwen3.5-35b-iq2]="Qwen/Qwen3.5-35B-A3B-Instruct-GGUF/Qwen3.5-35B-A3B-Instruct-IQ2_XXS.gguf"
    [gemma3-4b-q4km]="google/gemma-3-4b-it-GGUF/gemma-3-4b-it-Q4_K_M.gguf"
)

declare -A MODEL_DESCRIPTIONS=(
    [qwen3.5-0.8b-q4km]="Qwen3.5 0.8B (752M) Q4_K_M  — ~500 MB, fast on any CPU"
    [qwen3.5-0.8b-q8]="Qwen3.5 0.8B (752M) Q8_0    — ~800 MB, near-lossless"
    [qwen3.5-4b-q4km]="Qwen3.5 4B Q4_K_M            — ~2.5 GB, good balance"
    [qwen3.5-9b-q4km]="Qwen3.5 9B Q4_K_M            — ~5.5 GB, high quality"
    [qwen3.5-35b-iq2]="Qwen3.5 35B-A3B IQ2_XXS      — ~9.9 GB, MoE (needs 16GB RAM)"
    [gemma3-4b-q4km]="Gemma 3 4B Q4_K_M             — ~2.5 GB, TurboQuant verified"
)

# ── Download function ──────────────────────────────────────────────────────────
download_model() {
    local key="$1"
    local hf_path="$2"
    local filename
    filename="$(basename "$hf_path")"
    local dest="$MODELS_DIR/$filename"

    if [[ -f "$dest" ]]; then
        success "Already downloaded: $filename"
        return
    fi

    info "Downloading $filename..."
    # Try llama-cli HF download first
    if command -v llama-cli &>/dev/null; then
        llama-cli -hf "$hf_path" --hf-file "$filename" \
            --hf-outdir "$MODELS_DIR" --no-chat 2>/dev/null || true
    fi

    # Fallback to huggingface-cli
    if [[ ! -f "$dest" ]] && command -v huggingface-cli &>/dev/null; then
        local repo="${hf_path%%/*}"
        local file="${hf_path#*/}"
        huggingface-cli download "$repo" "$file" --local-dir "$MODELS_DIR"
    fi

    # Fallback to wget
    if [[ ! -f "$dest" ]]; then
        local url="https://huggingface.co/${hf_path/\/blob\//\/resolve\/}/resolve/main/$(basename "$hf_path")"
        wget -q --show-progress -O "$dest" \
            "https://huggingface.co/$(dirname "$hf_path")/resolve/main/$(basename "$hf_path")" || {
            rm -f "$dest"
            warn "Failed to download $filename — try manually"
            return 1
        }
    fi

    success "Downloaded: $filename ($(du -sh "$dest" | cut -f1))"
}

# ── Interactive model selector ────────────────────────────────────────────────
show_menu() {
    echo -e "\n${BLUE}╔══════════════════════════════════════════════════════════╗${NC}"
    echo -e "${BLUE}║        Qwen3.5 + Gemma3 GGUF Model Downloader           ║${NC}"
    echo -e "${BLUE}╚══════════════════════════════════════════════════════════╝${NC}\n"
    echo -e "Models directory: ${YELLOW}$MODELS_DIR${NC}\n"

    local i=1
    declare -a keys=()
    for key in "${!MODEL_DESCRIPTIONS[@]}"; do
        printf "  [%2d] %s\n" "$i" "${MODEL_DESCRIPTIONS[$key]}"
        keys+=("$key")
        ((i++))
    done

    echo ""
    echo -e "  [ a] Download ALL models"
    echo -e "  [ q] Quit"
    echo ""

    if [[ "${1:-}" == "--all" || "${1:-}" == "-a" ]]; then
        SELECTION="a"
    else
        read -rp "Enter selection (number/a/q): " SELECTION
    fi

    if [[ "$SELECTION" == "q" ]]; then
        echo "Cancelled."; exit 0
    elif [[ "$SELECTION" == "a" ]]; then
        for key in "${!MODELS[@]}"; do
            download_model "$key" "${MODELS[$key]}"
        done
    elif [[ "$SELECTION" =~ ^[0-9]+$ && "$SELECTION" -ge 1 && "$SELECTION" -le ${#keys[@]} ]]; then
        local chosen="${keys[$((SELECTION-1))]}"
        download_model "$chosen" "${MODELS[$chosen]}"
    else
        warn "Invalid selection"
    fi
}

# ── List downloaded models ─────────────────────────────────────────────────────
list_models() {
    echo -e "\n${BLUE}Downloaded models in $MODELS_DIR:${NC}"
    if ls "$MODELS_DIR"/*.gguf 2>/dev/null; then
        echo ""
        du -sh "$MODELS_DIR"/*.gguf 2>/dev/null | sort -h
    else
        warn "No models downloaded yet"
    fi
    echo ""
}

# ── Main ──────────────────────────────────────────────────────────────────────
case "${1:-menu}" in
    --list|-l)    list_models ;;
    --all|-a)     show_menu "--all" ;;
    --help|-h)
        echo "Usage: $0 [--list | --all | --help]"
        echo "  (no args)  Interactive model selector"
        echo "  --list     Show downloaded models"
        echo "  --all      Download all models"
        ;;
    *)            show_menu "$@" ;;
esac
