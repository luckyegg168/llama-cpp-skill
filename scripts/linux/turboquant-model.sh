#!/usr/bin/env bash
# =============================================================================
# turboquant-model.sh — TurboQuant KV compression operations
# Usage: turboquant-model.sh <convert|analyze|benchmark> [model.gguf]
# =============================================================================
set -euo pipefail

INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/llama-turbo}"
MODELS_DIR="${MODELS_DIR:-$INSTALL_DIR/models}"
TQ_DIR="$INSTALL_DIR/TurboQuant.cpp"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

usage() {
    cat <<EOF
Usage: $(basename "$0") <command> [model.gguf]

Commands:
  convert   <model.gguf>  Convert GGUF → TurboQuant compressed format
  analyze   <model.gguf>  Run perplexity + KV compression analysis
  benchmark <model.gguf>  Benchmark KV cache memory vs accuracy tradeoff
  recommend <model.gguf>  Recommend best KV config for available VRAM
  list                    List models and their TurboQuant status

Options (env vars):
  KV_BITS=1|2|4|8      Key/value quantization bits (default: 1 for K, 4 for V)
  CTX_SIZE=4096        Context size for analysis (default: 4096)
  CALIBRATE_DATA=...   Path to calibration text file
EOF
    exit 1
}

[[ $# -lt 1 ]] && usage

CMD="$1"
MODEL="${2:-}"
KV_BITS="${KV_BITS:-1}"
CTX_SIZE="${CTX_SIZE:-4096}"

# Select model interactively if not specified
if [[ -z "$MODEL" && "$CMD" != "list" ]]; then
    echo -e "\n${CYAN}Available models:${NC}"
    mapfile -t MODELS < <(find "$MODELS_DIR" -name "*.gguf" 2>/dev/null | sort)
    if [[ ${#MODELS[@]} -eq 0 ]]; then
        error "No GGUF models found in $MODELS_DIR. Run download-models.sh first."
    fi
    for i in "${!MODELS[@]}"; do
        size=$(du -sh "${MODELS[$i]}" 2>/dev/null | cut -f1)
        echo "  $((i+1))) ${MODELS[$i]##*/} [${size}]"
    done
    read -rp "Select model [1-${#MODELS[@]}]: " sel
    MODEL="${MODELS[$((sel-1))]}"
fi

# Verify TurboQuant installation
TQ_BIN="$TQ_DIR/build/src/tq_run"
if [[ ! -f "$TQ_BIN" ]]; then
    warn "TurboQuant not built at $TQ_BIN"
    warn "Attempting to use tq_run from PATH..."
    TQ_BIN="$(command -v tq_run 2>/dev/null)" || error "tq_run not found. Re-run install.sh first."
fi

case "$CMD" in
    convert)
        info "Converting $MODEL to TurboQuant format..."
        output="${MODEL%.gguf}_tq_k${KV_BITS}.gguf"
        "$TQ_BIN" \
            --model "$MODEL" \
            --output "$output" \
            --kv-bits "$KV_BITS" \
            --kv-type rht_lloyd_max \
            --ctx-size "$CTX_SIZE"
        success "Output: $output"
        original_size=$(du -sh "$MODEL" | cut -f1)
        output_size=$(du -sh "$output" | cut -f1)
        echo -e "  Original: ${YELLOW}$original_size${NC} → Compressed: ${GREEN}$output_size${NC}"
        ;;
    analyze)
        info "Running KV compression analysis on $MODEL..."
        CAL="${CALIBRATE_DATA:-}"
        EXTRA_ARGS=()
        [[ -n "$CAL" ]] && EXTRA_ARGS+=(--calibration-data "$CAL")
        "$TQ_BIN" \
            --model "$MODEL" \
            --mode analyze \
            --kv-bits "$KV_BITS" \
            --ctx-size "$CTX_SIZE" \
            --ppl \
            "${EXTRA_ARGS[@]}" \
            2>&1 | tee "/tmp/tq_analyze_$(date +%H%M%S).log"
        success "Analysis complete. Log saved to /tmp/"
        ;;
    benchmark)
        info "Benchmarking KV cache configurations for $MODEL..."
        echo ""
        for bits in 1 2 4 8; do
            echo -n "  KV=${bits}-bit ... "
            result=$("$TQ_BIN" \
                --model "$MODEL" \
                --mode bench \
                --kv-bits "$bits" \
                --ctx-size "$CTX_SIZE" \
                --bench-metric memory,ppl \
                2>/dev/null | tail -1)
            echo -e "${GREEN}$result${NC}"
        done
        ;;
    recommend)
        info "Detecting available VRAM..."
        vram_mb=0
        if command -v nvidia-smi &>/dev/null; then
            vram_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
            echo -e "  GPU VRAM free: ${CYAN}${vram_mb} MB${NC}"
        else
            warn "nvidia-smi not found — assuming CPU/RAM mode"
        fi
        "$TQ_BIN" \
            --model "$MODEL" \
            --mode recommend \
            --available-memory-mb "$vram_mb" \
            --ctx-size "$CTX_SIZE"
        ;;
    list)
        echo -e "\n${CYAN}Models in $MODELS_DIR${NC}"
        echo "───────────────────────────────────────────────"
        while IFS= read -r -d '' f; do
            name="${f##*/}"
            size=$(du -sh "$f" | cut -f1)
            if [[ "$name" == *_tq_* ]]; then
                echo -e "  ${GREEN}[TQ]${NC} $name  ($size)"
            else
                echo -e "  ${YELLOW}[RAW]${NC} $name  ($size)"
            fi
        done < <(find "$MODELS_DIR" -name "*.gguf" -print0 2>/dev/null | sort -z)
        ;;
    *)
        usage
        ;;
esac
