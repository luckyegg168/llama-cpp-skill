#!/usr/bin/env bash
# =============================================================================
# start.sh — Start llama-server (OpenAI-compatible REST API)
# =============================================================================
set -euo pipefail

INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/llama-turbo}"
MODELS_DIR="${MODELS_DIR:-$INSTALL_DIR/models}"
PID_FILE="${PID_FILE:-/tmp/llama-server.pid}"
LOG_FILE="${LOG_FILE:-/tmp/llama-server.log}"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
N_GPU_LAYERS="${N_GPU_LAYERS:-0}"
CTX_SIZE="${CTX_SIZE:-8192}"
PARALLEL="${PARALLEL:-4}"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERR]${NC}   $*"; exit 1; }

# ── Model auto-selection ───────────────────────────────────────────────────────
select_model() {
    if [[ -n "${MODEL:-}" && -f "$MODEL" ]]; then
        return
    fi
    # Auto-pick first GGUF
    local first
    first=$(ls "$MODELS_DIR"/*.gguf 2>/dev/null | head -1)
    if [[ -z "$first" ]]; then
        error "No GGUF models found in $MODELS_DIR — run download-models.sh first"
    fi
    MODEL="$first"
    warn "Auto-selected model: $(basename "$MODEL")"
}

# ── Check already running ──────────────────────────────────────────────────────
check_running() {
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        warn "llama-server already running (PID: $(cat "$PID_FILE"))"
        echo -e "  Stop first with: ${YELLOW}bash stop.sh${NC}"
        exit 0
    fi
    rm -f "$PID_FILE"
}

# ── Start server ───────────────────────────────────────────────────────────────
start_server() {
    local llama_server
    llama_server=$(command -v llama-server 2>/dev/null \
        || echo "$INSTALL_DIR/bin/llama-server")

    [[ -x "$llama_server" ]] || error "llama-server not found — run install.sh"

    info "Starting llama-server..."
    info "  Model   : $(basename "$MODEL")"
    info "  Port    : $PORT"
    info "  Context : $CTX_SIZE tokens"
    info "  Parallel: $PARALLEL users"
    info "  GPU lyr : $N_GPU_LAYERS"

    nohup "$llama_server" \
        --model "$MODEL" \
        --host "$HOST" \
        --port "$PORT" \
        --ctx-size "$CTX_SIZE" \
        --parallel "$PARALLEL" \
        --n-gpu-layers "$N_GPU_LAYERS" \
        --cont-batching \
        --log-file "$LOG_FILE" \
        > "$LOG_FILE" 2>&1 &

    echo $! > "$PID_FILE"
    success "llama-server started (PID: $(cat "$PID_FILE"))"

    # Wait for server to be ready
    echo -n "  Waiting for server"
    for i in {1..30}; do
        sleep 1
        echo -n "."
        if curl -sf "http://${HOST}:${PORT}/health" &>/dev/null; then
            echo ""
            success "Server is ready!"
            echo -e "\n  ${GREEN}╔══════════════════════════════════════════════════╗${NC}"
            echo -e "  ${GREEN}║  WebUI:   http://${HOST}:${PORT}/                    ║${NC}"
            echo -e "  ${GREEN}║  API:     http://${HOST}:${PORT}/v1/chat/completions ║${NC}"
            echo -e "  ${GREEN}╚══════════════════════════════════════════════════╝${NC}\n"
            return
        fi
    done
    echo ""
    warn "Server took longer than expected — check logs: tail -f $LOG_FILE"
}

# ── Main ──────────────────────────────────────────────────────────────────────
check_running
select_model
start_server
