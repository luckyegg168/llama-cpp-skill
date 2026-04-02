#!/usr/bin/env bash
# =============================================================================
# stop.sh — Stop llama-server
# =============================================================================
set -euo pipefail

PID_FILE="${PID_FILE:-/tmp/llama-server.pid}"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }

if [[ -f "$PID_FILE" ]]; then
    PID=$(cat "$PID_FILE")
    if kill -0 "$PID" 2>/dev/null; then
        info "Stopping llama-server (PID: $PID)..."
        kill "$PID"
        sleep 2
        if kill -0 "$PID" 2>/dev/null; then
            warn "Forcing shutdown..."
            kill -9 "$PID" 2>/dev/null || true
        fi
        rm -f "$PID_FILE"
        success "llama-server stopped"
    else
        warn "PID $PID not running — cleaning up stale PID file"
        rm -f "$PID_FILE"
    fi
else
    # Try to find by process name
    PIDS=$(pgrep -f "llama-server" 2>/dev/null || true)
    if [[ -n "$PIDS" ]]; then
        info "Found llama-server PIDs: $PIDS"
        echo "$PIDS" | xargs kill 2>/dev/null || true
        sleep 1
        success "llama-server stopped"
    else
        warn "llama-server is not running"
    fi
fi
