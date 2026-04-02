#!/usr/bin/env bash
# =============================================================================
# manager.sh — Interactive management dashboard for llama.cpp + TurboQuant
# =============================================================================
set -euo pipefail

INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/llama-turbo}"
MODELS_DIR="${MODELS_DIR:-$INSTALL_DIR/models}"
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="/tmp/llama-server.pid"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

clear_screen() { command -v tput &>/dev/null && tput clear || echo -e "\033[2J\033[H"; }

server_status() {
    if [[ -f "$PID_FILE" ]]; then
        local pid
        pid=$(<"$PID_FILE")
        if kill -0 "$pid" 2>/dev/null; then
            echo -e "${GREEN}● RUNNING${NC} (PID $pid)"
            return 0
        fi
    fi
    echo -e "${RED}● STOPPED${NC}"
    return 1
}

show_header() {
    clear_screen
    echo -e "${CYAN}${BOLD}"
    echo "  ╔══════════════════════════════════════════════════╗"
    echo "  ║     llama.cpp + TurboQuant Management Console    ║"
    echo "  ╚══════════════════════════════════════════════════╝"
    echo -e "${NC}"
    echo -e "  Server status : $(server_status 2>&1 || true)"
    if [[ -f "$PID_FILE" ]]; then
        local pid
        pid=$(<"$PID_FILE")
        if kill -0 "$pid" 2>/dev/null; then
            port=$(ps -p "$pid" -o args= 2>/dev/null | grep -oP '(?<=--port )\d+' || echo "8080")
            echo -e "  Endpoint      : ${BLUE}http://localhost:${port}${NC}"
        fi
    fi
    # GPU / VRAM info
    if command -v nvidia-smi &>/dev/null; then
        local gpu_info vram_used vram_total
        gpu_info=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
        vram_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        vram_total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
        echo -e "  GPU           : ${YELLOW}$gpu_info${NC}  (VRAM ${vram_used}/${vram_total} MB)"
    fi
    # RAM
    local ram_info
    ram_info=$(free -h 2>/dev/null | awk '/^Mem:/{printf "%s used / %s total", $3, $2}' || echo "N/A")
    echo -e "  RAM           : ${YELLOW}$ram_info${NC}"
    echo ""
}

show_models() {
    echo -e "\n  ${CYAN}${BOLD}Downloaded Models${NC}"
    echo "  ──────────────────────────────────────────────"
    local count=0
    while IFS= read -r -d '' f; do
        local name size tag
        name="${f##*/}"
        size=$(du -sh "$f" | cut -f1)
        if [[ "$name" == *_tq_* ]]; then
            tag="${GREEN}[TQ]${NC}"
        else
            tag="${YELLOW}[RAW]${NC}"
        fi
        printf "  ${tag} %-45s %s\n" "$name" "$size"
        ((count++)) || true
    done < <(find "$MODELS_DIR" -name "*.gguf" -print0 2>/dev/null | sort -z)
    [[ $count -eq 0 ]] && echo -e "  ${YELLOW}No models found. Use 'Download model' to get started.${NC}"
    echo ""
}

show_logs() {
    local log_file="/tmp/llama-server.log"
    if [[ -f "$log_file" ]]; then
        echo -e "\n  ${CYAN}${BOLD}Recent Server Logs${NC} (last 20 lines)"
        echo "  ──────────────────────────────────────────────"
        tail -20 "$log_file" | sed 's/^/  /'
    else
        echo -e "  ${YELLOW}No log file found at $log_file${NC}"
    fi
    echo ""
    read -rp "  Press Enter to continue..."
}

main_menu() {
    show_header
    echo -e "  ${BOLD}Actions:${NC}"
    echo "  1) Start server"
    echo "  2) Stop server"
    echo "  3) Restart server"
    echo "  4) Show models"
    echo "  5) Download a model"
    echo "  6) TurboQuant convert / analyze"
    echo "  7) View server logs"
    echo "  8) Open WebUI in browser"
    echo "  q) Quit"
    echo ""
    read -rp "  Select option: " choice
    case "$choice" in
        1) bash "$SCRIPTS_DIR/start.sh" ; read -rp "  Press Enter..." ;;
        2) bash "$SCRIPTS_DIR/stop.sh"  ; read -rp "  Press Enter..." ;;
        3) bash "$SCRIPTS_DIR/stop.sh" 2>/dev/null || true; sleep 1; bash "$SCRIPTS_DIR/start.sh" ; read -rp "  Press Enter..." ;;
        4) show_header; show_models ; read -rp "  Press Enter..." ;;
        5) bash "$SCRIPTS_DIR/download-models.sh" ; read -rp "  Press Enter..." ;;
        6) tq_submenu ;;
        7) show_logs ;;
        8)
            port="8080"
            if command -v xdg-open &>/dev/null; then xdg-open "http://localhost:$port" 2>/dev/null &
            elif command -v open &>/dev/null; then open "http://localhost:$port"
            else echo -e "  ${YELLOW}Open manually: http://localhost:$port${NC}"; fi
            read -rp "  Press Enter..."
            ;;
        q|Q) echo "Bye!"; exit 0 ;;
        *) warn "Unknown option: $choice" ;;
    esac
}

tq_submenu() {
    show_header
    echo -e "  ${BOLD}TurboQuant Operations:${NC}"
    echo "  1) Convert model (GGUF → TQ compressed)"
    echo "  2) Analyze model (perplexity + KV stats)"
    echo "  3) Benchmark KV configurations"
    echo "  4) Recommend settings for my VRAM"
    echo "  b) Back"
    echo ""
    read -rp "  Select option: " choice
    case "$choice" in
        1) bash "$SCRIPTS_DIR/turboquant-model.sh" convert ; read -rp "  Press Enter..." ;;
        2) bash "$SCRIPTS_DIR/turboquant-model.sh" analyze ; read -rp "  Press Enter..." ;;
        3) bash "$SCRIPTS_DIR/turboquant-model.sh" benchmark ; read -rp "  Press Enter..." ;;
        4) bash "$SCRIPTS_DIR/turboquant-model.sh" recommend ; read -rp "  Press Enter..." ;;
        b|B) return ;;
    esac
}

while true; do
    main_menu
done
