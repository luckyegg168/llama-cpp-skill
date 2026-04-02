#!/usr/bin/env bash
# =============================================================================
# uninstall.sh — Uninstall llama.cpp + TurboQuant.cpp
# =============================================================================
set -euo pipefail

INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/llama-turbo}"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }

echo -e "\n${RED}╔══════════════════════════════════════════╗${NC}"
echo -e "${RED}║     llama.cpp + TurboQuant Uninstaller   ║${NC}"
echo -e "${RED}╚══════════════════════════════════════════╝${NC}\n"
echo -e "This will remove: ${YELLOW}$INSTALL_DIR${NC}"
echo -e "${YELLOW}Models will also be deleted if they are inside this directory.${NC}\n"
read -rp "Continue? [y/N]: " confirm
[[ "${confirm,,}" != "y" ]] && { info "Cancelled."; exit 0; }

# Stop server if running
if [[ -f /tmp/llama-server.pid ]]; then
    info "Stopping running server..."
    bash "$(dirname "$0")/stop.sh" 2>/dev/null || true
fi

# Remove binaries, source, venv
info "Removing installation directory..."
rm -rf "$INSTALL_DIR"
success "Removed $INSTALL_DIR"

# Remove system-installed binaries if any
for bin in llama-cli llama-server llama-bench llama-perplexity tq_run; do
    if [[ -f "/usr/local/bin/$bin" ]]; then
        sudo rm -f "/usr/local/bin/$bin"
        info "Removed /usr/local/bin/$bin"
    fi
done

# Clean up shell RC
for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
    if [[ -f "$rc" ]] && grep -q "llama-turbo" "$rc"; then
        sed -i '/llama-turbo/d' "$rc"
        sed -i '/llama\.cpp + TurboQuant/d' "$rc"
        info "Cleaned PATH entry from $rc"
    fi
done

success "Uninstall complete."
