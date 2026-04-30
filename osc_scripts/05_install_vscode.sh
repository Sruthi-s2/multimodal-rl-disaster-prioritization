#!/usr/bin/env bash
# ============================================================
# 05_install_vscode.sh
# Installs VS Code on OSC without sudo.
#
# Strategy A (preferred): extract the .deb you already downloaded
# Strategy B (fallback):  install code-server (browser-based VS Code)
#
# Usage:
#   bash 05_install_vscode.sh
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
DEB_FILE="$(ls ~/Downloads/code_*.deb 2>/dev/null | grep -v '(1)' | head -1 || true)"

echo "============================================================"
echo "  VS Code setup on OSC (no sudo)"
echo "============================================================"

# ── Strategy A: extract existing .deb ────────────────────────
if [[ -n "${DEB_FILE}" ]]; then
    echo "Found .deb: ${DEB_FILE}"
    echo "Extracting VS Code from .deb ..."

    mkdir -p ~/vscode_install
    cd ~/vscode_install

    # Extract data payload from the .deb
    if [[ -f ~/Downloads/data.tar.xz ]]; then
        echo "data.tar.xz already extracted in ~/Downloads — using it directly."
        tar -xf ~/Downloads/data.tar.xz -C ~/vscode_install 2>/dev/null || true
    else
        # Extract the .deb manually (ar + tar, no dpkg needed)
        cp "${DEB_FILE}" ~/vscode_install/code.deb
        cd ~/vscode_install
        ar x code.deb
        tar -xf data.tar.xz
    fi

    VSCODE_BIN=~/vscode_install/usr/share/code/code

    if [[ -f "${VSCODE_BIN}" ]]; then
        chmod +x "${VSCODE_BIN}"
        echo "VS Code binary found at: ${VSCODE_BIN}"

        # Add alias to bashrc
        if ! grep -q 'alias vscode=' ~/.bashrc 2>/dev/null; then
            echo "alias vscode=\"${VSCODE_BIN} --no-sandbox\"" >> ~/.bashrc
            echo "Alias 'vscode' added to ~/.bashrc"
        else
            echo "Alias 'vscode' already in ~/.bashrc"
        fi

        echo ""
        echo "============================================================"
        echo "  VS Code installed (Strategy A)."
        echo ""
        echo "  Launch with:"
        echo "    source ~/.bashrc"
        echo "    vscode ${PROJECT_ROOT}"
        echo "============================================================"
        exit 0
    else
        echo "Binary not found after extraction — falling back to Strategy B."
    fi
else
    echo "No .deb found in ~/Downloads — trying Strategy B (code-server)."
fi

# ── Strategy B: install code-server ──────────────────────────
echo ""
echo "Installing code-server (VS Code in browser, no sudo) ..."
curl -fsSL https://code-server.dev/install.sh | sh --method=standalone --prefix=~/.local

CODE_SERVER=~/.local/bin/code-server

if [[ ! -f "${CODE_SERVER}" ]]; then
    echo "ERROR: code-server installation failed."
    exit 1
fi

# Install Python and Jupyter extensions
echo "Installing Python + Jupyter extensions ..."
"${CODE_SERVER}" --install-extension ms-python.python      2>/dev/null || true
"${CODE_SERVER}" --install-extension ms-toolsai.jupyter    2>/dev/null || true

# Add alias
if ! grep -q 'alias vscode=' ~/.bashrc 2>/dev/null; then
    echo "alias vscode=\"${CODE_SERVER} --bind-addr 0.0.0.0:8080 --auth none\"" >> ~/.bashrc
    echo "Alias 'vscode' added to ~/.bashrc"
fi

echo ""
echo "============================================================"
echo "  code-server installed (Strategy B)."
echo ""
echo "  Launch with:"
echo "    source ~/.bashrc"
echo "    vscode ${PROJECT_ROOT}"
echo ""
echo "  Then open Firefox on the OSC desktop and go to:"
echo "    http://localhost:8080"
echo "============================================================"
