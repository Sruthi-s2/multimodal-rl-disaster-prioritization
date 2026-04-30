#!/usr/bin/env bash
# ============================================================
# 00_check_environment.sh
# Checks what is already available on OSC before setup.
# Run this first to understand the system state.
# ============================================================

set -euo pipefail

SECTION() { echo; echo "============================================================"; echo "  $1"; echo "============================================================"; }

SECTION "System Info"
echo "Hostname : $(hostname)"
echo "OS       : $(uname -a)"
echo "Date     : $(date)"
echo "User     : $(whoami)"

SECTION "Python"
if command -v python &>/dev/null; then
    echo "python   : $(which python)"
    python --version
else
    echo "python   : NOT FOUND"
fi

if command -v python3 &>/dev/null; then
    echo "python3  : $(which python3)"
    python3 --version
else
    echo "python3  : NOT FOUND"
fi

SECTION "Conda / Miniconda"
if command -v conda &>/dev/null; then
    echo "conda    : $(which conda)"
    conda --version
    echo ""
    echo "Existing environments:"
    conda env list
else
    echo "conda    : NOT FOUND — will try module system below"
fi

SECTION "Module System (OSC)"
if command -v module &>/dev/null; then
    echo "Available miniconda/anaconda modules:"
    module avail miniconda 2>&1 | head -20 || true
    module avail anaconda  2>&1 | head -20 || true
else
    echo "module   : NOT FOUND (not on an OSC login/compute node?)"
fi

SECTION "CUDA / GPU"
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
    echo "nvidia-smi : NOT FOUND (no GPU visible or not loaded)"
fi

if command -v nvcc &>/dev/null; then
    echo "CUDA toolkit : $(nvcc --version | grep release)"
else
    echo "nvcc         : NOT FOUND (run 'module load cuda' if needed)"
fi

SECTION "Jupyter"
if command -v jupyter &>/dev/null; then
    echo "jupyter  : $(which jupyter)"
    jupyter --version
    echo ""
    echo "Registered kernels:"
    jupyter kernelspec list
else
    echo "jupyter  : NOT FOUND (will be installed in 02_install_deps.sh)"
fi

SECTION "VS Code / Code Server"
if command -v code &>/dev/null; then
    echo "VS Code (code)        : $(which code) — $(code --version | head -1)"
elif command -v code-server &>/dev/null; then
    echo "code-server           : $(which code-server) — $(code-server --version | head -1)"
else
    echo "VS Code / code-server : NOT FOUND locally"
    echo "  -> Use OSC OnDemand (ondemand.osc.edu) -> Interactive Apps -> Code Server"
fi

SECTION "pip"
if command -v pip &>/dev/null; then
    echo "pip : $(which pip) — $(pip --version)"
else
    echo "pip : NOT FOUND"
fi

SECTION "Summary"
echo "If conda is missing, load it with:"
echo "  module load miniconda3"
echo "Then proceed with 01_create_env.sh"
echo ""
echo "OSC OnDemand URL: https://ondemand.osc.edu"
echo "  -> Interactive Apps -> Jupyter Notebook  (for notebooks)"
echo "  -> Interactive Apps -> Code Server       (for VS Code in browser)"
