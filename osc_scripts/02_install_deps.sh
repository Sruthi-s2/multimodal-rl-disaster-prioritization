#!/usr/bin/env bash
# ============================================================
# 02_install_deps.sh
# Installs all project dependencies into the disaster-rl env.
#
# Order:
#   1. PyTorch + torchvision with CUDA 12.1 (Pitzer A100 build)
#   2. All packages from requirements.txt (skips torch/torchvision)
#   3. Jupyter, ipykernel, matplotlib (needed on OSC, not in reqs)
# ============================================================

set -euo pipefail

ENV_NAME="disaster-rl"
# Absolute path to project root (directory containing this script's parent)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
REQUIREMENTS="${PROJECT_ROOT}/requirements.txt"

echo "============================================================"
echo "  Installing dependencies into: ${ENV_NAME}"
echo "  Project root : ${PROJECT_ROOT}"
echo "============================================================"

# ── 1. Ensure conda is available ─────────────────────────────
if ! command -v conda &>/dev/null; then
    LOADED=0
    for MOD in miniconda3/24.1.2-py310 miniconda3 miniconda3/4.12.0 miniconda3/23.5.2 anaconda3 python/3.10; do
        if module load "${MOD}" 2>/dev/null; then
            echo "Loaded module: ${MOD}"
            LOADED=1
            break
        fi
    done
    if [[ $LOADED -eq 0 ]]; then
        echo "ERROR: conda not found. Run 01_create_env.sh first."
        exit 1
    fi
fi

# ── 2. Verify env exists ──────────────────────────────────────
if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
    echo "ERROR: Environment '${ENV_NAME}' not found. Run 01_create_env.sh first."
    exit 1
fi

# ── 3. Install PyTorch with CUDA 12.1 ────────────────────────
# OSC Pitzer: V100/A100 GPUs, CUDA 12.1 driver
# Pin to latest versions available on the cu121 wheel index (max: 2.5.1)
echo ""
echo "Step 1/3: Installing PyTorch with CUDA 12.1 ..."
conda run -n "${ENV_NAME}" pip install \
    "torch==2.5.1+cu121" \
    "torchvision==0.20.1+cu121" \
    --index-url https://download.pytorch.org/whl/cu121

# ── 4. Install requirements.txt (skip torch/torchvision) ─────
echo ""
echo "Step 2/3: Installing requirements.txt packages ..."
if [[ ! -f "${REQUIREMENTS}" ]]; then
    echo "ERROR: requirements.txt not found at ${REQUIREMENTS}"
    exit 1
fi

# Build a filtered requirements file that excludes torch/torchvision
# (already installed above with the correct CUDA wheel)
FILTERED_REQS="$(mktemp)"
grep -viE "^(torch|torchvision)[>=<!]|^#|^$" "${REQUIREMENTS}" > "${FILTERED_REQS}" || true

conda run -n "${ENV_NAME}" pip install -r "${FILTERED_REQS}"
rm -f "${FILTERED_REQS}"

# ── 5. Install Jupyter stack (OSC needs this explicitly) ──────
echo ""
echo "Step 3/3: Installing Jupyter, ipykernel, matplotlib ..."
conda run -n "${ENV_NAME}" pip install \
    "jupyter>=1.0.0" \
    "ipykernel>=6.29.0" \
    "matplotlib>=3.8.0"

# ── 6. Summary ───────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  All dependencies installed."
echo "  Key versions:"
conda run -n "${ENV_NAME}" python -c "
import torch, torchvision, numpy, pandas, sklearn, streamlit, gymnasium
import sentence_transformers, stable_baselines3, matplotlib, jupyter_core
print(f'  torch              : {torch.__version__}')
print(f'  torchvision        : {torchvision.__version__}')
print(f'  CUDA available     : {torch.cuda.is_available()}')
print(f'  numpy              : {numpy.__version__}')
print(f'  pandas             : {pandas.__version__}')
print(f'  scikit-learn       : {sklearn.__version__}')
print(f'  gymnasium          : {gymnasium.__version__}')
print(f'  stable-baselines3  : {stable_baselines3.__version__}')
print(f'  sentence-tfmrs     : {sentence_transformers.__version__}')
print(f'  streamlit          : {streamlit.__version__}')
print(f'  matplotlib         : {matplotlib.__version__}')
print(f'  jupyter_core       : {jupyter_core.__version__}')
"
echo "============================================================"
echo ""
echo "Done. Next step: run  03_register_kernel.sh"
