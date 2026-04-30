#!/usr/bin/env bash
# ============================================================
# 04_verify_setup.sh
# Smoke-tests every import and component used in the project.
# Run this after 03_register_kernel.sh to confirm all is well.
# ============================================================

set -euo pipefail

ENV_NAME="disaster-rl"
PASS=0
FAIL=0

check() {
    local label="$1"
    local cmd="$2"
    if conda run -n "${ENV_NAME}" python -c "${cmd}" &>/dev/null; then
        echo "  [PASS] ${label}"
        PASS=$((PASS + 1))
    else
        echo "  [FAIL] ${label}"
        FAIL=$((FAIL + 1))
    fi
}

echo "============================================================"
echo "  Verifying disaster-rl environment"
echo "============================================================"

# ── 1. Ensure conda is available ─────────────────────────────
if ! command -v conda &>/dev/null; then
    for MOD in miniconda3/24.1.2-py310 miniconda3 miniconda3/4.12.0 miniconda3/23.5.2 anaconda3 python/3.10; do
        if module load "${MOD}" 2>/dev/null; then
            echo "Loaded module: ${MOD}"
            break
        fi
    done
fi

# ── 2. Python version ─────────────────────────────────────────
echo ""
echo "Python version:"
conda run -n "${ENV_NAME}" python --version

# ── 3. Core ML imports ───────────────────────────────────────
echo ""
echo "Core ML / RL:"
check "torch"                    "import torch"
check "torchvision"              "import torchvision"
check "torch.nn"                 "import torch.nn"
check "torch.optim"              "import torch.optim"
check "torchvision.models"       "from torchvision import models"
check "stable-baselines3 PPO"    "from stable_baselines3 import PPO"
check "gymnasium"                "import gymnasium"
check "sentence-transformers"    "from sentence_transformers import SentenceTransformer"
check "scikit-learn"             "import sklearn"

# ── 4. Data / utility imports ─────────────────────────────────
echo ""
echo "Data / Utilities:"
check "numpy"                    "import numpy"
check "pandas"                   "import pandas"
check "Pillow (PIL)"             "from PIL import Image"
check "tqdm"                     "from tqdm import tqdm"
check "requests"                 "import requests"
check "matplotlib"               "import matplotlib"
check "plotly"                   "import plotly"

# ── 5. App imports ────────────────────────────────────────────
echo ""
echo "App:"
check "streamlit"                "import streamlit"

# ── 6. Jupyter ────────────────────────────────────────────────
echo ""
echo "Jupyter:"
check "ipykernel"                "import ipykernel"
check "jupyter_core"             "import jupyter_core"

# ── 7. CUDA ───────────────────────────────────────────────────
echo ""
echo "CUDA / GPU:"
conda run -n "${ENV_NAME}" python -c "
import torch
print(f'  CUDA available : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU name       : {torch.cuda.get_device_name(0)}')
    print(f'  CUDA version   : {torch.version.cuda}')
else:
    print('  (No GPU detected — CPU only)')
"

# ── 8. Kernel registered ──────────────────────────────────────
echo ""
echo "Jupyter kernel:"
if conda run -n "${ENV_NAME}" jupyter kernelspec list 2>/dev/null | grep -q "disaster-rl"; then
    echo "  [PASS] disaster-rl kernel is registered"
    PASS=$((PASS + 1))
else
    echo "  [FAIL] disaster-rl kernel not found — run 03_register_kernel.sh"
    FAIL=$((FAIL + 1))
fi

# ── 9. Project imports (finetune / rl / llm modules) ─────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"

echo ""
echo "Project modules (from ${PROJECT_ROOT}):"
check "finetune.settings" \
    "import sys; sys.path.insert(0,'${PROJECT_ROOT}'); from finetune import settings"
check "finetune.resnet_encoder" \
    "import sys; sys.path.insert(0,'${PROJECT_ROOT}'); from finetune.resnet_encoder import ResNet18Encoder"
check "finetune.text_encoder" \
    "import sys; sys.path.insert(0,'${PROJECT_ROOT}'); from finetune.text_encoder import SentenceEncoder"
check "finetune.fusion" \
    "import sys; sys.path.insert(0,'${PROJECT_ROOT}'); from finetune.fusion import MultimodalFusion"
check "rl.disaster_env" \
    "import sys; sys.path.insert(0,'${PROJECT_ROOT}'); from rl.disaster_env import DisasterPrioritizationEnv"
check "rl.policy_network" \
    "import sys; sys.path.insert(0,'${PROJECT_ROOT}'); from rl.policy_network import DisasterPolicyNetwork"
check "llm.explainer" \
    "import sys; sys.path.insert(0,'${PROJECT_ROOT}'); import llm.explainer"

# ── 10. Final summary ─────────────────────────────────────────
echo ""
echo "============================================================"
TOTAL=$((PASS + FAIL))
echo "  Results: ${PASS}/${TOTAL} checks passed"
if [[ $FAIL -eq 0 ]]; then
    echo "  STATUS: ALL GOOD — environment is ready to use!"
else
    echo "  STATUS: ${FAIL} check(s) failed — see [FAIL] lines above."
    echo "  Re-run 02_install_deps.sh if packages are missing."
fi
echo "============================================================"
