#!/usr/bin/env bash
# ============================================================
# 03_register_kernel.sh
# Registers the disaster-rl conda environment as a Jupyter
# kernel so it appears in:
#   - OSC OnDemand Jupyter Notebook sessions
#   - Any local Jupyter server
# ============================================================

set -euo pipefail

ENV_NAME="disaster-rl"
KERNEL_NAME="disaster-rl"
KERNEL_DISPLAY="disaster-rl (Python 3.10)"

echo "============================================================"
echo "  Registering Jupyter kernel: ${KERNEL_DISPLAY}"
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

# ── 2. Verify env and ipykernel exist ────────────────────────
if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
    echo "ERROR: Environment '${ENV_NAME}' not found. Run 01_create_env.sh first."
    exit 1
fi

conda run -n "${ENV_NAME}" python -c "import ipykernel" 2>/dev/null || {
    echo "ERROR: ipykernel not found in '${ENV_NAME}'. Run 02_install_deps.sh first."
    exit 1
}

# ── 3. Register kernel ────────────────────────────────────────
echo "Registering kernel for current user ..."
conda run -n "${ENV_NAME}" python -m ipykernel install \
    --user \
    --name "${KERNEL_NAME}" \
    --display-name "${KERNEL_DISPLAY}"

# ── 4. Confirm ────────────────────────────────────────────────
echo ""
echo "Registered kernels:"
conda run -n "${ENV_NAME}" jupyter kernelspec list

echo ""
echo "============================================================"
echo "  Kernel '${KERNEL_DISPLAY}' is ready."
echo ""
echo "  In OSC OnDemand Jupyter:"
echo "    1. Go to https://ondemand.osc.edu"
echo "    2. Interactive Apps -> Jupyter Notebook"
echo "    3. Select kernel: '${KERNEL_DISPLAY}'"
echo ""
echo "  In OSC OnDemand Code Server (VS Code):"
echo "    1. Go to https://ondemand.osc.edu"
echo "    2. Interactive Apps -> Code Server"
echo "    3. Open a .ipynb file -> select kernel '${KERNEL_DISPLAY}'"
echo "============================================================"
echo ""
echo "Done. Next step: run  04_verify_setup.sh"
