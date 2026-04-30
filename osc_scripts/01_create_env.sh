#!/usr/bin/env bash
# ============================================================
# 01_create_env.sh
# Loads miniconda on OSC and creates the disaster-rl conda
# environment with Python 3.10.20.
# Safe to re-run — skips creation if env already exists.
# ============================================================

set -euo pipefail

ENV_NAME="disaster-rl"
PYTHON_VERSION="3.10.20"

echo "============================================================"
echo "  Creating conda environment: ${ENV_NAME} (Python ${PYTHON_VERSION})"
echo "============================================================"

# ── 1. Load miniconda module (OSC module system) ─────────────
# Try the most common OSC module names in order
LOADED=0
for MOD in miniconda3/24.1.2-py310 miniconda3 miniconda3/4.12.0 miniconda3/23.5.2 anaconda3 python/3.10; do
    if module load "${MOD}" 2>/dev/null; then
        echo "Loaded module: ${MOD}"
        LOADED=1
        break
    fi
done

if [[ $LOADED -eq 0 ]]; then
    # conda might already be in PATH (e.g. user initialised it)
    if ! command -v conda &>/dev/null; then
        echo "ERROR: Could not load any miniconda/anaconda module and conda is not in PATH."
        echo "Run 'module avail miniconda' to see what is available on this cluster."
        exit 1
    else
        echo "conda already in PATH: $(conda --version)"
    fi
fi

# ── 2. Create env (skip if already exists) ───────────────────
if conda env list | grep -qE "^${ENV_NAME}\s"; then
    echo "Environment '${ENV_NAME}' already exists — skipping creation."
else
    echo "Creating environment '${ENV_NAME}' ..."
    conda create -y -n "${ENV_NAME}" python="${PYTHON_VERSION}"
    echo "Environment created successfully."
fi

# ── 3. Confirm ───────────────────────────────────────────────
echo ""
echo "Python in environment:"
conda run -n "${ENV_NAME}" python --version

echo ""
echo "Done. Next step: run  02_install_deps.sh"
