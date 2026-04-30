#!/usr/bin/env bash
# ============================================================
# run_all.sh
# Master setup script — runs all steps in order.
# Upload this folder to OSC and run:
#
#   cd osc_scripts
#   chmod +x *.sh
#   bash run_all.sh
#
# Stops immediately if any step fails.
# Safe to re-run — skips already-completed steps.
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

run_step() {
    local num="$1"
    local script="$2"
    local desc="$3"
    echo ""
    echo "############################################################"
    echo "#  STEP ${num}: ${desc}"
    echo "############################################################"
    bash "${SCRIPT_DIR}/${script}"
    echo ""
    echo "  -> Step ${num} completed."
}

echo "############################################################"
echo "#  disaster-rl OSC Environment Setup"
echo "#  $(date)"
echo "############################################################"

run_step 0 "00_check_environment.sh" "Check system environment"
run_step 1 "01_create_env.sh"        "Create conda environment (Python 3.10)"
run_step 2 "02_install_deps.sh"      "Install all dependencies"
run_step 3 "03_register_kernel.sh"   "Register Jupyter kernel"
run_step 4 "04_verify_setup.sh"      "Verify full setup"
run_step 5 "05_install_vscode.sh"   "Install VS Code (no sudo)"

echo ""
echo "############################################################"
echo "#  SETUP COMPLETE"
echo "#"
echo "#  Next steps:"
echo "#"
echo "#  Option A — Jupyter Notebook (for running notebooks):"
echo "#    1. Go to https://ondemand.osc.edu"
echo "#    2. Interactive Apps -> Jupyter Notebook"
echo "#    3. Select kernel: 'disaster-rl (Python 3.10)'"
echo "#    4. Open notebooks/01_data_prep_and_resnet_finetune.ipynb"
echo "#"
echo "#  Option B — Code Server / VS Code in browser:"
echo "#    1. Go to https://ondemand.osc.edu"
echo "#    2. Interactive Apps -> Code Server"
echo "#    3. Open project folder"
echo "#    4. Select kernel: 'disaster-rl (Python 3.10)'"
echo "#"
echo "#  Option C — Run Streamlit app:"
echo "#    bash osc_scripts/06_run_streamlit.sh"
echo "#    Then on LOCAL machine:"
echo "#    ssh -N -L 8501:<node_hostname>:8501 <username>@pitzer.osc.edu"
echo "#    Open: http://localhost:8501"
echo "#"
echo "############################################################"
