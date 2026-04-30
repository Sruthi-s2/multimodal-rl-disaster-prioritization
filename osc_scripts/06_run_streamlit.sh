#!/usr/bin/env bash
# =============================================================================
# 06_run_streamlit.sh
# Run the Streamlit app + Ollama LLM on OSC Pitzer
#
# Usage (on OSC compute node or login node):
#   bash osc_scripts/06_run_streamlit.sh
#
# Then on YOUR LOCAL MACHINE, run:
#   ssh -N -L 8501:localhost:8501 <OSC_username>@pitzer.osc.edu
# Then open:  http://localhost:8501
# =============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT=${STREAMLIT_PORT:-8501}
OLLAMA_PORT=${OLLAMA_PORT:-11434}

echo "============================================================"
echo "  Disaster Prioritization – Streamlit Launcher"
echo "  Project: $PROJECT_DIR"
echo "  Streamlit port: $PORT"
echo "============================================================"

# ── 1. Load modules & activate conda env ─────────────────────────────────────
module purge
module load miniconda3/24.1.2-py310

CONDA_BASE=$(conda info --base 2>/dev/null)
source "$CONDA_BASE/etc/profile.d/conda.sh"

if ! conda env list | grep -q "^disaster-rl"; then
    echo "ERROR: 'disaster-rl' conda env not found. Run 01_create_env.sh first."
    exit 1
fi

conda activate disaster-rl
echo "✓ Activated conda env: disaster-rl"

# ── 2. Start Ollama (if not already running) ──────────────────────────────────
OLLAMA_BIN=""
for p in "$HOME/.local/bin/ollama" "/usr/local/bin/ollama" "$(which ollama 2>/dev/null)"; do
    if [[ -x "$p" ]]; then
        OLLAMA_BIN="$p"
        break
    fi
done

if [[ -z "$OLLAMA_BIN" ]]; then
    echo "WARNING: Ollama not found. LLM explanations will be disabled."
    echo "         Install Ollama: curl -fsSL https://ollama.com/install.sh | sh"
    echo "         Then run: ollama pull qwen2.5:3b"
else
    if curl -s "http://localhost:${OLLAMA_PORT}/api/tags" >/dev/null 2>&1; then
        echo "✓ Ollama already running on port $OLLAMA_PORT"
    else
        echo "Starting Ollama server..."
        OLLAMA_HOST="0.0.0.0:${OLLAMA_PORT}" nohup "$OLLAMA_BIN" serve \
            > "$PROJECT_DIR/ollama.log" 2>&1 &
        OLLAMA_PID=$!
        echo "  Ollama PID: $OLLAMA_PID"

        # Wait up to 15 s for Ollama to be ready
        for i in $(seq 1 15); do
            if curl -s "http://localhost:${OLLAMA_PORT}/api/tags" >/dev/null 2>&1; then
                echo "✓ Ollama ready (took ${i}s)"
                break
            fi
            sleep 1
        done
    fi

    # Pull model if not already downloaded
    if ! "$OLLAMA_BIN" list 2>/dev/null | grep -q "qwen2.5:3b"; then
        echo "Pulling qwen2.5:3b (this may take a few minutes)..."
        "$OLLAMA_BIN" pull qwen2.5:3b
    else
        echo "✓ qwen2.5:3b model already present"
    fi

    # Pull fallback model
    if ! "$OLLAMA_BIN" list 2>/dev/null | grep -q "qwen2.5:1.5b"; then
        echo "Pulling qwen2.5:1.5b (fallback)..."
        "$OLLAMA_BIN" pull qwen2.5:1.5b || true
    fi
fi

# ── 3. Launch Streamlit ───────────────────────────────────────────────────────
NODE_HOSTNAME=$(hostname -f)

echo ""
echo "============================================================"
echo "  Streamlit starting..."
echo ""
echo "  On YOUR LOCAL MACHINE, run this command:"
echo "  ssh -N -L ${PORT}:${NODE_HOSTNAME}:${PORT} <your_osc_username>@pitzer.osc.edu"
echo ""
echo "  Then open:  http://localhost:${PORT}"
echo "============================================================"
echo ""

cd "$PROJECT_DIR"
streamlit run app/app.py \
    --server.port "$PORT" \
    --server.address "0.0.0.0" \
    --server.headless true \
    --browser.gatherUsageStats false \
    --server.fileWatcherType none
