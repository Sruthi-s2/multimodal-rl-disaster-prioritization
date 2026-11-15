#!/usr/bin/env bash
# Always load conda module for OSC
module load miniconda3/24.1.2-py310

conda activate disaster-rl

streamlit run app/app.py --server.port 8501 --server.address 0.0.0.0

echo ""
echo "If running on OSC, open a tunnel from your local machine:"
echo "  ssh -N -L 8501:$(hostname -f):8501 <your_osc_username>@pitzer.osc.edu"
echo "Then open: http://localhost:8501"
