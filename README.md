# Multimodal RL Disaster Prioritization

A reinforcement learning system that classifies and prioritizes disaster-affected zones using satellite imagery and contextual text. A fine-tuned ResNet18 encodes visual damage features, a frozen sentence-transformer encodes contextual descriptions, and a PPO agent learns to assign priority labels (`high`, `medium`, `low`, `request_more_info`). An Ollama LLM layer generates natural-language explanations for each decision, and a Streamlit app provides a human-in-the-loop (HITL) interface for review and retraining.

---

## Architecture

```
Satellite Image ──► ResNet18 (fine-tuned, 512-d)  ──┐
                                                      ├──► Fusion (512-d) ──► PPO Agent ──► Priority Label
Contextual Text ──► SentenceTransformer (384-d)   ──┘                                         │
                                                                                               ▼
                                                                                    Ollama LLM Explanation
```

**Models:**
- **Image encoder:** ResNet18 fine-tuned on xBD satellite imagery (4 damage classes: `no-damage`, `minor-damage`, `major-damage`, `destroyed`)
- **Text encoder:** `all-MiniLM-L6-v2` (frozen, 384-d)
- **Fusion:** Two projection heads → 512-d concatenated state
- **RL agent:** PPO with a custom `DisasterPolicyNetwork` (LayerNorm + Dropout), trained via stable-baselines3
- **LLM:** Ollama `qwen2.5:7b` (with fallback to `qwen2.5:1.5b`) for decision rationale

---

## Project Structure

```
multimodal-rl-disaster-prioritization/
├── finetune/
│   ├── settings.py          # All paths, hyperparams, label mappings
│   ├── prepare_xbd.py       # Parse xBD dataset → labels.csv
│   ├── resnet_encoder.py    # ResNet18 model (logits + 512-d feature mode)
│   ├── resnet_finetune.py   # Fine-tuning training loop
│   ├── text_encoder.py      # Frozen sentence-transformer wrapper
│   ├── fusion.py            # Multimodal fusion (image + text → 512-d)
│   └── feature_cache.py     # Extract and cache fused features to disk
├── rl/
│   ├── disaster_env.py      # Custom Gymnasium environment with HITL buffer
│   ├── policy_network.py    # PPO custom feature extractor
│   ├── ppo_trainer.py       # Train / retrain / load PPO agent
│   └── hitl_retrainer.py    # HITL retraining manager for Streamlit
├── llm/
│   ├── explainer.py         # Ollama API calls → structured JSON rationale
│   └── pipeline.py          # End-to-end inference pipeline
├── app/
│   └── app.py               # Streamlit 5-tab demo (upload, predict, HITL, retrain, metrics)
├── notebooks/
│   ├── 01_data_prep_and_resnet_finetune.ipynb   # Data prep + ResNet18 fine-tuning
│   └── 02_train_ppo_agent.ipynb                 # PPO training + evaluation
├── data/
│   └── raw/train/           # xBD dataset (images/, labels/, targets/)
├── checkpoints/             # Saved model weights (gitignored)
├── artifacts/               # Training plots and outputs (gitignored)
└── requirements.txt
```

---

## Setup

### Prerequisites
- Python 3.10
- [Conda](https://docs.conda.io/) (recommended)
- [Ollama](https://ollama.com/) with `qwen2.5:7b` pulled (`ollama pull qwen2.5:7b`)
- xBD dataset extracted to `data/raw/`

### Environment

```bash
conda create -n disaster-rl python=3.10 -y
conda activate disaster-rl
pip install -r requirements.txt
pip install jupyter ipykernel
python -m ipykernel install --user --name=disaster-rl --display-name="Disaster RL"
```

### Dataset

Download the xBD dataset and extract it so the structure is:

```
data/raw/train/
├── images/
├── labels/
└── targets/
```

---

## Usage

### 1. Fine-tune ResNet18 + Cache Features

Open and run all cells in:

```
notebooks/01_data_prep_and_resnet_finetune.ipynb
```

This parses the xBD dataset, fine-tunes ResNet18, and caches multimodal fused features to `data/interim/cached_features/`.

### 2. Train PPO Agent

Open and run all cells in:

```
notebooks/02_train_ppo_agent.ipynb
```

This trains the PPO agent on the cached features and saves the policy to `checkpoints/ppo_agent`.

### 3. Run the Streamlit App

```bash
conda activate disaster-rl
streamlit run app/app.py
```

The app provides tabs for:
- **Upload & Predict** — run end-to-end inference on a new image
- **HITL Review** — review agent decisions and provide corrections
- **Retrain** — trigger PPO retraining from HITL feedback
- **Metrics** — view training history and confusion matrices
- **Settings** — configure model paths and thresholds

---

## Key Hyperparameters

| Parameter | Value |
|---|---|
| ResNet18 epochs | 20 |
| ResNet18 learning rate | 1e-4 |
| ResNet18 batch size | 32 |
| PPO total timesteps | 100,000 |
| PPO learning rate | 3e-4 |
| PPO n_steps | 2,048 |
| Fused state dimension | 512 |
| HITL retrain timesteps | 2,000 |

---

## Label Mapping

xBD damage levels map to RL priority labels as follows:

| xBD Damage Level | Priority |
|---|---|
| `destroyed` | `high` |
| `major-damage` | `high` |
| `minor-damage` | `medium` |
| `no-damage` | `low` |

---

## Dependencies

- `torch` / `torchvision` — image model
- `sentence-transformers` — text encoder
- `stable-baselines3` + `gymnasium` — PPO training
- `streamlit` — demo app
- `scikit-learn` — evaluation metrics
- `plotly` — interactive charts
- `ollama` (local) — LLM explanations

