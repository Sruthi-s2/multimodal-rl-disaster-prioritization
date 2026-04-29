from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

# Data paths
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_INTERIM_DIR = ROOT_DIR / "data" / "interim"
DATA_FINAL_DIR = ROOT_DIR / "data" / "final"

LABELS_CSV = DATA_FINAL_DIR / "labels.csv"
CACHE_DIR = DATA_INTERIM_DIR / "cached_features"

# Checkpoint paths
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
IMAGE_ENCODER_CKPT = CHECKPOINTS_DIR / "resnet18_finetuned.pt"
RL_AGENT_CKPT = CHECKPOINTS_DIR / "ppo_agent"

# Artifacts
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

# Image encoder
IMAGE_SIZE = 224
IMAGE_FEATURE_DIM = 512

# Text encoder
TEXT_MODEL_NAME = "all-MiniLM-L6-v2"
TEXT_FEATURE_DIM = 384

# Fusion
PROJECTION_DIM = 256
FUSED_STATE_DIM = PROJECTION_DIM * 2  # 512

# RL
PRIORITY_LABELS = ["high", "medium", "low", "request_more_info"]
NUM_ACTIONS = len(PRIORITY_LABELS)

REWARD_CORRECT = 1.0
REWARD_INCORRECT = -1.0
REWARD_SEVERE_BONUS = 0.5

# ResNet18 fine-tuning
RESNET_NUM_CLASSES = 4
RESNET_EPOCHS = 20
RESNET_LR = 1e-4
RESNET_BATCH_SIZE = 32
RESNET_UNFREEZE_LAYERS = 2

# PPO training
PPO_TOTAL_TIMESTEPS = 100_000
PPO_LEARNING_RATE = 3e-4
PPO_N_STEPS = 2048
PPO_BATCH_SIZE = 64
PPO_N_EPOCHS = 10
PPO_GAMMA = 0.99
PPO_RETRAIN_TIMESTEPS = 2000

# xBD damage → priority mapping
XBD_DAMAGE_TO_PRIORITY = {
    "destroyed":    "high",
    "major-damage": "high",
    "minor-damage": "medium",
    "no-damage":    "low",
    "un-classified": "request_more_info",
}

# LLM
OLLAMA_MODEL = "llama3.2:latest"
OLLAMA_FALLBACK_MODEL = "llama3:latest"
OLLAMA_BASE_URL = "http://localhost:11434"

SEED = 42
