import numpy as np
from pathlib import Path
from stable_baselines3 import PPO

from finetune.settings import RL_AGENT_CKPT, PPO_RETRAIN_TIMESTEPS
from finetune.feature_cache import load_cached
from rl.disaster_env import DisasterPrioritizationEnv
from rl.ppo_trainer import retrain, load_model


class HITLRetrainer:
    """Human-in-the-Loop retraining manager for the Streamlit app.

    Accepts human corrections, accumulates them in the RL environment's
    feedback buffer, and triggers short PPO update rounds.
    """

    def __init__(self, agent_ckpt: Path = None, cache_dir: Path = None):
        states, labels = load_cached(cache_dir)
        self.env = DisasterPrioritizationEnv(states=states, labels=labels)
        self.model = load_model(agent_ckpt)
        self._correction_count = 0

    def add_correction(self, state: np.ndarray, correct_label: str):
        self.env.add_feedback(state.astype(np.float32), correct_label)
        self._correction_count += 1

    def retrain_round(self, timesteps: int = PPO_RETRAIN_TIMESTEPS, save_path: Path = None) -> dict:
        save_path = Path(save_path) if save_path else RL_AGENT_CKPT
        self.model, metrics = retrain(
            model=self.model,
            env=self.env,
            timesteps=timesteps,
            save_path=save_path,
        )
        return {
            "overall_accuracy": metrics["overall_accuracy"],
            "per_class": metrics["per_class"],
            "feedback_samples": self._correction_count,
            "total_samples": self.env.total_size(),
        }

    def correction_count(self) -> int:
        return self._correction_count

    def accuracy(self) -> float:
        return self.env.evaluate_all(self.model)["overall_accuracy"]
