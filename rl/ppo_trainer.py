import numpy as np
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from finetune.settings import (
    PPO_TOTAL_TIMESTEPS, PPO_LEARNING_RATE, PPO_N_STEPS,
    PPO_BATCH_SIZE, PPO_N_EPOCHS, PPO_GAMMA, SEED,
    RL_AGENT_CKPT, PPO_RETRAIN_TIMESTEPS,
)
from rl.disaster_env import DisasterPrioritizationEnv
from rl.policy_network import POLICY_KWARGS


class MetricsCallback(BaseCallback):
    def __init__(self, eval_env: DisasterPrioritizationEnv, eval_freq: int = 5000, verbose: int = 0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.history: list[dict] = []

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            metrics = self.eval_env.evaluate_all(self.model)
            metrics["step"] = self.n_calls
            self.history.append(metrics)
            if self.verbose:
                print(f"  Step {self.n_calls}: accuracy={metrics['overall_accuracy']:.1%}")
        return True


def build_env(states: np.ndarray, labels: list) -> Monitor:
    env = DisasterPrioritizationEnv(states=states, labels=labels, seed=SEED)
    return Monitor(env)


def train(
    states: np.ndarray,
    labels: list,
    total_timesteps: int = PPO_TOTAL_TIMESTEPS,
    save_path: Path = None,
    verbose: int = 1,
) -> tuple:
    save_path = Path(save_path) if save_path else RL_AGENT_CKPT
    save_path.parent.mkdir(parents=True, exist_ok=True)

    env = build_env(states, labels)
    eval_env = DisasterPrioritizationEnv(states=states, labels=labels, seed=SEED + 1)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=PPO_LEARNING_RATE,
        n_steps=PPO_N_STEPS,
        batch_size=PPO_BATCH_SIZE,
        n_epochs=PPO_N_EPOCHS,
        gamma=PPO_GAMMA,
        policy_kwargs=POLICY_KWARGS,
        seed=SEED,
        verbose=verbose,
    )

    cb = MetricsCallback(eval_env=eval_env, eval_freq=max(1000, total_timesteps // 20), verbose=verbose)
    model.learn(total_timesteps=total_timesteps, callback=cb)
    model.save(str(save_path))

    final_metrics = eval_env.evaluate_all(model)
    print(f"\nTraining complete. Accuracy: {final_metrics['overall_accuracy']:.1%}")
    print(f"Model saved → {save_path}")

    return model, cb.history, final_metrics


def retrain(
    model: PPO,
    env: DisasterPrioritizationEnv,
    timesteps: int = PPO_RETRAIN_TIMESTEPS,
    save_path: Path = None,
) -> tuple:
    save_path = Path(save_path) if save_path else RL_AGENT_CKPT
    monitored = Monitor(env)
    model.set_env(monitored)
    model.learn(total_timesteps=timesteps, reset_num_timesteps=False)

    metrics = env.evaluate_all(model)
    model.save(str(save_path))
    return model, metrics


def load_model(path: Path = None) -> PPO:
    path = Path(path) if path else RL_AGENT_CKPT
    return PPO.load(str(path))
