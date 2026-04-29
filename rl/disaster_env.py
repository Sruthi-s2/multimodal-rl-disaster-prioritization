import numpy as np
import gymnasium as gym
from gymnasium import spaces

from finetune.settings import (
    FUSED_STATE_DIM, NUM_ACTIONS, PRIORITY_LABELS, SEED,
    REWARD_CORRECT, REWARD_INCORRECT, REWARD_SEVERE_BONUS,
)


def compute_reward(action: int, true_label: str) -> float:
    predicted = PRIORITY_LABELS[action]
    if predicted == true_label:
        bonus = REWARD_SEVERE_BONUS if true_label == "high" else 0.0
        return REWARD_CORRECT + bonus

    priority_rank = {"high": 0, "medium": 1, "low": 2, "request_more_info": 3}
    distance = abs(priority_rank.get(predicted, 3) - priority_rank.get(true_label, 3))
    return REWARD_INCORRECT * 0.5 if distance == 1 else REWARD_INCORRECT


class DisasterPrioritizationEnv(gym.Env):
    """Gymnasium environment for disaster priority decisioning."""

    metadata = {"render_modes": []}

    def __init__(self, states: np.ndarray, labels: list, seed: int = SEED):
        super().__init__()
        assert len(states) == len(labels), "States and labels must have matching length."

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(FUSED_STATE_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        self.base_states = states.astype(np.float32)
        self.base_labels = list(labels)

        self.feedback_states: list[np.ndarray] = []
        self.feedback_labels: list[str] = []

        self.rng = np.random.default_rng(seed)
        self._current_idx = 0

    def _all_states(self) -> np.ndarray:
        if self.feedback_states:
            return np.concatenate([self.base_states, np.stack(self.feedback_states)], axis=0)
        return self.base_states

    def _all_labels(self) -> list:
        return self.base_labels + self.feedback_labels

    def total_size(self) -> int:
        return len(self.base_labels) + len(self.feedback_labels)

    def add_feedback(self, state: np.ndarray, label: str):
        self.feedback_states.append(state.astype(np.float32))
        self.feedback_labels.append(label)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._current_idx = int(self.rng.integers(0, self.total_size()))
        state = self._all_states()[self._current_idx]
        return state.copy(), {}

    def step(self, action: int):
        labels = self._all_labels()
        true_label = labels[self._current_idx]
        reward = compute_reward(int(action), true_label)

        info = {
            "true_label": true_label,
            "predicted_label": PRIORITY_LABELS[int(action)],
            "correct": PRIORITY_LABELS[int(action)] == true_label,
        }

        self._current_idx = int(self.rng.integers(0, self.total_size()))
        next_state = self._all_states()[self._current_idx]
        return next_state.copy(), reward, True, False, info

    def evaluate_all(self, model) -> dict:
        states = self._all_states()
        labels = self._all_labels()
        correct = 0
        per_class = {lbl: {"correct": 0, "total": 0} for lbl in PRIORITY_LABELS}

        for state, label in zip(states, labels):
            action, _ = model.predict(state, deterministic=True)
            predicted = PRIORITY_LABELS[int(action)]
            per_class[label]["total"] += 1
            if predicted == label:
                correct += 1
                per_class[label]["correct"] += 1

        overall = correct / len(labels) if labels else 0.0
        return {"overall_accuracy": overall, "per_class": per_class}
