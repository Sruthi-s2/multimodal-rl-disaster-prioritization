import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym

from finetune.settings import FUSED_STATE_DIM


class DisasterPolicyNetwork(BaseFeaturesExtractor):
    """Custom PPO feature extractor: 512-d fused state → 256-d latent representation."""

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)

        self.net = nn.Sequential(
            nn.Linear(FUSED_STATE_DIM, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)


POLICY_KWARGS = dict(
    features_extractor_class=DisasterPolicyNetwork,
    features_extractor_kwargs=dict(features_dim=256),
    net_arch=[],
)
