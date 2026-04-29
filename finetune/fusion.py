import torch
import torch.nn as nn
from pathlib import Path

from finetune.settings import IMAGE_FEATURE_DIM, TEXT_FEATURE_DIM, PROJECTION_DIM


class MultimodalFusion(nn.Module):
    """Project image and text features to a common space, then fuse via concatenation.

    Architecture:
        image (512-d) → LayerNorm → Linear(256) → ReLU
        text  (384-d) → LayerNorm → Linear(256) → ReLU
        concat → 512-d fused state
    """

    def __init__(self):
        super().__init__()
        self.image_branch = nn.Sequential(
            nn.LayerNorm(IMAGE_FEATURE_DIM),
            nn.Linear(IMAGE_FEATURE_DIM, PROJECTION_DIM),
            nn.ReLU(),
        )
        self.text_branch = nn.Sequential(
            nn.LayerNorm(TEXT_FEATURE_DIM),
            nn.Linear(TEXT_FEATURE_DIM, PROJECTION_DIM),
            nn.ReLU(),
        )

    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        img = self.image_branch(image_features)
        txt = self.text_branch(text_features)
        return torch.cat([img, txt], dim=-1)

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: Path) -> "MultimodalFusion":
        m = cls()
        m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        m.eval()
        return m
