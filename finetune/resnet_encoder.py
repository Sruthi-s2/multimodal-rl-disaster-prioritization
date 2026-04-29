import torch
import torch.nn as nn
from torchvision import models, transforms
from pathlib import Path
from PIL import Image

from finetune.settings import IMAGE_SIZE, IMAGE_FEATURE_DIM, RESNET_NUM_CLASSES


class ResNet18Encoder(nn.Module):
    """ResNet18 with last N blocks unfrozen for fine-tuning on xBD damage classes.

    Dual-mode:
    - Fine-tune mode: forward() returns class logits for supervised training.
    - Feature mode: features() returns 512-d feature vector for RL pipeline.
    """

    def __init__(self, num_classes: int = RESNET_NUM_CLASSES, unfreeze_layers: int = 2):
        super().__init__()

        base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        self.backbone = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
        )
        self.pool = base.avgpool
        self.classifier = nn.Linear(IMAGE_FEATURE_DIM, num_classes)

        self._freeze_backbone()
        self._unfreeze_last_n(unfreeze_layers)

    def _freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def _unfreeze_last_n(self, n: int):
        layers = [
            self.backbone[4],
            self.backbone[5],
            self.backbone[6],
            self.backbone[7],
        ]
        for layer in layers[-n:]:
            for p in layer.parameters():
                p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self._extract(x)
        return self.classifier(feat)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self._extract(x)

    def _extract(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.pool(x)
        return x.flatten(1)

    @staticmethod
    def get_transforms(train: bool = True):
        if train:
            return transforms.Compose([
                transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
                transforms.RandomCrop(IMAGE_SIZE),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: Path, num_classes: int = RESNET_NUM_CLASSES) -> "ResNet18Encoder":
        model = cls(num_classes=num_classes, unfreeze_layers=0)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.eval()
        return model

    @torch.no_grad()
    def encode_pil(self, image: Image.Image) -> torch.Tensor:
        tfm = self.get_transforms(train=False)
        tensor = tfm(image.convert("RGB")).unsqueeze(0)
        return self.features(tensor).squeeze(0)
