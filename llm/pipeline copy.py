import torch
import numpy as np
from pathlib import Path
from PIL import Image

from finetune.settings import PRIORITY_LABELS, IMAGE_ENCODER_CKPT, RL_AGENT_CKPT, CACHE_DIR
from finetune.resnet_encoder import ResNet18Encoder
from finetune.text_encoder import SentenceEncoder
from finetune.fusion import MultimodalFusion
from rl.ppo_trainer import load_model
from llm.explainer import explain_priority, ollama_available


class InferencePipeline:
    """End-to-end predictor: PIL image + disaster text → priority + confidence + LLM rationale."""

    def __init__(
        self,
        encoder_ckpt: Path = None,
        agent_ckpt: Path = None,
        fusion_weights: Path = None,
        use_llm: bool = True,
    ):
        encoder_ckpt  = Path(encoder_ckpt)  if encoder_ckpt  else IMAGE_ENCODER_CKPT
        agent_ckpt    = Path(agent_ckpt)    if agent_ckpt    else RL_AGENT_CKPT
        fusion_weights = Path(fusion_weights) if fusion_weights else CACHE_DIR / "fusion_weights.pt"

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.image_encoder = ResNet18Encoder.load(encoder_ckpt).to(self.device)
        self.image_encoder.eval()

        self.text_encoder = SentenceEncoder()

        self.fusion = MultimodalFusion()
        if fusion_weights.exists():
            self.fusion.load_state_dict(torch.load(fusion_weights, weights_only=True, map_location=self.device))
        self.fusion.to(self.device)
        self.fusion.eval()

        self.agent = load_model(agent_ckpt)
        self.use_llm = use_llm and ollama_available()
        self._tfm = ResNet18Encoder.get_transforms(train=False)

    def predict(self, image: Image.Image, text: str) -> dict:
        img_feat = self._encode_image(image)
        txt_feat = self.text_encoder.encode(text).unsqueeze(0).to(self.device)

        with torch.no_grad():
            fused = self.fusion(img_feat, txt_feat).squeeze(0).cpu().numpy()

        action, _ = self.agent.predict(fused, deterministic=True)
        priority = PRIORITY_LABELS[int(action)]
        confidence = self._estimate_confidence(fused)

        explanation = {}
        if self.use_llm:
            explanation = explain_priority(
                priority=priority,
                damage_level=self._image_damage_guess(img_feat),
                image_desc=f"Satellite image analyzed, feature norm={img_feat.norm().item():.2f}",
                text_summary=text[:200],
            )

        return {
            "priority": priority,
            "confidence": float(confidence),
            "explanation": explanation,
        }

    def predict_batch(self, samples: list) -> list:
        results = []
        for item in samples:
            result = self.predict(item["image"], item["text"])
            result["id"] = item.get("id", "")
            results.append(result)
        results.sort(key=lambda x: (["high", "medium", "low", "request_more_info"].index(x["priority"]), -x["confidence"]))
        return results

    def get_fused_state(self, image: Image.Image, text: str) -> np.ndarray:
        img_feat = self._encode_image(image)
        txt_feat = self.text_encoder.encode(text).unsqueeze(0).to(self.device)
        with torch.no_grad():
            fused = self.fusion(img_feat, txt_feat).squeeze(0).cpu().numpy()
        return fused.astype(np.float32)

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        tensor = self._tfm(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.image_encoder.features(tensor)
        return feat

    def _estimate_confidence(self, state: np.ndarray) -> float:
        policy_device = next(self.agent.policy.parameters()).device

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=policy_device
        ).unsqueeze(0)

        with torch.no_grad():
            action_probs = self.agent.policy.get_distribution(
                state_tensor
            ).distribution.probs.detach().cpu().numpy()[0]

        return float(action_probs.max())

    def _image_damage_guess(self, img_feat: torch.Tensor) -> str:
        with torch.no_grad():
            logits = self.image_encoder.classifier(img_feat.to(self.device)).cpu()
            idx = logits.argmax(1).item()
        damage_classes = ["no-damage", "minor-damage", "major-damage", "destroyed"]
        return damage_classes[idx]
