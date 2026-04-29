import torch
from sentence_transformers import SentenceTransformer
from finetune.settings import TEXT_MODEL_NAME


class SentenceEncoder:
    """Frozen sentence-transformer wrapper for disaster text embedding.

    Produces 384-d float32 vectors. No training or fine-tuning.
    """

    def __init__(self, model_name: str = TEXT_MODEL_NAME, device: str = None):
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        for p in self.model.parameters():
            p.requires_grad = False

    def encode(self, text: str) -> torch.Tensor:
        emb = self.model.encode(text, convert_to_tensor=True, show_progress_bar=False)
        return emb.cpu().float()

    def encode_batch(self, texts: list, batch_size: int = 64) -> torch.Tensor:
        embs = self.model.encode(
            texts, convert_to_tensor=True, batch_size=batch_size, show_progress_bar=False
        )
        return embs.cpu().float()
