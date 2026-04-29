import csv
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from finetune.settings import CACHE_DIR, IMAGE_ENCODER_CKPT
from finetune.resnet_encoder import ResNet18Encoder
from finetune.text_encoder import SentenceEncoder
from finetune.fusion import MultimodalFusion


def cache_features(labels_csv: Path, output_dir: Path = None, encoder_ckpt: Path = None):
    """Extract and cache image + text + fused features for all rows in labels.csv."""
    output_dir = Path(output_dir) if output_dir else CACHE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_csv(labels_csv)
    image_paths = [r["image_file"] for r in rows]
    texts = [r["text"] for r in rows]
    labels = [r["priority"] for r in rows]

    print(f"Caching features for {len(rows)} samples...")

    image_encoder = ResNet18Encoder()
    if encoder_ckpt and Path(encoder_ckpt).exists():
        image_encoder.load_state_dict(torch.load(encoder_ckpt, weights_only=True, map_location="cpu"))
        print(f"  Loaded fine-tuned encoder: {encoder_ckpt}")
    image_encoder.eval()

    tfm = ResNet18Encoder.get_transforms(train=False)

    print("  Extracting image features...")
    img_feats = []
    for path in tqdm(image_paths, desc="  Images"):
        img = Image.open(path).convert("RGB")
        tensor = tfm(img).unsqueeze(0)
        with torch.no_grad():
            feat = image_encoder.features(tensor).squeeze(0)
        img_feats.append(feat)
    image_features = torch.stack(img_feats)

    print("  Extracting text features...")
    text_encoder = SentenceEncoder()
    text_features = text_encoder.encode_batch(texts)

    print("  Fusing features...")
    fusion = MultimodalFusion()
    fusion.eval()
    with torch.no_grad():
        fused_states = fusion(image_features, text_features)

    np.save(output_dir / "image_features.npy", image_features.numpy())
    np.save(output_dir / "text_features.npy", text_features.numpy())
    np.save(output_dir / "fused_states.npy", fused_states.numpy())
    np.save(output_dir / "labels.npy", np.array(labels))
    torch.save(fusion.state_dict(), output_dir / "fusion_weights.pt")

    print(f"Cached to: {output_dir}")
    return fused_states.numpy(), labels


def load_cached(cache_dir: Path = None) -> tuple:
    cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
    states = np.load(cache_dir / "fused_states.npy").astype(np.float32)
    labels = list(np.load(cache_dir / "labels.npy"))
    return states, labels


def _read_csv(csv_path: Path) -> list:
    with open(csv_path) as f:
        return list(csv.DictReader(f))
