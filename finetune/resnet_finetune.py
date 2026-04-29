import json
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np

from finetune.settings import (
    RESNET_EPOCHS, RESNET_LR, RESNET_BATCH_SIZE, RESNET_NUM_CLASSES,
    RESNET_UNFREEZE_LAYERS, IMAGE_ENCODER_CKPT, ARTIFACTS_DIR, SEED,
)
from finetune.resnet_encoder import ResNet18Encoder


DAMAGE_LABEL_TO_IDX = {
    "no-damage": 0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3,
}


class XBDImageDataset(Dataset):
    def __init__(self, rows: list, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = Image.open(row["image_file"]).convert("RGB")
        tensor = self.transform(img)
        damage_label = row.get("damage_level", "un-classified")
        label_idx = DAMAGE_LABEL_TO_IDX.get(damage_label, -1)
        return tensor, label_idx


def finetune(
    labels_csv: Path,
    epochs: int = RESNET_EPOCHS,
    lr: float = RESNET_LR,
    batch_size: int = RESNET_BATCH_SIZE,
    unfreeze_layers: int = RESNET_UNFREEZE_LAYERS,
    save_path: Path = None,
):
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Fine-tuning on: {device}")

    rows = _load_csv(labels_csv)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] != "train"]

    train_rows = [r for r in train_rows if r.get("damage_level") in DAMAGE_LABEL_TO_IDX]
    val_rows = [r for r in val_rows if r.get("damage_level") in DAMAGE_LABEL_TO_IDX]

    # Fallback: if no tier3/test split exists, carve 20% from train data
    if not val_rows:
        from sklearn.model_selection import train_test_split
        train_rows, val_rows = train_test_split(
            train_rows, test_size=0.2, random_state=SEED,
            stratify=[r["damage_level"] for r in train_rows],
        )
        print("No val split found — using 80/20 random split of train data.")

    model = ResNet18Encoder(num_classes=RESNET_NUM_CLASSES, unfreeze_layers=unfreeze_layers).to(device)
    train_loader = DataLoader(
        XBDImageDataset(train_rows, ResNet18Encoder.get_transforms(train=True)),
        batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        XBDImageDataset(val_rows, ResNet18Encoder.get_transforms(train=False)),
        batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, labels_idx in tqdm(train_loader, desc=f"  Epoch {epoch}/{epochs}", leave=False):
            images = images.to(device)
            labels_idx = labels_idx.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels_idx)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            train_correct += (logits.argmax(1) == labels_idx).sum().item()
            train_total += images.size(0)

        val_acc = _evaluate(model, val_loader, device)
        scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": train_loss / max(train_total, 1),
            "train_acc": train_correct / max(train_total, 1),
            "val_acc": val_acc,
        }
        history.append(record)
        print(f"Epoch {epoch}/{epochs} — loss: {record['train_loss']:.4f}  "
              f"train_acc: {record['train_acc']:.1%}  val_acc: {val_acc:.1%}")

    save_path = Path(save_path) if save_path else IMAGE_ENCODER_CKPT
    model.save(save_path)
    print(f"\nSaved fine-tuned model → {save_path}")

    artifacts_dir = Path(ARTIFACTS_DIR)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with open(artifacts_dir / "resnet_training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    return model, history


def _evaluate(model, loader, device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels_idx in loader:
            images, labels_idx = images.to(device), labels_idx.to(device)
            preds = model(images).argmax(1)
            correct += (preds == labels_idx).sum().item()
            total += images.size(0)
    return correct / max(total, 1)


def _load_csv(csv_path: Path) -> list:
    with open(csv_path) as f:
        return list(csv.DictReader(f))
