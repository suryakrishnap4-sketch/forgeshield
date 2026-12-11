import argparse
import json
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.tamper_dataset import TamperDataset
from src.tamper_unet import TamperUNet


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy + Soft Dice loss for imbalanced tamper masks."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1e-5) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)
        intersection = (probs_flat * targets_flat).sum(dim=1)
        dice_score = (2.0 * intersection + self.smooth) / (
            probs_flat.sum(dim=1) + targets_flat.sum(dim=1) + self.smooth
        )
        dice_loss = 1.0 - dice_score.mean()
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def compute_batch_dice(logits: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5) -> float:
    preds = (torch.sigmoid(logits) > thresh).float()
    intersection = (preds * targets).sum().item()
    denom = preds.sum().item() + targets.sum().item()
    if denom == 0:
        return 1.0
    return (2.0 * intersection) / denom


def train_model(
    train_csv: Path = Path("data/synthetic/splits/train.csv"),
    val_csv: Path = Path("data/synthetic/splits/val.csv"),
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 1e-3,
    max_train_samples: int | None = None,
    checkpoint_out: Path = Path("checkpoints/tamper_unet_best.pt"),
    metrics_out: Path = Path("docs/tamper_train_metrics.json"),
) -> Tuple[TamperUNet, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    train_ds = TamperDataset(train_csv, max_samples=max_train_samples)
    val_ds = TamperDataset(val_csv, max_samples=max_train_samples)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TamperUNet(encoder_name="resnet34", encoder_weights="imagenet").to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_dice = 0.0
        for imgs, masks, _ in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            train_dice += compute_batch_dice(logits.detach(), masks) * imgs.size(0)

        train_loss /= len(train_ds)
        train_dice /= len(train_ds)

        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                loss = criterion(logits, masks)
                val_loss += loss.item() * imgs.size(0)
                val_dice += compute_batch_dice(logits, masks) * imgs.size(0)

        val_loss /= len(val_ds)
        val_dice /= len(val_ds)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_dice": round(train_dice, 4),
            "val_loss": round(val_loss, 4),
            "val_dice": round(val_dice, 4),
        })
        print(f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} dice={train_dice:.4f} | val_loss={val_loss:.4f} dice={val_dice:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_out)

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    summary = {"device": str(device), "best_val_loss": round(best_val_loss, 4), "history": history}
    metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return model, summary


def overfit_8_images_check() -> None:
    """Day 32 sanity check: overfit 8 tampered images to prove gradient flow & learning."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    ds = TamperDataset("data/synthetic/splits/train.csv", max_samples=40)
    tampered_indices = [i for i, r in enumerate(ds.rows) if int(r["label"]) == 1][:8]
    subset = torch.utils.data.Subset(ds, tampered_indices)
    loader = DataLoader(subset, batch_size=8, shuffle=False)
    imgs, masks, _ = next(iter(loader))
    imgs, masks = imgs.to(device), masks.to(device)

    model = TamperUNet(encoder_name="resnet34", encoder_weights="imagenet").to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    for step in range(1, 41):
        model.train()
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

    final_dice = compute_batch_dice(logits.detach(), masks)
    print(f"Overfit-8 complete -> final_loss={loss.item():.4f}, final_dice={final_dice:.4f}")
    assert final_dice > 0.75, f"Expected overfit Dice > 0.75, got {final_dice:.4f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit-test", action="store_true", help="Run 8-image overfit check")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    if args.overfit_test:
        overfit_8_images_check()
    else:
        train_model(epochs=args.epochs, max_train_samples=args.max_samples)