import csv
import io
import random
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.ela_baseline import compute_ela


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def apply_forensic_augmentation(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply random JPEG compression and mild camera blur to simulate phone uploads."""
    out = rgb.copy()
    if rng.random() < 0.7:
        quality = rng.randint(45, 85)
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)

    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=rng.uniform(0.3, 1.0))

    return out


class TamperDataset(Dataset):
    """PyTorch Dataset returning (image_tensor [C,H,W], mask_tensor [1,H,W], label_tensor [])."""

    def __init__(
        self,
        split_csv: str | Path,
        image_size: Tuple[int, int] = (256, 256),
        max_samples: Optional[int] = None,
        augment: bool = False,
        use_ela_channel: bool = False,
        seed: int = 42,
    ) -> None:
        self.split_csv = Path(split_csv)
        if not self.split_csv.exists():
            raise FileNotFoundError(f"Split CSV not found: {self.split_csv}")

        with open(self.split_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        if max_samples is not None:
            rows = rows[:max_samples]

        self.rows = rows
        self.image_size = image_size
        self.augment = augment
        self.use_ela_channel = use_ela_channel
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        bgr = cv2.imread(row["image_path"])
        if bgr is None:
            raise FileNotFoundError(f"Missing image: {row['image_path']}")
        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Missing mask: {row['mask_path']}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, self.image_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)

        if self.augment:
            rgb = apply_forensic_augmentation(rgb, self.rng)

        img_norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

        if self.use_ela_channel:
            bgr_resized = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ela_map, _ = compute_ela(bgr_resized)
            ela_gray = (ela_map.mean(axis=2, keepdims=True).astype(np.float32) / 255.0 - 0.5) / 0.25
            img_norm = np.concatenate([img_norm, ela_gray], axis=2)

        img_tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).float()
        mask_bin = (mask > 127).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_bin).unsqueeze(0).float()
        label_tensor = torch.tensor(float(row["label"]), dtype=torch.float32)

        return img_tensor, mask_tensor, label_tensor