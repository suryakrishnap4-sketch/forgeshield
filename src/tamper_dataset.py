import csv
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class TamperDataset(Dataset):
    """PyTorch Dataset returning (image_tensor [3,H,W], mask_tensor [1,H,W], label_tensor [])."""

    def __init__(
        self,
        split_csv: str | Path,
        image_size: Tuple[int, int] = (256, 256),
        max_samples: Optional[int] = None,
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

        img_norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).float()
        mask_bin = (mask > 127).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_bin).unsqueeze(0).float()
        label_tensor = torch.tensor(float(row["label"]), dtype=torch.float32)

        return img_tensor, mask_tensor, label_tensor


if __name__ == "__main__":
    ds = TamperDataset("data/synthetic/splits/train.csv")
    img_t, mask_t, lbl_t = ds[0]
    print(f"Dataset size={len(ds)} | img={tuple(img_t.shape)} | mask={tuple(mask_t.shape)} | label={lbl_t.item()}")