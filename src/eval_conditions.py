import csv
import io
import random
from pathlib import Path
from typing import Callable, Dict, List

import cv2
import numpy as np
import torch
from PIL import Image

from src.metrics_utils import compute_auroc
from src.tamper_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.tamper_unet import TamperUNet


def degrade_compressed(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=50)
    buf.seek(0)
    out_rgb = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def degrade_phone_photo(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = bgr.shape[:2]
    angle = rng.uniform(-2.5, 2.5)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 0.98)
    warped = cv2.warpAffine(bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    noise = np.random.RandomState(42).normal(0, 6.0, warped.shape).astype(np.float32)
    noisy = np.clip(warped.astype(np.float32) * rng.uniform(0.9, 1.08) + noise, 0, 255).astype(np.uint8)
    return degrade_compressed(noisy, rng)


def evaluate_per_condition(
    test_csv: Path = Path("data/synthetic/splits/test.csv"),
    checkpoint_path: Path = Path("checkpoints/tamper_unet_aug_best.pt"),
    report_path: Path = Path("docs/per_condition_results.md"),
    thresh: float = 0.5,
) -> Dict[str, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TamperUNet(encoder_name="resnet34", encoder_weights=None, in_channels=3).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    with open(test_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    conditions: Dict[str, Callable[[np.ndarray, random.Random], np.ndarray] | None] = {
        "Original / High-Quality": None,
        "Heavy JPEG Compressed (Q=50)": degrade_compressed,
        "Phone-Photo (Tilt + Noise + JPEG)": degrade_phone_photo,
    }

    results: Dict[str, dict] = {}
    lines: List[str] = [
        "# Day 37: Per-Condition Tamper Evaluation (`test.csv`)",
        "",
        "| Capture Condition | Samples | Image AUROC | Pixel F1 | Pixel IoU |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for cond_name, transform_fn in conditions.items():
        rng = random.Random(42)
        y_true, y_score = [], []
        tp, fp, fn = 0.0, 0.0, 0.0

        with torch.no_grad():
            for row in rows:
                bgr = cv2.imread(row["image_path"])
                mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
                if transform_fn is not None:
                    bgr = transform_fn(bgr, rng)

                rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256)), cv2.COLOR_BGR2RGB)
                norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
                tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(device)

                logits = model(tensor)
                score = float(model.logits_to_image_score(logits).item())
                label = int(row["label"])
                y_true.append(label)
                y_score.append(score)

                if label == 1:
                    pred = (torch.sigmoid(logits).squeeze().cpu().numpy() > thresh).astype(np.float32)
                    gt = (cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)
                    tp += float((pred * gt).sum())
                    fp += float((pred * (1.0 - gt)).sum())
                    fn += float(((1.0 - pred) * gt).sum())

        eps = 1e-6
        auroc = compute_auroc(y_true, y_score)
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
        iou = tp / (tp + fp + fn + eps)
        results[cond_name] = {"auroc": round(auroc, 4), "f1": round(f1, 4), "iou": round(iou, 4)}
        lines.append(f"| {cond_name} | {len(rows)} | `{auroc:.4f}` | `{f1:.4f}` | `{iou:.4f}` |")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("Per-Condition Results:", results)
    return results


if __name__ == "__main__":
    evaluate_per_condition()