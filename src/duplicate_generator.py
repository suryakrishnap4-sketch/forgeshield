import csv
import random
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from src.tamper_generator import digit_replace_edit, load_receipt_and_boxes


def generate_duplicate_variation(
    bgr: np.ndarray,
    variation_type: str,
    seed: int = 42,
) -> Tuple[np.ndarray, dict]:
    rng = random.Random(seed)
    h, w = bgr.shape[:2]

    if variation_type == "resize":
        scale = rng.uniform(0.75, 1.25)
        out = cv2.resize(bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        meta = {"variation": "resize", "scale": round(scale, 3)}
    elif variation_type == "jpeg":
        q = rng.choice([45, 60, 75])
        _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        meta = {"variation": "jpeg", "quality": q}
    elif variation_type == "crop":
        margin_x = max(2, int(w * rng.uniform(0.02, 0.05)))
        margin_y = max(2, int(h * rng.uniform(0.02, 0.05)))
        out = bgr[margin_y : h - margin_y, margin_x : w - margin_x].copy()
        meta = {"variation": "crop", "margin_px": [margin_x, margin_y]}
    elif variation_type == "rotate":
        angle = rng.uniform(-3.5, 3.5)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        meta = {"variation": "rotate", "angle": round(angle, 2)}
    elif variation_type == "border":
        pad = rng.randint(12, 28)
        bg_val = int(np.median(bgr))
        out = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(bg_val, bg_val, bg_val))
        meta = {"variation": "border", "pad_px": pad}
    else:
        raise ValueError(f"Unknown variation_type: {variation_type}")

    return out, meta


def generate_duplicate_dataset(
    vendor_labels_csv: Path = Path("data/vendor_receipts/labels.csv"),
    out_root: Path = Path("data/duplicates"),
    num_base_receipts: int = 40,
    seed: int = 2027,
) -> Path:
    if not vendor_labels_csv.exists():
        raise FileNotFoundError(f"Vendor labels not found: {vendor_labels_csv}")

    with open(vendor_labels_csv, "r", encoding="utf-8") as f:
        vendor_rows = list(csv.DictReader(f))

    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    variations = ["resize", "jpeg", "crop", "rotate", "border"]
    rows = []

    for idx, base_row in enumerate(vendor_rows[:num_base_receipts]):
        base_id = base_row["sample_id"]
        bgr, boxes = load_receipt_and_boxes(base_row["image_path"])

        for v_idx, var_type in enumerate(variations):
            var_seed = seed + idx * 31 + v_idx
            var_bgr, _ = generate_duplicate_variation(bgr, var_type, seed=var_seed)
            dup_id = f"{base_id}_dup_{var_type}"
            rel_path = f"data/duplicates/images/{dup_id}.jpg"
            cv2.imwrite(str(images_dir / f"{dup_id}.jpg"), var_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

            rows.append({
                "sample_id": dup_id,
                "original_id": base_id,
                "vendor_id": base_row["vendor_id"],
                "pair_type": "near_duplicate",
                "transform": var_type,
                "is_duplicate": 1,
                "total_altered": 0,
                "image_path": rel_path,
            })

        ct_seed = seed + idx * 31 + 99
        try:
            altered_bgr, _, edit_meta = digit_replace_edit(bgr, boxes, seed=ct_seed)
        except ValueError:
            altered_bgr, edit_meta = generate_duplicate_variation(bgr, "jpeg", seed=ct_seed)

        ct_id = f"{base_id}_changed_total"
        ct_rel = f"data/duplicates/images/{ct_id}.jpg"
        cv2.imwrite(str(images_dir / f"{ct_id}.jpg"), altered_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        rows.append({
            "sample_id": ct_id,
            "original_id": base_id,
            "vendor_id": base_row["vendor_id"],
            "pair_type": "changed_total_copy",
            "transform": edit_meta.get("edit_type", "digit_replace"),
            "is_duplicate": 1,
            "total_altered": 1,
            "image_path": ct_rel,
        })

    labels_csv = out_root / "labels.csv"
    with open(labels_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "original_id",
                "vendor_id",
                "pair_type",
                "transform",
                "is_duplicate",
                "total_altered",
                "image_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} duplicate & changed-total samples -> {labels_csv}")
    return labels_csv


if __name__ == "__main__":
    generate_duplicate_dataset()
    