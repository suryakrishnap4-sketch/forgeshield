import csv
import random
from pathlib import Path
from typing import List

import cv2
import numpy as np

from src.tamper_generator import (
    apply_degradation,
    copy_move_edit,
    date_edit,
    digit_replace_edit,
    inpaint_edit,
    load_receipt_and_boxes,
)


def collect_source_receipts() -> List[Path]:
    exts = ("*.jpg", "*.jpeg", "*.png")
    files: List[Path] = []
    for folder in [Path("data/sroie/img"), Path("data/indian_receipts")]:
        if folder.exists():
            for ext in exts:
                files.extend(sorted(folder.glob(ext)))
    if not files:
        raise FileNotFoundError("No source receipts found in data/sroie/img or data/indian_receipts")
    return files


def generate_dataset(
    num_tampered: int = 500,
    num_clean: int = 500,
    out_root: Path = Path("data/synthetic"),
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    images_dir = out_root / "images"
    masks_dir = out_root / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    sources = collect_source_receipts()
    cached_sources = []
    for src_path in sources:
        bgr, boxes = load_receipt_and_boxes(src_path)
        cached_sources.append((src_path, bgr, boxes))
    print(f"Cached OCR boxes for {len(cached_sources)} source receipts.")

    edit_fns = [
        ("digit_replace", digit_replace_edit),
        ("copy_move", copy_move_edit),
        ("date_edit", date_edit),
        ("inpaint_erase", inpaint_edit),
    ]

    rows = []

    for idx in range(num_tampered):
        src_path, bgr, boxes = cached_sources[idx % len(cached_sources)]
        sample_seed = seed + idx * 17
        rng.shuffle(edit_fns)

        forged_bgr = None
        mask = None
        edit_type = "fallback_inpaint"
        for name, fn in edit_fns:
            try:
                forged_bgr, mask, _ = fn(bgr, boxes, seed=sample_seed)
                edit_type = name
                break
            except ValueError:
                continue

        if forged_bgr is None or mask is None:
            forged_bgr = bgr.copy()
            mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
            h, w = bgr.shape[:2]
            y0, y1, x0, x1 = h // 3, h // 3 + 24, w // 4, w // 4 + 60
            forged_bgr[y0:y1, x0:x1] = cv2.GaussianBlur(forged_bgr[y0:y1, x0:x1], (9, 9), 2.5)
            mask[y0:y1, x0:x1] = 255

        degraded_bgr, degraded_mask, deg_meta = apply_degradation(forged_bgr, mask, seed=sample_seed + 1)

        img_name = f"tampered_{idx:04d}.jpg"
        mask_name = f"tampered_{idx:04d}_mask.png"
        cv2.imwrite(str(images_dir / img_name), degraded_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), deg_meta["jpeg_quality"]])
        cv2.imwrite(str(masks_dir / mask_name), degraded_mask)

        rows.append({
            "sample_id": f"tampered_{idx:04d}",
            "source_receipt": src_path.stem,
            "label": 1,
            "edit_type": edit_type,
            "image_path": f"data/synthetic/images/{img_name}",
            "mask_path": f"data/synthetic/masks/{mask_name}",
            "jpeg_quality": deg_meta["jpeg_quality"],
        })

    for idx in range(num_clean):
        src_path, bgr, _ = cached_sources[idx % len(cached_sources)]
        sample_seed = seed + 50_000 + idx * 19
        zero_mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
        clean_bgr, clean_mask, deg_meta = apply_degradation(bgr, zero_mask, seed=sample_seed)

        img_name = f"clean_{idx:04d}.jpg"
        mask_name = f"clean_{idx:04d}_mask.png"
        cv2.imwrite(str(images_dir / img_name), clean_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), deg_meta["jpeg_quality"]])
        cv2.imwrite(str(masks_dir / mask_name), clean_mask)

        rows.append({
            "sample_id": f"clean_{idx:04d}",
            "source_receipt": src_path.stem,
            "label": 0,
            "edit_type": "clean",
            "image_path": f"data/synthetic/images/{img_name}",
            "mask_path": f"data/synthetic/masks/{mask_name}",
            "jpeg_quality": deg_meta["jpeg_quality"],
        })

    rng.shuffle(rows)
    labels_csv = out_root / "labels.csv"
    with open(labels_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "source_receipt", "label", "edit_type", "image_path", "mask_path", "jpeg_quality"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {num_tampered} tampered + {num_clean} clean images -> {labels_csv}")
    return labels_csv


if __name__ == "__main__":
    generate_dataset(num_tampered=500, num_clean=500)