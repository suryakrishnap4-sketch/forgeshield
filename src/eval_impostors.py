import csv
import json
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from src.metrics_utils import compute_auroc
from src.vendor_deviation import (
    MIN_VENDOR_RECEIPTS,
    calibrate_vendor_thresholds,
    compute_deviation_score,
)
from src.vendor_grouping import infer_vendor_from_row
from src.vendor_index import load_vendor_indices


def synthesize_impostor_receipt(bgr: np.ndarray, mode: str, rng: random.Random) -> np.ndarray:
    """Create a layout-mismatched impostor receipt (wrong logo position, shifted columns, or font/aspect)."""
    h, w = bgr.shape[:2]
    out = bgr.copy()

    if mode == "logo_shift":
        # Move top header/logo band to bottom-right and blank original header
        band_h = max(30, h // 6)
        header = out[:band_h, : w // 2].copy()
        out[:band_h, : w // 2] = 245
        out[h - band_h :, w - (w // 2) :] = header
    elif mode == "layout_mirror":
        # Flip horizontal column layout + invert header bar contrast
        out = cv2.flip(out, 1)
        out[: h // 8, :] = 255 - out[: h // 8, :]
    else:
        # Wrong aspect/font spacing: squash vertically and add thick side borders
        squashed = cv2.resize(out, (int(w * 0.72), int(h * 0.85)))
        canvas = np.full_like(out, 248)
        y0 = (h - squashed.shape[0]) // 2
        x0 = (w - squashed.shape[1]) // 2
        canvas[y0 : y0 + squashed.shape[0], x0 : x0 + squashed.shape[1]] = squashed
        out = canvas

    return out


def plot_roc_curve(y_true: List[int], y_score: List[float], out_png: Path) -> List[Tuple[float, float, float]]:
    thresholds = np.linspace(0.0, 1.0, 21)
    points: List[Tuple[float, float, float]] = []
    pos = max(1, sum(y_true))
    neg = max(1, len(y_true) - pos)

    for t in thresholds:
        tp = sum(1 for yt, ys in zip(y_true, y_score) if yt == 1 and ys >= t)
        fp = sum(1 for yt, ys in zip(y_true, y_score) if yt == 0 and ys >= t)
        tpr = tp / pos
        fpr = fp / neg
        points.append((float(t), fpr, tpr))

    # Render clean 420x360 ROC chart with OpenCV (zero matplotlib DLL risk)
    w, h = 440, 380
    pad = 50
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (pad, pad), (w - pad, h - pad), (180, 180, 180), 1)
    cv2.line(canvas, (pad, h - pad), (w - pad, pad), (210, 210, 210), 1)

    pts_px = []
    for _, fpr, tpr in points:
        px = int(pad + fpr * (w - 2 * pad))
        py = int((h - pad) - tpr * (h - 2 * pad))
        pts_px.append((px, py))

    for i in range(len(pts_px) - 1):
        cv2.line(canvas, pts_px[i], pts_px[i + 1], (20, 90, 220), 2)
    for pt in pts_px:
        cv2.circle(canvas, pt, 3, (10, 50, 180), -1)

    cv2.putText(canvas, "Vendor Impostor Detection ROC", (75, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)
    cv2.putText(canvas, "False Alarm Rate (FPR)", (140, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1)
    cv2.putText(canvas, "TPR", (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)
    return points


def run_impostor_evaluation(
    test_csv: Path = Path("data/synthetic/splits/test.csv"),
    report_md: Path = Path("docs/vendor_impostor_eval.md"),
    roc_png: Path = Path("docs/vendor_impostor_roc.png"),
) -> dict:
    indices = load_vendor_indices()
    cal = calibrate_vendor_thresholds()
    rng = random.Random(42)

    with open(test_csv, "r", encoding="utf-8") as f:
        genuine_rows = [r for r in csv.DictReader(f) if int(r["label"]) == 0]

    y_true: List[int] = []
    y_score: List[float] = []
    cold_start_skipped = 0
    modes = ["logo_shift", "layout_mirror", "aspect_font_shift"]

    for idx_row, row in enumerate(genuine_rows):
        vendor = infer_vendor_from_row(row)
        bgr = cv2.imread(row["image_path"])

        # Genuine test receipt
        res_gen = compute_deviation_score(vendor, bgr, indices=indices, calibration=cal, min_receipts=MIN_VENDOR_RECEIPTS)
        if res_gen["status"] == "insufficient_data":
            cold_start_skipped += 1
            continue

        y_true.append(0)
        y_score.append(float(res_gen["deviation_score"]))

        # Paired impostor receipt claiming the same vendor
        impostor_bgr = synthesize_impostor_receipt(bgr, modes[idx_row % len(modes)], rng)
        res_imp = compute_deviation_score(vendor, impostor_bgr, indices=indices, calibration=cal, min_receipts=MIN_VENDOR_RECEIPTS)
        y_true.append(1)
        y_score.append(float(res_imp["deviation_score"]))

    auroc = compute_auroc(y_true, y_score)
    roc_points = plot_roc_curve(y_true, y_score, roc_png)

    # Operating point at default threshold = 0.50 (p95 boundary)
    tp = sum(1 for yt, ys in zip(y_true, y_score) if yt == 1 and ys > 0.50)
    fp = sum(1 for yt, ys in zip(y_true, y_score) if yt == 0 and ys > 0.50)
    pos = max(1, sum(y_true))
    neg = max(1, len(y_true) - pos)
    tpr_50 = tp / pos
    fpr_50 = fp / neg

    lines = [
        "# Day 45: Vendor Template Memory — Impostor Evaluation & Cold-Start Rule",
        "",
        f"- **Evaluated Pairs:** {pos} genuine vs. {pos} layout-impostor receipts",
        f"- **Cold-Start Rule (`< {MIN_VENDOR_RECEIPTS}` genuine receipts):** {cold_start_skipped} low-volume vendor receipts safely abstained (`status = insufficient_data`)",
        f"- **Impostor Detection AUROC:** `{auroc:.4f}`",
        f"- **At `p95` Operating Threshold (`deviation_score > 0.50`):** Detection Rate (TPR) = `{tpr_50:.2%}`, False Alarm Rate (FPR) = `{fpr_50:.2%}`",
        f"- **ROC Curve Artifact:** `docs/vendor_impostor_roc.png`",
        "",
        "| Threshold | False Alarm Rate (FPR) | Impostor Detection Rate (TPR) |",
        "| :---: | :---: | :---: |",
    ]
    for thresh, fpr, tpr in roc_points[::4]:
        lines.append(f"| `{thresh:.2f}` | `{fpr:.2%}` | `{tpr:.2%}` |")

    report_md.write_text("\n".join(lines), encoding="utf-8")
    summary = {"auroc": round(auroc, 4), "tpr_at_p95": round(tpr_50, 4), "fpr_at_p95": round(fpr_50, 4)}
    print("Impostor Evaluation:", summary)
    return summary


if __name__ == "__main__":
    run_impostor_evaluation()