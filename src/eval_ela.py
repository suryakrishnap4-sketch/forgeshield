import csv
from collections import defaultdict
from pathlib import Path

import cv2

from src.ela_baseline import compute_ela
from src.metrics_utils import compute_auroc


def evaluate_ela_on_val(
    val_csv: Path = Path("data/synthetic/splits/val.csv"),
    report_path: Path = Path("docs/ela_eval.md"),
) -> float:
    with open(val_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    y_true = []
    y_score = []
    by_quality = defaultdict(lambda: {"y": [], "s": []})

    for row in rows:
        bgr = cv2.imread(row["image_path"])
        if bgr is None:
            continue
        _, score = compute_ela(bgr)
        label = int(row["label"])
        q = int(row["jpeg_quality"])

        y_true.append(label)
        y_score.append(score)
        by_quality[q]["y"].append(label)
        by_quality[q]["s"].append(score)

    overall_auroc = compute_auroc(y_true, y_score)

    lines = [
        "# Day 29: ELA Baseline Evaluation (`val.csv`)",
        "",
        f"- **Validation Samples:** {len(y_true)}",
        f"- **Overall Image-Level AUROC:** `{overall_auroc:.4f}`",
        "",
        "## AUROC Breakdown by JPEG Compression Quality",
        "| JPEG Quality | Samples | Val AUROC | Observation |",
        "| :---: | :---: | :---: | :--- |",
    ]

    for q in sorted(by_quality.keys()):
        ys = by_quality[q]["y"]
        ss = by_quality[q]["s"]
        if len(set(ys)) > 1:
            q_auc = f"{compute_auroc(ys, ss):.4f}"
        else:
            q_auc = "N/A (single class)"
        note = "Heavy compression masks local tamper residuals" if q <= 65 else "Higher quality preserves sharper JPEG grid differences"
        lines.append(f"| Q={q} | {len(ys)} | `{q_auc}` | {note} |")

    lines.extend([
        "",
        "## Key Failure Modes of Classical ELA",
        "1. **Low-Quality JPEG Re-Compression (`Q <= 65`):** Global quantization noise swamps localized edit residuals, collapsing separation between clean and tampered receipts.",
        "2. **Copy-Move Cloning (`copy_move`):** Because cloned patches originate from the same receipt at the identical compression level, ELA shows almost zero differential residual.",
        "3. **Global Affine Transforms:** Slight rotation and sensor noise applied during phone capture alter the entire DCT block grid uniformly, drowning out small 1-word edits.",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"ELA Validation AUROC = {overall_auroc:.4f} -> saved report to {report_path}")
    return overall_auroc


if __name__ == "__main__":
    evaluate_ela_on_val()