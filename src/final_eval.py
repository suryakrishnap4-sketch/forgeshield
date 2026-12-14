import csv
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.risk_scorer import MODEL_PATH


def run_final_evaluation(
    test_csv: Path = Path("data/features_test.csv"),
    model_path: Path = MODEL_PATH,
    out_md: Path = Path("docs/results.md"),
) -> dict:
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    cols = bundle["feature_columns"]
    clf = bundle["calibrated_model"]

    with open(test_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    X = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float32)
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    probs = clf.predict_proba(X)[:, 1]

    vendor_buckets = defaultdict(list)
    for i, r in enumerate(rows):
        bucket = (
            "Known Vendors (>= 5 templates)"
            if int(r["vendor_known"]) == 1
            else "Cold-Start / New Vendors (< 5 templates)"
        )
        vendor_buckets[bucket].append(i)

    cond_buckets = defaultdict(list)
    for i, r in enumerate(rows):
        cond_buckets[r.get("condition", "clean")].append(i)

    lines = [
        "# ForgeShield Final Evaluation Results (`v0.7`)",
        "",
        f"- **Overall Calibrated Test AUROC:** **{roc_auc_score(y, probs):.4f}**",
        f"- **Overall Test Brier Score:** **{brier_score_loss(y, probs):.4f}**",
        "",
        "## 1. Known Vendors vs. Cold-Start (New Vendors)",
        "| Vendor Regime | Samples | AUROC | Fraud Recall (@ 0.50) | False Positive Rate (@ 0.50) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for b_name, idxs in vendor_buckets.items():
        yb, pb = y[idxs], probs[idxs]
        auroc_str = f"{roc_auc_score(yb, pb):.4f}" if len(set(yb)) > 1 else "N/A"
        pos = yb == 1
        neg = yb == 0
        rec = float((pb[pos] >= 0.5).mean()) if pos.any() else 0.0
        fpr = float((pb[neg] >= 0.5).mean()) if neg.any() else 0.0
        lines.append(f"| {b_name} | {len(idxs)} | **{auroc_str}** | {rec:.1%} | {fpr:.1%} |")

    lines.extend([
        "",
        "## 2. Performance Across Image Degradation Conditions",
        "| Image Condition | Samples | AUROC | Fraud Recall (@ 0.50) | False Positive Rate (@ 0.50) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])

    for c_name, idxs in sorted(cond_buckets.items()):
        yc, pc = y[idxs], probs[idxs]
        auroc_str = f"{roc_auc_score(yc, pc):.4f}" if len(set(yc)) > 1 else "N/A"
        pos = yc == 1
        neg = yc == 0
        rec = float((pc[pos] >= 0.5).mean()) if pos.any() else 0.0
        fpr = float((pc[neg] >= 0.5).mean()) if neg.any() else 0.0
        lines.append(f"| `{c_name}` | {len(idxs)} | **{auroc_str}** | {rec:.1%} | {fpr:.1%} |")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return {"overall_auroc": round(float(roc_auc_score(y, probs)), 4)}


if __name__ == "__main__":
    run_final_evaluation()