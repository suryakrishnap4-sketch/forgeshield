import csv
from pathlib import Path
from typing import List

import cv2
import numpy as np

from src.claims_db import insert_claim
from src.duplicate_detector import detect_duplicate_claim
from src.duplicate_embedding import _make_rephoto_variant
from src.duplicate_hashes import compute_phash, compute_sha256
from src.vendor_embedder import embed
from src.vendor_grouping import infer_vendor_from_row


def evaluate_duplicate_tiers(
    test_csv: Path = Path("data/synthetic/splits/test.csv"),
    report_md: Path = Path("docs/duplicate_eval.md"),
    max_receipts: int = 25,
) -> List[dict]:
    with open(test_csv, "r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["label"]) == 0][:max_receipts]

    temp_db = Path("data/eval_claims_temp.db")
    if temp_db.exists():
        temp_db.unlink()

    base_records = []
    for idx, r in enumerate(rows):
        bgr = cv2.imread(r["image_path"])
        vendor = infer_vendor_from_row(r)
        fields = {
            "vendor": vendor,
            "date": f"2026-12-{(idx % 28) + 1:02d}",
            "time": "10:00",
            "receipt_no": f"RCPT-{1000 + idx}",
            "items": [f"ITEM_{idx}_A", f"ITEM_{idx}_B"],
            "total": round(120.0 + idx * 15.5, 2),
        }
        emb = embed(bgr)
        insert_claim(
            claim_id=f"CLM-{idx:03d}",
            sha256=compute_sha256(r["image_path"]),
            phash=compute_phash(r["image_path"]),
            fields=fields,
            embedding=emb,
            db_path=temp_db,
        )
        base_records.append((r["image_path"], bgr, fields, emb))

    eval_cases = []
    for idx, (path, bgr, fields, emb) in enumerate(base_records):
        # 1. Exact file clone -> caught by Tier 1 (SHA-256)
        eval_cases.append(("exact_clone", 1, path, fields, emb))
        # 2. Mobile re-capture (JPEG Q=65 + crop) -> caught by Tier 2 (pHash + DINOv2)
        var_bgr = _make_rephoto_variant(bgr)
        eval_cases.append(("rephoto_variant", 1, var_bgr, fields, None))
        # 3. Altered-total duplicate (visually re-rendered / inverted layout, same vendor/date/items, altered total) -> Tier 3
        altered_fields = {**fields, "receipt_no": "", "time": "", "total": fields["total"] + 500.0}
        alt_bgr = 255 - np.rot90(bgr)
        eval_cases.append(("altered_total", 1, alt_bgr, altered_fields, None))
        # 4. Legitimate repeat purchase (same vendor/date, new receipt_no & evening timestamp) -> Allowed (Negative)
        repeat_fields = {
            **fields,
            "time": "19:30",
            "receipt_no": f"RCPT-{9000 + idx}",
            "items": ["DINNER_COMBO"],
            "total": 410.0,
        }
        eval_cases.append(("legit_repeat", 0, var_bgr, repeat_fields, None))

    tier_counts = {
        "Tier 1 (SHA-256 Exact)": {"tp": 0, "fp": 0, "target_pos": len(base_records)},
        "Tier 2 (pHash + DINOv2 Near-Dup)": {"tp": 0, "fp": 0, "target_pos": len(base_records)},
        "Tier 3 (Changed-Detail Total)": {"tp": 0, "fp": 0, "target_pos": len(base_records)},
        "All Tiers Combined (End-to-End)": {"tp": 0, "fp": 0, "target_pos": 3 * len(base_records)},
    }

    for scenario, y_true, img_in, q_fields, q_emb in eval_cases:
        res = detect_duplicate_claim(img_in, q_fields, db_path=temp_db, precomputed_embedding=q_emb)
        pred = 1 if res["is_duplicate"] else 0
        tier = res["tier"] or ""

        if y_true == 1 and pred == 1:
            tier_counts["All Tiers Combined (End-to-End)"]["tp"] += 1
            if scenario == "exact_clone" and tier == "tier1_exact_sha256":
                tier_counts["Tier 1 (SHA-256 Exact)"]["tp"] += 1
            elif scenario == "rephoto_variant" and tier.startswith("tier2_"):
                tier_counts["Tier 2 (pHash + DINOv2 Near-Dup)"]["tp"] += 1
            elif scenario == "altered_total" and tier == "tier3_changed_detail":
                tier_counts["Tier 3 (Changed-Detail Total)"]["tp"] += 1
        elif y_true == 0 and pred == 1:
            tier_counts["All Tiers Combined (End-to-End)"]["fp"] += 1
            if tier == "tier1_exact_sha256":
                tier_counts["Tier 1 (SHA-256 Exact)"]["fp"] += 1
            elif tier.startswith("tier2_"):
                tier_counts["Tier 2 (pHash + DINOv2 Near-Dup)"]["fp"] += 1
            elif tier == "tier3_changed_detail":
                tier_counts["Tier 3 (Changed-Detail Total)"]["fp"] += 1

    try:
        temp_db.unlink(missing_ok=True)
    except PermissionError:
        pass

    summary_rows = []
    for name, stats in tier_counts.items():
        tp, fp, pos = stats["tp"], stats["fp"], max(1, stats["target_pos"])
        precision = tp / max(1, tp + fp)
        recall = tp / pos
        summary_rows.append({
            "tier": name,
            "precision": f"{precision:.1%}",
            "recall": f"{recall:.1%}",
            "tp": tp,
            "fp": fp,
        })

    md_lines = [
        "# Day 52: Duplicate & Near-Duplicate Detection Benchmark (`v0.6`)",
        "",
        "Evaluated across exact file clones, mobile re-captures (`JPEG Q=65` + crop), tampered-total re-submissions, and legitimate repeat purchases:",
        "",
        "| Detection Tier | Fixed Precision | Recall | True Positives | False Alarms (Repeat Purchases) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        md_lines.append(f"| {r['tier']} | **{r['precision']}** | **{r['recall']}** | {r['tp']} | {r['fp']} |")

    report_md.write_text("\n".join(md_lines), encoding="utf-8")
    print("Duplicate Tier Benchmark:")
    for r in summary_rows:
        print(" ", r)
    return summary_rows


if __name__ == "__main__":
    evaluate_duplicate_tiers()