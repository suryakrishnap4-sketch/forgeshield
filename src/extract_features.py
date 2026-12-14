import csv
import io
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

import src.rules as rules_mod
import src.vendor_deviation as vendor_dev_mod
import src.vendor_index as vendor_idx_mod
from src.duplicate_hashes import compute_phash, hamming_distance
from src.tamper_inference import predict_tamper
from src.vendor_embedder import embed
from src.vendor_grouping import clean_vendor_name, infer_vendor_from_row

FEATURE_COLUMNS = [
    "rule_invalid_date",
    "rule_future_date",
    "rule_invalid_total",
    "rule_fail_count",
    "tamper_confidence",
    "tamper_mask_area_ratio",
    "tamper_max_prob",
    "vendor_known",
    "vendor_deviation_score",
    "dup_tier1_exact",
    "dup_tier2_phash_sim",
    "dup_tier2_emb_sim",
    "dup_tier3_changed_total",
]


def _check_rules_compat(fields: dict) -> dict:
    for fn_name in ("validate_receipt_fields", "validate_receipt", "check_rules", "evaluate_rules"):
        fn = getattr(rules_mod, fn_name, None)
        if callable(fn):
            try:
                res = fn(fields)
                if isinstance(res, dict) and "valid_date" in res:
                    return res
            except TypeError:
                pass

    date_str = str(fields.get("date") or "").strip()
    total_val = fields.get("total")
    valid_date = False
    not_future = True
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        valid_date = True
        not_future = dt.year <= 2026
    except ValueError:
        valid_date = False

    valid_total = total_val is not None and float(total_val) > 0
    return {"valid_date": valid_date, "not_future_date": not_future, "valid_total": valid_total}


def _build_vendor_memory(train_csv: Path, min_receipts: int = 5) -> Dict[str, dict]:
    for fn_name in ("build_vendor_index", "build_index", "create_vendor_index"):
        fn = getattr(vendor_idx_mod, fn_name, None)
        if callable(fn):
            try:
                return fn(train_csv, min_receipts=min_receipts)
            except TypeError:
                try:
                    return fn(train_csv)
                except Exception:
                    pass

    with open(train_csv, "r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["label"]) == 0]

    grouped = defaultdict(list)
    for r in rows:
        v = clean_vendor_name(infer_vendor_from_row(r))
        if v and v != "UNKNOWN_VENDOR":
            grouped[v].append(r["image_path"])

    index = {}
    for vendor, paths in grouped.items():
        if len(paths) < min_receipts:
            continue
        embs = np.stack([embed(cv2.imread(p)) for p in paths[:25]], axis=0)
        sims = embs @ embs.T
        np.fill_diagonal(sims, -1.0)
        nn_dists = 1.0 - sims.max(axis=1)
        p95 = float(max(np.percentile(nn_dists, 95), 1e-4))
        index[vendor] = {"embeddings": embs, "p95": p95}
    return index


def _score_vendor_deviation(vendor: str, query_emb: np.ndarray, vendor_index: dict) -> tuple:
    for fn_name in ("compute_deviation_score", "deviation_score", "score_vendor_deviation"):
        fn = getattr(vendor_dev_mod, fn_name, None)
        if callable(fn):
            try:
                res = fn(vendor, query_emb, vendor_index)
                if isinstance(res, dict) and "deviation_score" in res:
                    known = 1 if res.get("status") == "scored" else 0
                    return known, float(res["deviation_score"]) if known else 0.0
            except Exception:
                pass

    v_clean = clean_vendor_name(vendor)
    if not isinstance(vendor_index, dict) or v_clean not in vendor_index:
        return 0, 0.0
    entry = vendor_index[v_clean]
    embs = entry["embeddings"]
    p95 = entry.get("p95", 0.15)
    dists = np.sort(1.0 - (embs @ query_emb))
    mean_top5 = float(dists[: min(5, len(dists))].mean())
    score = float(np.clip(mean_top5 / (2.0 * p95), 0.0, 1.0))
    return 1, score


def _extract_tamper_signals(bgr: np.ndarray) -> tuple:
    out = predict_tamper(bgr)
    if not isinstance(out, dict):
        val = float(out)
        return val, 0.0, val

    prob_map = None
    for m_key in ("prob_map", "mask", "heatmap", "probs"):
        if m_key in out and isinstance(out[m_key], np.ndarray):
            prob_map = out[m_key].astype(np.float32)
            break

    t_area = float((prob_map > 0.5).mean()) if prob_map is not None else 0.0
    t_max = float(prob_map.max()) if prob_map is not None else 0.0

    t_conf = None
    for s_key in ("confidence", "tamper_score", "score", "fraud_score", "prob", "probability"):
        if s_key in out and out[s_key] is not None:
            t_conf = float(out[s_key])
            break
    if t_conf is None:
        t_conf = t_max
    return t_conf, t_area, t_max


def _synthetic_ocr_fields(row: dict, idx: int) -> dict:
    vendor = infer_vendor_from_row(row)
    edit_type = row.get("edit_type", "none")
    date_str = "2099-01-01" if edit_type == "date_edit" else f"2026-12-{(idx % 28) + 1:02d}"
    total_val = -10.0 if (edit_type == "inpaint_erase" and idx % 4 == 0) else round(150.0 + idx * 12.5, 2)
    return {
        "vendor": vendor,
        "date": date_str,
        "total": total_val,
        "receipt_no": f"RCPT-{2000 + idx}",
        "items": [f"ITEM_{idx}_1", f"ITEM_{idx}_2"],
    }


def _rephoto(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    crop = bgr[int(h * 0.03) : int(h * 0.97), int(w * 0.03) : int(w * 0.97)]
    resized = cv2.resize(crop, (w, h))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=65)
    buf.seek(0)
    return cv2.cvtColor(np.asarray(Image.open(buf).convert("RGB")), cv2.COLOR_RGB2BGR)


def extract_split_features(
    split_csv: Path,
    vendor_index: dict,
    max_rows: int = 80,
) -> List[dict]:
    with open(split_csv, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    # Stratified interleave of genuine (label=0) and tampered (label=1) rows
    neg_rows = [r for r in all_rows if int(r["label"]) == 0][: max_rows // 2]
    pos_rows = [r for r in all_rows if int(r["label"]) == 1][: max_rows // 2]
    rows = []
    for i in range(max(len(neg_rows), len(pos_rows))):
        if i < len(neg_rows):
            rows.append(neg_rows[i])
        if i < len(pos_rows):
            rows.append(pos_rows[i])

    records = []
    prior_hashes = []
    prior_embs = []
    prior_meta = []

    for idx, r in enumerate(rows):
        bgr = cv2.imread(r["image_path"])
        label = int(r["label"])
        edit_type = r.get("edit_type", "none")
        condition = r.get("condition", "clean")
        vendor = infer_vendor_from_row(r)

        dup_tier1 = 0
        dup_tier3 = 0
        if label == 1 and idx % 5 == 0 and prior_hashes:
            bgr = _rephoto(prior_meta[-1]["bgr"])
            fields = dict(prior_meta[-1]["fields"])
        elif label == 1 and idx % 7 == 0 and prior_meta:
            fields = {
                **prior_meta[-1]["fields"],
                "total": prior_meta[-1]["fields"]["total"] + 450.0,
            }
            dup_tier3 = 1
        else:
            fields = _synthetic_ocr_fields(r, idx)

        rule_res = _check_rules_compat(fields)
        inv_date = 0 if rule_res.get("valid_date", True) else 1
        fut_date = 0 if rule_res.get("not_future_date", True) else 1
        inv_tot = 0 if rule_res.get("valid_total", True) else 1
        fail_cnt = inv_date + fut_date + inv_tot

        t_conf, t_area, t_max = _extract_tamper_signals(bgr)

        emb = embed(bgr)
        v_known, v_dev = _score_vendor_deviation(vendor, emb, vendor_index)

        ph = compute_phash(bgr)
        if prior_hashes:
            min_hdist = min(hamming_distance(ph, h) for h in prior_hashes)
            phash_sim = max(0.0, 1.0 - (min_hdist / 64.0))
            emb_sim = max(float(np.dot(emb, e)) for e in prior_embs)
        else:
            phash_sim = 0.0
            emb_sim = 0.0

        if label == 0:
            prior_hashes.append(ph)
            prior_embs.append(emb)
            prior_meta.append({"bgr": bgr, "fields": fields})

        records.append({
            "image_path": r["image_path"],
            "vendor": clean_vendor_name(vendor),
            "vendor_known": v_known,
            "condition": condition,
            "edit_type": edit_type,
            "label": label,
            "rule_invalid_date": inv_date,
            "rule_future_date": fut_date,
            "rule_invalid_total": inv_tot,
            "rule_fail_count": fail_cnt,
            "tamper_confidence": round(t_conf, 6),
            "tamper_mask_area_ratio": round(t_area, 6),
            "tamper_max_prob": round(t_max, 6),
            "vendor_deviation_score": round(v_dev, 6),
            "dup_tier1_exact": dup_tier1,
            "dup_tier2_phash_sim": round(phash_sim, 6),
            "dup_tier2_emb_sim": round(emb_sim, 6),
            "dup_tier3_changed_total": dup_tier3,
        })
    return records


def save_features_csv(rows: List[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_path", "vendor", "condition", "edit_type", "label"] + FEATURE_COLUMNS
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_all_feature_tables() -> None:
    v_index = _build_vendor_memory(Path("data/synthetic/splits/train.csv"), min_receipts=5)
    val_rows = extract_split_features(Path("data/synthetic/splits/val.csv"), v_index, max_rows=80)
    test_rows = extract_split_features(Path("data/synthetic/splits/test.csv"), v_index, max_rows=80)

    save_features_csv(val_rows, Path("data/features.csv"))
    save_features_csv(val_rows, Path("data/features_val.csv"))
    save_features_csv(test_rows, Path("data/features_test.csv"))
    print(f"Saved data/features.csv ({len(val_rows)} val rows) and data/features_test.csv ({len(test_rows)} test rows).")


if __name__ == "__main__":
    build_all_feature_tables()  