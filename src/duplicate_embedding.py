import csv
import io
import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image

from src.duplicate_hashes import compute_phash, hamming_distance
from src.vendor_embedder import embed

DEFAULT_CUTOFFS_PATH = Path("data/duplicate_thresholds.json")


def check_embedding_duplicate(
    query_embedding: np.ndarray,
    existing_claims: List[dict],
    sim_cutoff: float = 0.92,
) -> Optional[dict]:
    """Tier 2b: Check cosine similarity against stored DINOv2 claim embeddings."""
    q = query_embedding / (float(np.linalg.norm(query_embedding)) + 1e-8)
    best_claim = None
    best_sim = -1.0

    for claim in existing_claims:
        emb = claim.get("embedding")
        if emb is None:
            continue
        c_vec = emb / (float(np.linalg.norm(emb)) + 1e-8)
        sim = float(np.dot(q, c_vec))
        if sim >= sim_cutoff and sim > best_sim:
            best_sim = sim
            best_claim = claim

    if best_claim is not None:
        return {
            "is_duplicate": True,
            "tier": "tier2_embedding_similarity",
            "matched_claim_id": best_claim["id"],
            "embedding_similarity": round(best_sim, 6),
            "matched_claim": best_claim,
        }
    return None


def _make_rephoto_variant(bgr: np.ndarray) -> np.ndarray:
    """Simulate a mobile re-submission (JPEG Q=65 + slight crop)."""
    h, w = bgr.shape[:2]
    crop = bgr[int(h * 0.03) : int(h * 0.97), int(w * 0.03) : int(w * 0.97)]
    resized = cv2.resize(crop, (w, h))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=65)
    buf.seek(0)
    recomp = np.asarray(Image.open(buf).convert("RGB"))
    return cv2.cvtColor(recomp, cv2.COLOR_RGB2BGR)


def tune_cutoffs_on_validation(
    val_csv: Path = Path("data/synthetic/splits/val.csv"),
    out_json: Path = DEFAULT_CUTOFFS_PATH,
    max_receipts: int = 30,
) -> dict:
    """Tune pHash and DINOv2 similarity cut-offs on validation genuine receipts vs. distinct receipts."""
    with open(val_csv, "r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["label"]) == 0][:max_receipts]

    orig_hashes, var_hashes = [], []
    orig_embs, var_embs = [], []

    for r in rows:
        bgr = cv2.imread(r["image_path"])
        var_bgr = _make_rephoto_variant(bgr)
        orig_hashes.append(compute_phash(bgr))
        var_hashes.append(compute_phash(var_bgr))
        orig_embs.append(embed(bgr))
        var_embs.append(embed(var_bgr))

    pos_phash_dists = [hamming_distance(a, b) for a, b in zip(orig_hashes, var_hashes)]
    neg_phash_dists = [
        hamming_distance(orig_hashes[i], orig_hashes[j])
        for i in range(len(orig_hashes))
        for j in range(i + 1, len(orig_hashes))
    ]

    pos_sims = [float(np.dot(a, b)) for a, b in zip(orig_embs, var_embs)]
    neg_sims = [
        float(np.dot(orig_embs[i], orig_embs[j]))
        for i in range(len(orig_embs))
        for j in range(i + 1, len(orig_embs))
    ]

    best_phash_cut = 10
    for cand in range(4, 22):
        tp = sum(1 for d in pos_phash_dists if d <= cand)
        fp = sum(1 for d in neg_phash_dists if d <= cand)
        prec = tp / max(1, tp + fp)
        if prec >= 0.98 and tp > 0:
            best_phash_cut = cand

    best_sim_cut = 0.92
    for cand in np.linspace(0.99, 0.80, 39):
        tp = sum(1 for s in pos_sims if s >= cand)
        fp = sum(1 for s in neg_sims if s >= cand)
        prec = tp / max(1, tp + fp)
        if prec >= 0.98 and tp > 0:
            best_sim_cut = round(float(cand), 4)

    result = {
        "phash_cutoff": best_phash_cut,
        "embedding_sim_cutoff": best_sim_cut,
        "val_pairs_evaluated": len(rows),
        "pos_sim_p10": round(float(np.percentile(pos_sims, 10)), 4),
        "neg_sim_p99": round(float(np.percentile(neg_sims, 99)), 4),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Tuned Duplicate Cut-Offs:", result)
    return result


if __name__ == "__main__":
    tune_cutoffs_on_validation()