import json
from pathlib import Path
from typing import Dict, Union

import numpy as np

from src.vendor_embedder import embed
from src.vendor_grouping import clean_vendor_name
from src.vendor_index import VendorVectorIndex, load_vendor_indices

MIN_VENDOR_RECEIPTS = 5


def calibrate_vendor_thresholds(
    manifest_path: Path = Path("data/vendor_memory/embeddings/manifest.json"),
    out_path: Path = Path("data/vendor_memory/vendor_thresholds.json"),
    k: int = 5,
) -> Dict[str, dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    calibration: Dict[str, dict] = {}

    for vendor, meta in manifest.items():
        vecs = np.load(meta["npy_path"]).astype(np.float32)
        n = vecs.shape[0]
        if n < MIN_VENDOR_RECEIPTS:
            calibration[vendor] = {
                "count": n,
                "eligible": False,
                "p50_distance": None,
                "p95_distance": None,
            }
            continue

        # Leave-one-out mean top-k neighbor distance among genuine receipts
        sim_mat = vecs @ vecs.T
        np.fill_diagonal(sim_mat, -2.0)
        k_eff = min(k, n - 1)
        loo_dists = []
        for i in range(n):
            top_sims = np.sort(sim_mat[i])[::-1][:k_eff]
            loo_dists.append(float(np.mean(1.0 - np.clip(top_sims, -1.0, 1.0))))

        p50 = float(np.percentile(loo_dists, 50))
        p95 = max(float(np.percentile(loo_dists, 95)), p50 + 1e-3)
        calibration[vendor] = {
            "count": n,
            "eligible": True,
            "p50_distance": round(p50, 6),
            "p95_distance": round(p95, 6),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    return calibration


def compute_deviation_score(
    vendor: str,
    image: Union[str, Path, np.ndarray],
    indices: Dict[str, VendorVectorIndex] | None = None,
    calibration: Dict[str, dict] | None = None,
    k: int = 5,
    min_receipts: int = MIN_VENDOR_RECEIPTS,
) -> dict:
    """Return calibrated [0, 1] layout deviation score, or insufficient_data if < 5 templates."""
    canonical = clean_vendor_name(vendor)
    if indices is None:
        indices = load_vendor_indices()
    if calibration is None:
        cal_path = Path("data/vendor_memory/vendor_thresholds.json")
        calibration = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else calibrate_vendor_thresholds()

    info = calibration.get(canonical)
    if info is None or info["count"] < min_receipts or canonical not in indices:
        return {
            "vendor": canonical,
            "status": "insufficient_data",
            "template_count": 0 if info is None else info["count"],
            "deviation_score": None,
            "is_layout_anomalous": False,
        }

    q_vec = embed(image)
    hits = indices[canonical].search(q_vec, k=k)
    mean_dist = float(np.mean([h["distance"] for h in hits]))

    # Map [0, 2 * p95_distance] -> [0.0, 1.0] so p95 sits at 0.50 anomaly threshold
    scale = max(2.0 * float(info["p95_distance"]), 1e-4)
    score = float(np.clip(mean_dist / scale, 0.0, 1.0))

    return {
        "vendor": canonical,
        "status": "ok",
        "template_count": info["count"],
        "mean_distance": round(mean_dist, 6),
        "p95_distance": info["p95_distance"],
        "deviation_score": round(score, 4),
        "is_layout_anomalous": bool(score > 0.50),
    }


if __name__ == "__main__":
    cal = calibrate_vendor_thresholds()
    print("Calibrated Vendor Thresholds:", json.dumps(cal, indent=2))