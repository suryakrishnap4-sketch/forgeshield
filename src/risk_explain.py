import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.risk_scorer import MODEL_PATH

REASON_LABELS = {
    "rule_invalid_date": "Invalid or unparseable receipt date",
    "rule_future_date": "Post-dated receipt timestamp in the future",
    "rule_invalid_total": "Missing or non-positive receipt total",
    "rule_fail_count": "Multiple OCR business-rule check failures",
    "tamper_confidence": "High U-Net pixel-level tamper confidence",
    "tamper_mask_area_ratio": "Suspicious edited region area detected on receipt",
    "tamper_max_prob": "Localized high-intensity pixel manipulation peak",
    "vendor_known": "Vendor template familiarity status",
    "vendor_deviation_score": "Layout deviates significantly from genuine vendor template",
    "dup_tier1_exact": "Exact SHA-256 byte duplicate of prior claim",
    "dup_tier2_phash_sim": "High perceptual hash similarity to prior claim",
    "dup_tier2_emb_sim": "High DINOv2 layout similarity to prior claim",
    "dup_tier3_changed_total": "Same vendor/date/items as prior claim with altered total",
}


def compute_feature_contributions(feature_dict: dict, model_path: Path = MODEL_PATH) -> Dict[str, float]:
    """Return signed SHAP feature contributions per receipt."""
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    cols = bundle["feature_columns"]
    raw_model = bundle["raw_model"]
    baseline = bundle["baseline_means"]
    x = np.array([[float(feature_dict.get(c, 0.0)) for c in cols]], dtype=np.float32)

    try:
        import shap
        explainer = shap.TreeExplainer(raw_model)
        sv = explainer.shap_values(x)
        if isinstance(sv, list):
            vals = sv[1][0]
        elif sv.ndim == 3:
            vals = sv[0, :, 1]
        else:
            vals = sv[0]
        return {col: round(float(val), 6) for col, val in zip(cols, vals)}
    except Exception:
        base_prob = float(raw_model.predict_proba(baseline.reshape(1, -1))[0, 1])
        contribs = {}
        for idx, col in enumerate(cols):
            x_pert = baseline.copy()
            x_pert[idx] = x[0, idx]
            p_with = float(raw_model.predict_proba(x_pert.reshape(1, -1))[0, 1])
            contribs[col] = round(p_with - base_prob, 6)
        return contribs


def top_reasons(feature_dict: dict, k: int = 3, model_path: Path = MODEL_PATH) -> List[dict]:
    """Return top-k positive fraud risk drivers sorted by SHAP contribution."""
    contribs = compute_feature_contributions(feature_dict, model_path=model_path)
    ranked = sorted(contribs.items(), key=lambda kv: kv[1], reverse=True)
    positives = [(col, val) for col, val in ranked if val > 0][:k]
    if not positives:
        positives = ranked[:k]

    return [
        {
            "feature": col,
            "contribution": round(val, 4),
            "value": round(float(feature_dict.get(col, 0.0)), 4),
            "reason": REASON_LABELS.get(col, col),
        }
        for col, val in positives
    ]