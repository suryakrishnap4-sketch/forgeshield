from pathlib import Path

import cv2
import numpy as np

from src.claims_db import insert_claim
from src.duplicate_detector import detect_duplicate_claim
from src.duplicate_hashes import compute_phash, compute_sha256


def _make_receipt_img(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((240, 180, 3), 245, dtype=np.uint8)
    cv2.putText(img, "AP MART", (25, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.putText(img, "TOTAL 250.00", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
    noise = rng.integers(0, 8, size=img.shape, dtype=np.uint8)
    return np.clip(img - noise, 0, 255).astype(np.uint8)


def test_tier1_tier2_tier3_and_repeat_protection(tmp_path: Path):
    db = tmp_path / "test_claims.db"
    img = _make_receipt_img(10)
    emb = np.zeros(384, dtype=np.float32)
    emb[0] = 1.0

    base_fields = {
        "vendor": "AP Mart",
        "date": "2026-12-10",
        "time": "09:15",
        "receipt_no": "INV-1001",
        "items": ["Milk", "Bread"],
        "total": 250.0,
    }
    insert_claim(
        claim_id="CLM-1",
        sha256=compute_sha256(img),
        phash=compute_phash(img),
        fields=base_fields,
        embedding=emb,
        db_path=db,
    )

    # 1. Tier 1 exact byte duplicate
    res1 = detect_duplicate_claim(img, base_fields, db_path=db, precomputed_embedding=emb)
    assert res1["is_duplicate"] is True
    assert res1["tier"] == "tier1_exact_sha256"
    assert "Tier 1 Exact Duplicate" in res1["explanation"]

    # 2. Tier 2 perceptual duplicate (slightly darkened pixel copy, same receipt_no)
    dark_img = np.clip(img.astype(np.int16) - 6, 0, 255).astype(np.uint8)
    res2 = detect_duplicate_claim(dark_img, base_fields, db_path=db, precomputed_embedding=emb)
    assert res2["is_duplicate"] is True
    assert res2["tier"].startswith("tier2_")

    # 3. Repeat-purchase protection (same shop template, later timestamp + new receipt_no)
    evening_fields = {
        "vendor": "AP Mart",
        "date": "2026-12-10",
        "time": "18:40",
        "receipt_no": "INV-1099",
        "items": ["Coffee", "Sandwich"],
        "total": 310.0,
    }
    res_repeat = detect_duplicate_claim(dark_img, evening_fields, db_path=db, precomputed_embedding=emb)
    assert res_repeat["is_duplicate"] is False
    assert "Legitimate Repeat Purchase" in res_repeat["explanation"]

    # 4. Tier 3 changed-detail duplicate (distinct visual layout, same vendor/date/items, altered total)
    other_img = np.zeros((240, 180, 3), dtype=np.uint8)
    other_img[:, :90] = 255
    cv2.rectangle(other_img, (20, 40), (160, 200), (120, 120, 120), -1)
    other_emb = np.zeros(384, dtype=np.float32)
    other_emb[1] = 1.0
    tampered_fields = {
        "vendor": "AP Mart",
        "date": "2026-12-10",
        "items": ["Milk", "Bread"],
        "total": 850.0,
    }
    res3 = detect_duplicate_claim(other_img, tampered_fields, db_path=db, precomputed_embedding=other_emb)
    assert res3["is_duplicate"] is True
    assert res3["tier"] == "tier3_changed_detail"
    assert "850.00" in res3["explanation"]