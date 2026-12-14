import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from src.claims_db import DEFAULT_DB_PATH, fetch_all_claims
from src.duplicate_embedding import DEFAULT_CUTOFFS_PATH, check_embedding_duplicate
from src.duplicate_hashes import check_hash_duplicates, compute_phash, compute_sha256
from src.duplicate_tier3 import check_changed_detail_duplicate
from src.vendor_embedder import embed


def _parse_time_minutes(time_str: Optional[str]) -> Optional[int]:
    if not time_str:
        return None
    clean = str(time_str).strip()
    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p"):
        try:
            dt = datetime.strptime(clean, fmt)
            return dt.hour * 60 + dt.minute
        except ValueError:
            continue
    return None


def is_legitimate_repeat_purchase(query_fields: Dict[str, Any], matched_fields: Dict[str, Any]) -> Optional[str]:
    """Return a plain-language reason if two visually similar receipts are distinct legitimate purchases."""
    q_rno = str(query_fields.get("receipt_no") or "").strip().upper()
    m_rno = str(matched_fields.get("receipt_no") or "").strip().upper()
    if q_rno and m_rno and q_rno != m_rno:
        return f"Distinct receipt/invoice numbers ({q_rno} vs. {m_rno}) indicate a separate legitimate purchase."

    q_date = str(query_fields.get("date") or "").strip()
    m_date = str(matched_fields.get("date") or "").strip()
    if q_date and m_date and q_date != m_date:
        return f"Different transaction dates ({q_date} vs. {m_date}) indicate a repeat visit to the same merchant."

    q_min = _parse_time_minutes(query_fields.get("time"))
    m_min = _parse_time_minutes(matched_fields.get("time"))
    if q_min is not None and m_min is not None and abs(q_min - m_min) >= 15:
        return (
            f"Different transaction timestamps ({query_fields.get('time')} vs. {matched_fields.get('time')}) "
            "indicate two separate purchases on the same day."
        )
    return None


def format_duplicate_explanation(result: dict) -> str:
    """Write a plain-language audit explanation for any duplicate or repeat-purchase decision."""
    if not result.get("is_duplicate"):
        if result.get("repeat_purchase_note"):
            return f"Allowed (Legitimate Repeat Purchase): {result['repeat_purchase_note']}"
        return "Allowed: No exact, visual, or changed-detail duplicate found in prior claims."

    tier = result["tier"]
    cid = result["matched_claim_id"]
    if tier == "tier1_exact_sha256":
        return f"Flagged (Tier 1 Exact Duplicate): Identical file bytes (SHA-256) already submitted under claim {cid}."
    if tier == "tier2_perceptual_hash":
        return (
            f"Flagged (Tier 2 Visual Duplicate): Receipt image matches prior claim {cid} "
            f"(perceptual hash distance = {result['phash_distance']})."
        )
    if tier == "tier2_embedding_similarity":
        return (
            f"Flagged (Tier 2 Near-Duplicate): Layout and visual embedding closely match prior claim {cid} "
            f"(DINOv2 cosine similarity = {result['embedding_similarity']:.4f})."
        )
    if tier == "tier3_changed_detail":
        return (
            f"Flagged (Tier 3 Altered-Amount Duplicate): Matches vendor, date, and line items of claim {cid}, "
            f"but the total changed from {result['original_total']:.2f} to {result['submitted_total']:.2f}."
        )
    return f"Flagged: Duplicate of claim {cid}."


def detect_duplicate_claim(
    image: Union[str, Path, np.ndarray],
    fields: Dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
    cutoffs_path: Path = DEFAULT_CUTOFFS_PATH,
    precomputed_embedding: Optional[np.ndarray] = None,
) -> dict:
    """Run Tiers 1 -> 2 -> 3 duplicate checks with repeat-purchase protection and plain-language explanation."""
    existing = fetch_all_claims(db_path)
    cutoffs = (
        json.loads(cutoffs_path.read_text(encoding="utf-8"))
        if cutoffs_path.exists()
        else {"phash_cutoff": 10, "embedding_sim_cutoff": 0.92}
    )

    sha = compute_sha256(image)
    ph = compute_phash(image)

    hit = check_hash_duplicates(sha, ph, existing, phash_cutoff=int(cutoffs["phash_cutoff"]))

    emb = precomputed_embedding if precomputed_embedding is not None else embed(image)
    if hit is None:
        hit = check_embedding_duplicate(emb, existing, sim_cutoff=float(cutoffs["embedding_sim_cutoff"]))

    repeat_note = None
    if hit is not None and hit["tier"].startswith("tier2_"):
        repeat_note = is_legitimate_repeat_purchase(fields, hit["matched_claim"].get("fields", {}))
        if repeat_note is not None:
            hit = None

    if hit is None:
        hit = check_changed_detail_duplicate(fields, existing)

    if hit is None:
        out = {
            "is_duplicate": False,
            "tier": None,
            "matched_claim_id": None,
            "sha256": sha,
            "phash": ph,
            "repeat_purchase_note": repeat_note,
        }
    else:
        matched_claim = hit.pop("matched_claim", None)
        out = {
            **hit,
            "sha256": sha,
            "phash": ph,
            "matched_submitted_at": matched_claim["submitted_at"] if matched_claim else None,
        }

    out["explanation"] = format_duplicate_explanation(out)
    return out