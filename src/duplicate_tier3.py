from typing import Any, Dict, List, Optional

from src.vendor_grouping import clean_vendor_name


def _normalize_items(items: Any) -> tuple:
    if not items:
        return ()
    if isinstance(items, str):
        parts = [p.strip().upper() for p in items.split(",") if p.strip()]
        return tuple(sorted(parts))
    return tuple(sorted(str(x).strip().upper() for x in items if str(x).strip()))


def check_changed_detail_duplicate(
    fields: Dict[str, Any],
    existing_claims: List[dict],
    amount_tolerance: float = 0.01,
) -> Optional[dict]:
    """Tier 3: Detect same vendor + same date + same items but altered total amount."""
    q_vendor = clean_vendor_name(str(fields.get("vendor", "")))
    q_date = str(fields.get("date", "")).strip()
    q_items = _normalize_items(fields.get("items"))
    q_total = fields.get("total")

    if not q_vendor or q_vendor == "UNKNOWN_VENDOR" or not q_date or q_total is None:
        return None

    for claim in existing_claims:
        c_fields = claim.get("fields", {})
        c_vendor = clean_vendor_name(str(c_fields.get("vendor", "")))
        c_date = str(c_fields.get("date", "")).strip()
        c_items = _normalize_items(c_fields.get("items"))
        c_total = c_fields.get("total")

        if c_total is None:
            continue

        same_vendor = q_vendor == c_vendor
        same_date = q_date == c_date
        same_items = (q_items == c_items) if (q_items and c_items) else True
        different_total = abs(float(q_total) - float(c_total)) > amount_tolerance

        if same_vendor and same_date and same_items and different_total:
            return {
                "is_duplicate": True,
                "tier": "tier3_changed_detail",
                "matched_claim_id": claim["id"],
                "original_total": float(c_total),
                "submitted_total": float(q_total),
                "matched_claim": claim,
            }
    return None