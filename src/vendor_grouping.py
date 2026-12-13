import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


CORP_SUFFIXES = (
    "PVT LTD",
    "PRIVATE LIMITED",
    "LIMITED",
    "LTD",
    "INC",
    "LLC",
    "SDN BHD",
    "ENTERPRISES",
    "STORES",
    "STORE",
)


def clean_vendor_name(raw_name: str) -> str:
    """Normalize noisy OCR vendor names into a canonical uppercase identifier."""
    if not raw_name:
        return "UNKNOWN_VENDOR"
    text = raw_name.upper().strip()
    # Remove branch/store numbers like #12, - 04, NO. 5
    text = re.sub(r"(#|NO\.?)\s*\d+", " ", text)
    text = re.sub(r"[^A-Z0-9\s&]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    for suffix in CORP_SUFFIXES:
        if text.endswith(" " + suffix):
            text = text[: -(len(suffix) + 1)].strip()

    return text if text else "UNKNOWN_VENDOR"


def infer_vendor_from_row(row: dict) -> str:
    if row.get("vendor"):
        return clean_vendor_name(row["vendor"])
    stem = Path(row["image_path"]).stem
    # e.g. genuine_ap_mart_001 -> ap_mart
    parts = stem.replace("genuine_", "").replace("tampered_", "").split("_")
    if parts and parts[-1].isdigit():
        parts = parts[:-1]
    return clean_vendor_name(" ".join(parts))


def build_vendor_groups(
    train_csv: Path = Path("data/synthetic/splits/train.csv"),
    min_receipts: int = 5,
    out_json: Path = Path("data/vendor_memory/vendor_groups.json"),
) -> dict:
    if not train_csv.exists():
        raise FileNotFoundError(f"Train split not found: {train_csv}")

    grouped: Dict[str, List[str]] = defaultdict(list)
    with open(train_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row.get("label", 0)) != 0:
                continue  # Only index genuine receipts
            vendor = infer_vendor_from_row(row)
            grouped[vendor].append(row["image_path"])

    summary = {}
    for vendor, paths in sorted(grouped.items(), key=lambda x: -len(x[1])):
        count = len(paths)
        summary[vendor] = {
            "count": count,
            "eligible": count >= min_receipts,
            "image_paths": sorted(paths),
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    eligible_cnt = sum(1 for v in summary.values() if v["eligible"])
    print(f"Grouped {sum(v['count'] for v in summary.values())} genuine receipts across {len(summary)} vendors ({eligible_cnt} eligible with >= {min_receipts} receipts).")
    return summary


if __name__ == "__main__":
    build_vendor_groups()