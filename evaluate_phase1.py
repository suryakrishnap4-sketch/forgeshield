import csv
import re
import sys
from pathlib import Path

import pytesseract
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from extract_date import extract_date_from_receipt
from extract_total import extract_total_from_receipt

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def normalize_date(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"[-.]", "/", value.strip())


def parse_amount(value: str | float | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        cleaned = re.sub(r"[^\d.]", "", str(value))
        return float(cleaned) if cleaned else None
    except ValueError:
        return None


def extract_vendor_baseline(image_path: Path) -> str:
    """Simple Phase 1 baseline: join the top 3 non-empty OCR lines."""
    text = pytesseract.image_to_string(Image.open(image_path).convert("RGB"))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " ".join(lines[:3])


def evaluate(labels_path: Path = Path("eval/labels.csv")) -> dict:
    with labels_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    total_rows = len(rows)
    correct = {"vendor": 0, "date": 0, "total": 0}

    print(f"Evaluating Phase 1 extraction on {total_rows} receipts...\n")
    print(f"{'File':<38} | {'Vendor':<6} | {'Date':<6} | {'Total':<6}")
    print("-" * 66)

    for row in rows:
        img_path = Path(row["file"])

        # 1. Vendor check (case-insensitive substring match against top 3 OCR lines)
        pred_vendor_header = extract_vendor_baseline(img_path)
        vendor_match = row["vendor"].strip().upper() in pred_vendor_header.upper()

        # 2. Date check (normalized separator match)
        pred_date = extract_date_from_receipt(img_path)
        date_match = normalize_date(pred_date) == normalize_date(row["date"])

        # 3. Total check (numeric match within 0.01 tolerance)
        pred_total = parse_amount(extract_total_from_receipt(img_path))
        true_total = parse_amount(row["total"])
        total_match = (
            pred_total is not None
            and true_total is not None
            and abs(pred_total - true_total) < 0.01
        )

        if vendor_match:
            correct["vendor"] += 1
        if date_match:
            correct["date"] += 1
        if total_match:
            correct["total"] += 1

        print(
            f"{row['file']:<38} | "
            f"{'PASS' if vendor_match else 'FAIL':<6} | "
            f"{'PASS' if date_match else 'FAIL':<6} | "
            f"{'PASS' if total_match else 'FAIL':<6}"
        )

    print("\n=== Phase 1 Evaluation Summary ===")
    metrics = {}
    for field in ("vendor", "date", "total"):
        pct = (correct[field] / total_rows * 100.0) if total_rows else 0.0
        metrics[field] = (correct[field], total_rows, pct)
        print(f"{field.capitalize():<8}: {correct[field]}/{total_rows} ({pct:.1f}%)")

    return metrics


if __name__ == "__main__":
    evaluate()