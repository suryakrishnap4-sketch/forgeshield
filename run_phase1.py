import json
import sys
from pathlib import Path

# Allow importing from src/ when running from the repository root
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from extract_date import extract_date_from_receipt
from extract_total import extract_total_from_receipt
from rules import check_not_in_future, check_valid_date, check_valid_total


def analyze_receipt(image_path: Path) -> dict:
    """Extract receipt fields and run Phase 1 validation rules."""
    if not image_path.exists():
        raise FileNotFoundError(f"Receipt image not found: {image_path}")

    extracted_date = extract_date_from_receipt(image_path)
    extracted_total = extract_total_from_receipt(image_path)

    date_ok, date_reason = check_valid_date(extracted_date)
    future_ok, future_reason = check_not_in_future(extracted_date)
    total_ok, total_reason = check_valid_total(extracted_total)

    rules_summary = {
        "valid_date": {"passed": date_ok, "reason": date_reason},
        "not_in_future": {"passed": future_ok, "reason": future_reason},
        "valid_total": {"passed": total_ok, "reason": total_reason},
    }

    return {
        "file": str(image_path),
        "fields": {
            "date": extracted_date,
            "total": extracted_total,
        },
        "rules": rules_summary,
        "overall_passed": all(r["passed"] for r in rules_summary.values()),
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python run_phase1.py <path_to_receipt_image>", file=sys.stderr)
        sys.exit(1)

    receipt_path = Path(sys.argv[1])
    try:
        result = analyze_receipt(receipt_path)
    except FileNotFoundError as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        sys.exit(1)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()