from datetime import date, datetime
from pathlib import Path
from extract_date import extract_date_from_receipt
from extract_total import extract_total_from_receipt

SUPPORTED_DATE_FORMATS = (
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d/%m/%y",
    "%d-%m-%y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d-%b-%Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%b %d %Y",
)


def parse_receipt_date(date_str: str | None) -> date | None:
    """Try parsing a raw extracted date string into a Python date object."""
    if not date_str:
        return None
    cleaned = date_str.strip()
    for fmt in SUPPORTED_DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def check_valid_date(date_str: str | None) -> tuple[bool, str]:
    """Rule 1: Receipt must contain a valid calendar date."""
    if not date_str:
        return False, "No date extracted from receipt"
    parsed = parse_receipt_date(date_str)
    if parsed is None:
        return False, f"Unrecognized or invalid date: '{date_str}'"
    return True, f"Valid date ({parsed.isoformat()})"


def check_not_in_future(date_str: str | None, today: date | None = None) -> tuple[bool, str]:
    """Rule 2: Receipt date must not be in the future."""
    parsed = parse_receipt_date(date_str)
    if parsed is None:
        return False, "Cannot check future date without a valid date"
    reference_today = today or date.today()
    if parsed > reference_today:
        return False, f"Receipt date {parsed.isoformat()} is in the future (after {reference_today.isoformat()})"
    return True, f"Date {parsed.isoformat()} is not in the future"


def check_valid_total(total_str: str | None) -> tuple[bool, str]:
    """Rule 3: Receipt must have a valid positive numeric total."""
    if not total_str:
        return False, "No total amount extracted from receipt"
    try:
        numeric_value = float(str(total_str).replace(",", "").strip())
    except ValueError:
        return False, f"Total '{total_str}' is not a valid number"
    if numeric_value <= 0:
        return False, f"Total must be greater than zero (got {numeric_value:.2f})"
    return True, f"Valid total amount ({numeric_value:.2f})"


def evaluate_receipt(image_path: Path) -> list[tuple[str, bool, str]]:
    """Run all rule checks on a receipt image and return (rule_name, passed, reason)."""
    extracted_date = extract_date_from_receipt(image_path)
    extracted_total = extract_total_from_receipt(image_path)

    return [
        ("valid_date", *check_valid_date(extracted_date)),
        ("not_in_future", *check_not_in_future(extracted_date)),
        ("valid_total", *check_valid_total(extracted_total)),
    ]


if __name__ == "__main__":
    sample_paths = [
        Path("data/sroie/000.jpg"),
        Path("data/indian_receipts/ap_mart_01.jpg"),
        Path("data/indian_receipts/udupi_cafe_02.jpg"),
    ]
    for path in sample_paths:
        if not path.exists():
            continue
        print(f"\nChecking: {path}")
        print("-" * 55)
        for rule_name, passed, reason in evaluate_receipt(path):
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] {rule_name:15} -> {reason}")