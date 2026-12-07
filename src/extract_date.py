import re
from pathlib import Path
from PIL import Image
import pytesseract

# Point pytesseract to Tesseract on Windows
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Common receipt date patterns:
# 1. DD/MM/YYYY, DD-MM-YYYY, or DD.MM.YYYY (and 2-digit year variants like 25/12/18)
# 2. YYYY-MM-DD or YYYY/MM/DD (ISO format)
# 3. DD Mon YYYY (e.g., 04 Dec 2026 or 04-Dec-2026)
# 4. Mon DD, YYYY (e.g., Dec 04, 2026)
DATE_PATTERNS = [
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2})\b"),
    re.compile(r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[\s-](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,-]+\d{2,4}\b", re.IGNORECASE),
    re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b", re.IGNORECASE),
]


def extract_date_from_text(text: str) -> str | None:
    """Extract the first matching receipt date from raw OCR text."""
    for pattern in DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0).strip()
    return None


def extract_date_from_receipt(image_path: Path) -> str | None:
    """Run OCR on a receipt image and extract its date."""
    img = Image.open(image_path).convert("RGB")
    raw_text = pytesseract.image_to_string(img)
    return extract_date_from_text(raw_text)


if __name__ == "__main__":
    # Test on the first 3 SROIE receipts
    sroie_images = sorted(Path("data/sroie").glob("*.jpg"))[:3]
    if sroie_images:
        print("1. SROIE Benchmark Receipts:")
        print("-" * 50)
        for receipt in sroie_images:
            print(f"{receipt.name:38} -> Date: {extract_date_from_receipt(receipt)}")

    # Test on your Indian Rupee sample receipts if present
    indian_images = sorted(Path("data/indian_receipts").glob("*.jpg"))
    if indian_images:
        print("\n2. Indian Rupee Sample Receipts:")
        print("-" * 50)
        for receipt in indian_images:
            print(f"{str(receipt):38} -> Date: {extract_date_from_receipt(receipt)}")