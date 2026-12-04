import re
from pathlib import Path
from PIL import Image, ImageDraw
import pytesseract
from pytesseract import Output

# Point pytesseract to Tesseract on Windows
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Supports Indian Rupees (₹, Rs, Rs., INR) as well as $, RM, and Indian comma grouping (e.g., 1,25,000.00)
CURRENCY_PREFIX = re.compile(r"^(?:₹|Rs\.?|INR|RM|\$)\s*", re.IGNORECASE)
MONEY_PATTERN = re.compile(r"^(?:\d{1,3}(?:,\d{3})*|\d{1,2}(?:,\d{2})*,\d{3})(?:\.\d{1,2})?$")


def clean_amount(raw_token: str) -> str | None:
    """Strip currency symbols (₹, Rs., INR, RM, $) and validate the numeric amount."""
    cleaned = CURRENCY_PREFIX.sub("", raw_token.strip())
    cleaned = re.sub(r"/-$", "", cleaned)
    if MONEY_PATTERN.match(cleaned):
        return cleaned
    return None


def create_sample_receipts() -> list[Path]:
    """Generate crisp sample Indian Rupee and US Dollar receipt images inside data/ for testing."""
    samples = [
        (
            Path("data/indian_receipts/ap_mart_01.jpg"),
            [
                "SRI VENKATESWARA MART",
                "VIJAYAWADA, ANDHRA PRADESH",
                "DATE: 04/12/2026",
                "--------------------------------",
                "SONA MASOORI RICE    Rs. 1,450.00",
                "SUNFLOWER OIL 2L     Rs.   320.00",
                "GST 5%               Rs.    88.50",
                "--------------------------------",
                "TOTAL                Rs. 1,858.50",
            ],
        ),
        (
            Path("data/indian_receipts/udupi_cafe_02.jpg"),
            [
                "UDUPI TIFFIN CENTER",
                "GUNTUR, ANDHRA PRADESH",
                "DATE: 04/12/2026",
                "--------------------------------",
                "MASALA DOSA x2       INR 160.00",
                "FILTER COFFEE x2     INR  80.00",
                "--------------------------------",
                "TOTAL                INR 240.00",
            ],
        ),
        (
            Path("data/us_receipts/city_market_01.jpg"),
            [
                "CITY MARKET GROCERY",
                "AUSTIN, TX 78701",
                "DATE: 12/04/2026",
                "--------------------------------",
                "ORGANIC MILK           $4.99",
                "WHEAT BREAD            $3.50",
                "--------------------------------",
                "TOTAL                  $8.49",
            ],
        ),
    ]

    created_paths = []
    for path, lines in samples:
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (640, 480), "white")
        draw = ImageDraw.Draw(img)
        for idx, line in enumerate(lines):
            draw.text((30, 30 + idx * 45), line, fill="black", font_size=24)
        img.save(path)
        created_paths.append(path)

    return created_paths


def extract_total_from_receipt(image_path: Path) -> str | None:
    """Find the word TOTAL using OCR bounding boxes and return the amount next to it."""
    img = Image.open(image_path).convert("RGB")
    data = pytesseract.image_to_data(img, output_type=Output.DICT)

    words = []
    for i, raw_text in enumerate(data["text"]):
        text = raw_text.strip()
        if not text:
            continue
        words.append(
            {
                "text": text,
                "left": data["left"][i],
                "top": data["top"][i],
                "height": data["height"][i],
            }
        )

    total_matches = []
    for w in words:
        clean_word = re.sub(r"[^A-Za-z]", "", w["text"]).upper()
        if clean_word == "TOTAL":
            row_tolerance = max(15, w["height"])
            amounts_on_row = []
            for candidate in words:
                if candidate["left"] <= w["left"]:
                    continue
                if abs(candidate["top"] - w["top"]) <= row_tolerance:
                    amount = clean_amount(candidate["text"])
                    if amount:
                        amounts_on_row.append((candidate["left"], amount))

            if amounts_on_row:
                amounts_on_row.sort(key=lambda item: item[0])
                total_matches.append(amounts_on_row[-1][1])

    return total_matches[-1] if total_matches else None


if __name__ == "__main__":
    # 1. Test on the first 3 SROIE receipts (Malaysian RM)
    sroie_images = sorted(Path("data/sroie").glob("*.jpg"))[:3]
    if sroie_images:
        print("1. SROIE Benchmark Receipts (RM):")
        print("-" * 55)
        for receipt in sroie_images:
            print(f"{receipt.name:38} -> Extracted Total: {extract_total_from_receipt(receipt)}")

    # 2. Generate and test Indian Rupee (Rs. / INR) and US Dollar ($) receipts
    sample_receipts = create_sample_receipts()
    print("\n2. Indian Rupee & US Dollar Sample Receipts:")
    print("-" * 55)
    for receipt in sample_receipts:
        print(f"{str(receipt):38} -> Extracted Total: {extract_total_from_receipt(receipt)}")