import re
from pathlib import Path
from PIL import Image
import pytesseract
from pytesseract import Output

# Point pytesseract to Tesseract on Windows
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

MONEY_PATTERN = re.compile(r"^\$?\d+(?:,\d{3})*(?:\.\d{2})$")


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

    # Look for any word containing "TOTAL" (case-insensitive)
    total_matches = []
    for w in words:
        clean_word = re.sub(r"[^A-Za-z]", "", w["text"]).upper()
        if clean_word == "TOTAL":
            # Find amounts on the same horizontal row to the right of TOTAL
            row_tolerance = max(15, w["height"])
            amounts_on_row = []
            for candidate in words:
                if candidate["left"] <= w["left"]:
                    continue
                if abs(candidate["top"] - w["top"]) <= row_tolerance:
                    cleaned_num = candidate["text"].replace("RM", "").strip()
                    if MONEY_PATTERN.match(cleaned_num):
                        amounts_on_row.append((candidate["left"], cleaned_num))

            if amounts_on_row:
                # Pick the rightmost amount on that TOTAL row
                amounts_on_row.sort(key=lambda item: item[0])
                total_matches.append(amounts_on_row[-1][1])

    # Return the final total found on the receipt (usually the bottom-most TOTAL line)
    return total_matches[-1] if total_matches else None


if __name__ == "__main__":
    sroie_images = sorted(Path("data/sroie").glob("*.jpg"))[:5]
    if not sroie_images:
        raise FileNotFoundError("No .jpg receipts found inside data/sroie/!")

    print("Extracting TOTAL from first 5 SROIE receipts:")
    print("-" * 45)
    for receipt in sroie_images:
        total = extract_total_from_receipt(receipt)
        print(f"{receipt.name} -> Extracted Total: {total}")