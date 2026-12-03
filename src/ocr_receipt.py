from pathlib import Path
from PIL import Image
import pytesseract

# Tell pytesseract where Tesseract is installed on Windows
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Pick the first SROIE receipt image inside data/sroie/
sroie_images = sorted(Path("data/sroie").glob("*.jpg"))
if not sroie_images:
    raise FileNotFoundError("No .jpg receipts found inside data/sroie/!")

receipt_path = sroie_images[0]

# Run OCR on the receipt image
img = Image.open(receipt_path)
extracted_text = pytesseract.image_to_string(img)

# Save the extracted text to a .txt file inside data/
output_path = Path("data/ocr_sample_output.txt")
output_path.write_text(extracted_text, encoding="utf-8")

print(f"Processed receipt: {receipt_path}")
print(f"Saved text to: {output_path}")
print("-" * 40)
print(extracted_text)