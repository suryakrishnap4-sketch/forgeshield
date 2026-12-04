from pathlib import Path
from PIL import Image, ImageDraw
import pytesseract
from pytesseract import Output

# Point pytesseract to Tesseract on Windows
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Load the first SROIE receipt image
sroie_images = sorted(Path("data/sroie").glob("*.jpg"))
if not sroie_images:
    raise FileNotFoundError("No .jpg receipts found inside data/sroie/!")

receipt_path = sroie_images[0]
img = Image.open(receipt_path).convert("RGB")
draw = ImageDraw.Draw(img)

# Get word-level OCR data including bounding box coordinates
data = pytesseract.image_to_data(img, output_type=Output.DICT)

word_count = 0
print(f"Bounding boxes for: {receipt_path}")
print("-" * 55)

for i, text in enumerate(data["text"]):
    word = text.strip()
    if not word:
        continue

    left = data["left"][i]
    top = data["top"][i]
    width = data["width"][i]
    height = data["height"][i]
    right = left + width
    bottom = top + height

    word_count += 1
    print(f"{word_count:02d}. '{word}' -> box=(left={left}, top={top}, width={width}, height={height})")

    # Draw a green rectangle around the word
    draw.rectangle([left, top, right, bottom], outline="lime", width=2)

# Save and display the annotated image inside data/ (ignored by Git)
output_path = Path("data/ocr_boxes.jpg")
img.save(output_path)

print("-" * 55)
print(f"Total words boxed: {word_count}")
print(f"Saved boxed image to: {output_path}")

img.show()