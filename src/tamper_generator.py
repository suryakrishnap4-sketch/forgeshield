import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytesseract

TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


@dataclass
class OCRBox:
    text: str
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0)


def load_receipt_and_boxes(image_path: str | Path) -> Tuple[np.ndarray, List[OCRBox]]:
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Receipt image not found: {img_path}")

    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise ValueError(f"Failed to decode image: {img_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ocr = pytesseract.image_to_data(Image.fromarray(rgb), output_type=pytesseract.Output.DICT)

    boxes: List[OCRBox] = []
    for i, raw_text in enumerate(ocr["text"]):
        word = raw_text.strip()
        if not word:
            continue
        x, y, w, h = ocr["left"][i], ocr["top"][i], ocr["width"][i], ocr["height"][i]
        if w <= 1 or h <= 1:
            continue
        boxes.append(OCRBox(text=word, x0=x, y0=y, x1=x + w, y1=y + h))

    return bgr, boxes


def mutate_number_text(text: str, rng: random.Random) -> str:
    chars = list(text)
    digit_indices = [i for i, ch in enumerate(chars) if ch.isdigit()]
    if not digit_indices:
        return text
    target_idx = rng.choice(digit_indices)
    orig_digit = chars[target_idx]
    choices = [d for d in "123456789" if d != orig_digit]
    chars[target_idx] = rng.choice(choices)
    return "".join(chars)


def digit_replace_edit(
    bgr: np.ndarray,
    boxes: List[OCRBox],
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    rng = random.Random(seed)
    forged = bgr.copy()
    mask = np.zeros(bgr.shape[:2], dtype=np.uint8)

    numeric_boxes = [b for b in boxes if re.search(r"\d+\.\d{2}|\d{2,}", b.text)]
    if not numeric_boxes:
        raise ValueError("No numeric OCR boxes found for digit-replace edit.")

    target = rng.choice(numeric_boxes)
    new_text = mutate_number_text(target.text, rng)

    pad = 2
    x0 = max(0, target.x0 - pad)
    y0 = max(0, target.y0 - pad)
    x1 = min(bgr.shape[1], target.x1 + pad)
    y1 = min(bgr.shape[0], target.y1 + pad)

    forged[y0:y1, x0:x1] = (255, 255, 255)
    mask[y0:y1, x0:x1] = 255

    pil_img = Image.fromarray(cv2.cvtColor(forged, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.load_default()
    draw.text((target.x0, target.y0), new_text, fill=(20, 20, 20), font=font)

    forged = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    meta = {"edit_type": "digit_replace", "orig_text": target.text, "new_text": new_text, "box": [x0, y0, x1, y1]}
    return forged, mask, meta


if __name__ == "__main__":
    out_dir = Path("data/tampered")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_images = sorted(Path("data").rglob("*.jpg")) + sorted(Path("data").rglob("*.png"))
    sample_images = [p for p in sample_images if "tampered" not in p.parts]
    img, ocr_boxes = load_receipt_and_boxes(sample_images[0])
    forged_img, tamper_mask, info = digit_replace_edit(img, ocr_boxes)
    cv2.imwrite(str(out_dir / f"{sample_images[0].stem}_digit.png"), forged_img)
    cv2.imwrite(str(out_dir / f"{sample_images[0].stem}_digit_mask.png"), tamper_mask)
    print("Digit-replace edit saved:", info)