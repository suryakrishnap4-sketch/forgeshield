import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image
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


if __name__ == "__main__":
    sample_images = sorted(Path("data").rglob("*.jpg")) + sorted(Path("data").rglob("*.png"))
    img, ocr_boxes = load_receipt_and_boxes(sample_images[0])
    print(f"Loaded {sample_images[0].name} ({img.shape[1]}x{img.shape[0]}) with {len(ocr_boxes)} OCR boxes.")