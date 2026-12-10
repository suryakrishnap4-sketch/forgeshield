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

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    r"C:\Windows\Fonts\arial.ttf",
]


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


def sample_local_style(bgr: np.ndarray, box: OCRBox):
    h_img, w_img = bgr.shape[:2]
    pad = 4
    x0, y0 = max(0, box.x0 - pad), max(0, box.y0 - pad)
    x1, y1 = min(w_img, box.x1 + pad), min(h_img, box.y1 + pad)

    patch = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

    bg_thresh = np.percentile(gray, 65)
    ink_thresh = np.percentile(gray, 15)

    bg_pixels = patch[gray >= bg_thresh]
    ink_pixels = patch[gray <= ink_thresh]

    bg_bgr = np.median(bg_pixels, axis=0) if len(bg_pixels) > 0 else np.array([245, 245, 245])
    ink_bgr = np.median(ink_pixels, axis=0) if len(ink_pixels) > 0 else np.array([35, 35, 35])

    bg_rgb = (int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0]))
    ink_rgb = (int(ink_bgr[2]), int(ink_bgr[1]), int(ink_bgr[0]))

    font_size = max(10, int(box.height * 1.15))
    font = ImageFont.load_default()
    for font_path in FONT_CANDIDATES:
        if os.path.exists(font_path):
            font = ImageFont.truetype(font_path, size=font_size)
            break

    return bg_rgb, ink_rgb, font


def render_realistic_replacement(
    bgr: np.ndarray,
    box: OCRBox,
    new_text: str,
    mask: np.ndarray,
) -> np.ndarray:
    forged = bgr.copy()
    bg_rgb, ink_rgb, font = sample_local_style(forged, box)

    pad = 2
    x0 = max(0, box.x0 - pad)
    y0 = max(0, box.y0 - pad)
    x1 = min(forged.shape[1], box.x1 + pad)
    y1 = min(forged.shape[0], box.y1 + pad)

    patch_h, patch_w = y1 - y0, x1 - x0
    bg_bgr = np.array([bg_rgb[2], bg_rgb[1], bg_rgb[0]], dtype=np.float32)
    noise = np.random.normal(0, 3.0, size=(patch_h, patch_w, 3))
    filled_patch = np.clip(bg_bgr + noise, 0, 255).astype(np.uint8)
    forged[y0:y1, x0:x1] = filled_patch

    pil_img = Image.fromarray(cv2.cvtColor(forged, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    draw.text((box.x0, max(0, box.y0 - 1)), new_text, fill=ink_rgb, font=font)
    forged = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    forged[y0:y1, x0:x1] = cv2.GaussianBlur(forged[y0:y1, x0:x1], (3, 3), 0.6)
    mask[y0:y1, x0:x1] = 255
    return forged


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
    mask = np.zeros(bgr.shape[:2], dtype=np.uint8)

    numeric_boxes = [
        b for b in boxes
        if "/" not in b.text and "-" not in b.text and re.search(r"\d+\.\d{2}|\d{2,}", b.text)
    ]
    if not numeric_boxes:
        raise ValueError("No numeric OCR boxes found for digit-replace edit.")

    target = rng.choice(numeric_boxes)
    new_text = mutate_number_text(target.text, rng)
    forged = render_realistic_replacement(bgr, target, new_text, mask)
    meta = {
        "edit_type": "digit_replace",
        "orig_text": target.text,
        "new_text": new_text,
        "box": [target.x0, target.y0, target.x1, target.y1],
    }
    return forged, mask, meta


def copy_move_edit(
    bgr: np.ndarray,
    boxes: List[OCRBox],
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    rng = random.Random(seed)
    forged = bgr.copy()
    mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
    h_img, w_img = bgr.shape[:2]

    candidates = [b for b in boxes if b.width >= 15 and b.height >= 10]
    if len(candidates) < 2:
        raise ValueError("Not enough OCR boxes for copy-move edit.")

    src_box = rng.choice(candidates)
    dst_candidates = [
        b for b in candidates
        if abs(b.y0 - src_box.y0) > src_box.height * 2
        and b.x0 + src_box.width < w_img - 4
        and b.y0 + src_box.height < h_img - 4
    ]
    if not dst_candidates:
        raise ValueError("No non-overlapping destination box found for copy-move.")

    dst_box = rng.choice(dst_candidates)
    patch = bgr[src_box.y0 : src_box.y1, src_box.x0 : src_box.x1].copy()
    ph, pw = patch.shape[:2]

    dx0, dy0 = dst_box.x0, dst_box.y0
    dx1, dy1 = dx0 + pw, dy0 + ph

    alpha = np.ones((ph, pw, 1), dtype=np.float32)
    if ph > 6 and pw > 6:
        alpha[0:2, :, :] = 0.5
        alpha[-2:, :, :] = 0.5
        alpha[:, 0:2, :] = 0.5
        alpha[:, -2:, :] = 0.5

    roi = forged[dy0:dy1, dx0:dx1].astype(np.float32)
    blended = (alpha * patch.astype(np.float32) + (1.0 - alpha) * roi).astype(np.uint8)
    forged[dy0:dy1, dx0:dx1] = blended
    mask[dy0:dy1, dx0:dx1] = 255

    meta = {
        "edit_type": "copy_move",
        "src_text": src_box.text,
        "dst_overwritten": dst_box.text,
        "src_box": [src_box.x0, src_box.y0, src_box.x1, src_box.y1],
        "dst_box": [dx0, dy0, dx1, dy1],
    }
    return forged, mask, meta


def mutate_date_text(date_str: str, rng: random.Random) -> str:
    parts = re.split(r"([/-])", date_str)
    for i, part in enumerate(parts):
        if part.isdigit() and len(part) in (1, 2):
            val = int(part)
            if 1 <= val <= 28:
                new_val = (val % 28) + 1
                parts[i] = f"{new_val:0{len(part)}d}"
                return "".join(parts)
    return mutate_number_text(date_str, rng)


def date_edit(
    bgr: np.ndarray,
    boxes: List[OCRBox],
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    rng = random.Random(seed)
    mask = np.zeros(bgr.shape[:2], dtype=np.uint8)

    date_boxes = [b for b in boxes if re.search(r"\d{1,4}[/-]\d{1,2}[/-]\d{2,4}", b.text)]
    if not date_boxes:
        raise ValueError("No date OCR boxes found for date edit.")

    target = rng.choice(date_boxes)
    new_date = mutate_date_text(target.text, rng)
    forged = render_realistic_replacement(bgr, target, new_date, mask)
    meta = {
        "edit_type": "date_edit",
        "orig_text": target.text,
        "new_text": new_date,
        "box": [target.x0, target.y0, target.x1, target.y1],
    }
    return forged, mask, meta


def inpaint_edit(
    bgr: np.ndarray,
    boxes: List[OCRBox],
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    rng = random.Random(seed)
    mask = np.zeros(bgr.shape[:2], dtype=np.uint8)

    candidates = [b for b in boxes if len(b.text) >= 3 and b.width >= 18]
    if not candidates:
        raise ValueError("No suitable OCR boxes found for inpaint edit.")

    target = rng.choice(candidates)
    pad = 3
    x0 = max(0, target.x0 - pad)
    y0 = max(0, target.y0 - pad)
    x1 = min(bgr.shape[1], target.x1 + pad)
    y1 = min(bgr.shape[0], target.y1 + pad)

    mask[y0:y1, x0:x1] = 255
    forged = cv2.inpaint(bgr, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    forged[y0:y1, x0:x1] = cv2.GaussianBlur(forged[y0:y1, x0:x1], (7, 7), 1.8)

    meta = {
        "edit_type": "inpaint_erase",
        "erased_text": target.text,
        "box": [x0, y0, x1, y1],
    }
    return forged, mask, meta


def apply_degradation(
    bgr: np.ndarray,
    mask: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out = bgr.copy()
    out_mask = mask.copy() if mask is not None else None
    h, w = out.shape[:2]

    angle = rng.uniform(-2.5, 2.5)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if out_mask is not None:
        out_mask = cv2.warpAffine(out_mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

    alpha = rng.uniform(0.88, 1.12)
    beta = rng.uniform(-14.0, 14.0)
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if rng.random() < 0.65:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 0.85))

    sigma = rng.uniform(2.0, 6.5)
    noise = np_rng.normal(0, sigma, size=out.shape)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    jpeg_quality = rng.choice([55, 65, 75, 85, 92])
    _, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    out = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    meta = {
        "angle": round(angle, 2),
        "brightness_alpha": round(alpha, 3),
        "jpeg_quality": jpeg_quality,
    }
    return out, out_mask, meta


if __name__ == "__main__":
    sample_images = [p for p in (sorted(Path("data").rglob("*.jpg")) + sorted(Path("data").rglob("*.png"))) if "tampered" not in p.parts]
    img, _ = load_receipt_and_boxes(sample_images[0])
    _, _, deg_info = apply_degradation(img, seed=7)
    print("Day 21 degradation OK:", deg_info)