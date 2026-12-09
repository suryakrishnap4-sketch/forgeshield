import csv
import json
import os
import re
from pathlib import Path
from PIL import Image
import pytesseract

# Windows Tesseract fallback if not on system PATH
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

LABEL_LIST = [
    "O",
    "B-VENDOR",
    "I-VENDOR",
    "B-DATE",
    "I-DATE",
    "B-TOTAL",
    "I-TOTAL",
]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}


def normalize_box(box: list[int], width: int, height: int) -> list[int]:
    """Scale pixel [x0, y0, x1, y1] coordinates onto LayoutLMv3's 0-1000 grid."""
    x0 = max(0, min(1000, int(1000 * (box[0] / width))))
    y0 = max(0, min(1000, int(1000 * (box[1] / height))))
    x1 = max(0, min(1000, int(1000 * (box[2] / width))))
    y1 = max(0, min(1000, int(1000 * (box[3] / height))))
    return [x0, y0, max(x0, x1), max(y0, y1)]


def clean_text(text: str) -> str:
    return re.sub(r"[^a-z0-9./-]", "", text.lower())


def extract_words_and_boxes(image_path: Path) -> tuple[list[str], list[list[int]]]:
    """Run Tesseract OCR and return word strings with normalized 0-1000 boxes."""
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    ocr = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

    words: list[str] = []
    boxes: list[list[int]] = []

    for i, raw_word in enumerate(ocr["text"]):
        word = raw_word.strip()
        if not word:
            continue
        x, y, w, h = ocr["left"][i], ocr["top"][i], ocr["width"][i], ocr["height"][i]
        if w <= 0 or h <= 0:
            continue
        words.append(word)
        boxes.append(normalize_box([x, y, x + w, y + h], width, height))

    return words, boxes


def tag_span(words: list[str], labels: list[str], target: str, entity: str) -> None:
    """Assign B-<ENTITY> / I-<ENTITY> tags to matching contiguous word spans."""
    if not target:
        return
    target_tokens = [clean_text(t) for t in target.split() if clean_text(t)]
    if not target_tokens:
        return

    norm_words = [clean_text(w) for w in words]
    span_len = len(target_tokens)

    # 1. Exact contiguous multi-word match
    for i in range(len(norm_words) - span_len + 1):
        if norm_words[i : i + span_len] == target_tokens:
            labels[i] = f"B-{entity}"
            for j in range(1, span_len):
                labels[i + j] = f"I-{entity}"
            return

    # 2. Fallback single-token substring match (useful for dates & totals with currency prefixes)
    joined_target = "".join(target_tokens)
    for i, token in enumerate(norm_words):
        if joined_target and (joined_target in token or token == joined_target):
            labels[i] = f"B-{entity}"
            return


def assign_bio_labels(
    words: list[str], vendor: str, date_str: str, total_str: str
) -> list[str]:
    labels = ["O"] * len(words)
    tag_span(words, labels, vendor, "VENDOR")
    tag_span(words, labels, date_str, "DATE")
    tag_span(words, labels, total_str, "TOTAL")
    return labels


def prepare_dataset(
    labels_csv: Path = Path("eval/labels.csv"),
    output_jsonl: Path = Path("data/processed/sroie_layoutlmv3.jsonl"),
) -> None:
    if not labels_csv.exists():
        raise FileNotFoundError(f"Ground-truth CSV not found: {labels_csv}")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records = []

    with labels_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Support common image column names ('image_path', 'image', 'file', or first column)
            img_rel = (
                row.get("image_path")
                or row.get("image")
                or row.get("file")
                or next(iter(row.values()))
            ).strip()
            img_path = Path(img_rel)
            if not img_path.exists():
                print(f"[SKIP] Missing image: {img_path}")
                continue

            vendor = (row.get("vendor") or "").strip()
            date_str = (row.get("date") or "").strip()
            total_str = (row.get("total") or "").strip()

            words, boxes = extract_words_and_boxes(img_path)
            if not words:
                print(f"[SKIP] No OCR words extracted: {img_path}")
                continue

            ner_tags = assign_bio_labels(words, vendor, date_str, total_str)
            ner_tag_ids = [LABEL2ID[tag] for tag in ner_tags]

            records.append(
                {
                    "id": img_path.stem,
                    "image_path": img_path.as_posix(),
                    "words": words,
                    "boxes": boxes,
                    "ner_tags": ner_tags,
                    "ner_tag_ids": ner_tag_ids,
                }
            )

    with output_jsonl.open("w", encoding="utf-8") as out:
        for rec in records:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Prepared {len(records)} receipts -> {output_jsonl}")
    print(f"Label schema ({len(LABEL_LIST)} classes): {LABEL2ID}")
    if records:
        sample = records[0]
        tagged = [
            (w, b, t)
            for w, b, t in zip(sample["words"], sample["boxes"], sample["ner_tags"])
            if t != "O"
        ]
        print(f"Sample receipt '{sample['id']}' ({len(sample['words'])} tokens):")
        print("  Tagged entities:", tagged[:10])


if __name__ == "__main__":
    prepare_dataset()