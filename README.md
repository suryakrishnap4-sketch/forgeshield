# ForgeShield (`v0.1`)

Automated receipt OCR extraction and rule-based forgery detection pipeline.

## Phase 1 Capabilities
- **OCR & Bounding-Box Layout Inspection:** Extracts text and word coordinates using Tesseract OCR (`pytesseract`) and `Pillow`.
- **Multi-Currency Total Extraction (`src/extract_total.py`):** Locates `TOTAL` rows and parses Indian Rupees (`₹`, `Rs.`, `INR`, including Indian comma grouping like `1,25,000.00`), US Dollars (`$`), and Malaysian Ringgit (`RM`).
- **Date Extraction (`src/extract_date.py`):** Extracts common receipt date formats (`DD/MM/YYYY`, `DD-MM-YY`, `YYYY-MM-DD`, `04 Dec 2026`).
- **Rule-Based Validation (`src/rules.py`):** Checks whether the receipt contains a valid calendar date, is not post-dated in the future, and carries a positive numeric total.
- **CLI Runner (`run_phase1.py`):** Outputs extracted fields and rule results as structured JSON.

## Quickstart (Windows)
```cmd
.venv\Scripts\activate
python run_phase1.py data/indian_receipts/ap_mart_01.jpg
```

## Phase 1 Evaluation Benchmark
Evaluated against 20 ground-truth receipts (`eval/labels.csv`: 18 SROIE + 2 Indian Rupee receipts) using `python evaluate_phase1.py`:

| Field | Correct | Total | Accuracy |
| :--- | :---: | :---: | :---: |
| Vendor (top-line OCR baseline) | 12 | 20 | **60.0%** |
| Date (`src/extract_date.py`) | 18 | 20 | **90.0%** |
| Total (`src/extract_total.py`) | 16 | 20 | **80.0%** |