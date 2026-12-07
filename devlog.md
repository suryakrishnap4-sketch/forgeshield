# ForgeShield Development Log

## v0.1 — Phase 1 Complete (Days 1–10)
- **Days 1–4:** Initialized Windows Python 3.14 environment, configured Tesseract OCR + Pillow (avoiding native binaries blocked by Windows Smart App Control), and set up GitHub with `.gitignore` excluding `data/`.
- **Days 5–6:** Integrated the ICDAR 2019 SROIE benchmark dataset and built OCR word-level bounding-box visualization (`src/ocr_receipt.py`, `src/draw_boxes.py`).
- **Day 7:** Built multi-currency `TOTAL` extraction (`src/extract_total.py`) supporting Indian Rupees (`₹`, `Rs.`, `INR`), `$`, and `RM`, plus synthetic Indian receipt test fixtures.
- **Day 8:** Built regex-based receipt date extraction (`src/extract_date.py`) and initial `pytest` unit tests (`tests/test_extract_date.py`).
- **Day 9:** Implemented modular validation rules (`src/rules.py`) returning `(passed, reason)` for valid calendar date, non-future date, and valid positive total (`tests/test_rules.py`).
- **Day 10:** Added the `run_phase1.py` JSON CLI runner, updated `README.md` and `devlog.md`, and tagged release `v0.1`.
