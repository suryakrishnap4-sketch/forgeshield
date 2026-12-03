# ForgeShield

An end-to-end receipt forgery and duplicate detection pipeline combining OCR, rule-based validation, pixel-level tampering detection, vendor template matching, and risk scoring.

## Dataset Setup (SROIE)

ForgeShield uses scanned receipt images from the **ICDAR 2019 SROIE (Scanned Receipts OCR and Information Extraction)** dataset for OCR extraction, rule validation, and synthetic tamper generation.

### License & Attribution
- **Dataset:** ICDAR 2019 SROIE Competition Dataset (publicly released for academic and non-commercial research/benchmarking).
- **Source Mirror:** `zzzDavid/ICDAR-2019-SROIE` (public GitHub research mirror).
- **Storage Policy:** Raw dataset images are stored locally inside `data/` and excluded from version control via `.gitignore`.

### Download Steps (First 50 Receipts)
1. Activate the project virtual environment:
   ```cmd
   .venv\Scripts\activate