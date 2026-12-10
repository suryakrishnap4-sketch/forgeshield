# ForgeShield Data Card (`v0.3`)

## Overview
ForgeShield combines real benchmark receipts, Indian local receipts, pixel-masked synthetic tamper datasets, multi-vendor synthetic receipts, and near-duplicate/changed-total receipt pairs to train and evaluate receipt fraud detection models.

## Dataset Inventory

| Dataset | Location | Count | Labels & Annotations | Purpose |
| :--- | :--- | :---: | :--- | :--- |
| **SROIE + Indian Receipts** | `data/sroie/`, `data/indian_receipts/`, `eval/labels.csv` | 20 receipts | Ground-truth `vendor`, `date`, `total` + 7-class BIO JSONL (`data/processed/sroie_layoutlmv3.jsonl`) | Phase 1 & Phase 2 field extraction evaluation |
| **Synthetic Tamper Dataset** | `data/synthetic/images/`, `data/synthetic/masks/`, `data/synthetic/labels.csv` | 1,000 images (500 tampered, 500 clean) | Binary image label (`0`/`1`), `edit_type` (`digit_replace`, `copy_move`, `date_edit`, `inpaint_erase`), exact pixel mask PNGs | Tamper classification & pixel-level localization |
| **Leakage-Safe Splits** | `data/synthetic/splits/{train,val,test}.csv` | 70% / 15% / 15% by `source_receipt` | Grouped strictly by original receipt ID (verified by `tests/test_leakage_split.py`) | Zero data leakage across model training and evaluation |
| **Synthetic Vendor Receipts** | `data/vendor_receipts/images/`, `data/vendor_receipts/labels.csv` | 300 images (30/shop across 10 shops) | `vendor_id`, `vendor`, `date`, `total`, `invoice_no`, `jpeg_quality` | Vendor template consistency & anomaly detection |
| **Duplicate & Changed-Total Set** | `data/duplicates/images/`, `data/duplicates/labels.csv` | 240 images (200 near-duplicates + 40 changed-total copies) | `original_id`, `pair_type`, `transform` (`resize`, `jpeg`, `crop`, `rotate`, `border`), `total_altered` | Perceptual hashing & duplicate submission detection |

## Synthetic Generation & Degradation Pipeline
* **Tamper Realism (`src/tamper_generator.py`):** Samples local median paper RGB, ink RGB, and line-height-matched TrueType fonts (`consola.ttf`, `cour.ttf`, `lucon.ttf`, `arial.ttf`) with thermal paper Gaussian grain and subtle edge smoothing.
* **Camera Degradations (`apply_degradation`):** Applies synchronized affine rotation (`±2.5°`), brightness/contrast jitter (`0.88x–1.12x`), Gaussian defocus blur, sensor noise, and JPEG re-encoding (`Q = 55–92`).
* **Privacy & Licensing:** Synthetic vendor names, GSTINs, addresses, and transactions are 100% procedurally generated; no real personal or financial customer records are stored.