# ForgeShield (`v0.7`)

Privacy-safe, end-to-end receipt OCR extraction, synthetic tamper generation, deep-learning forgery localization, vendor template layout anomaly detection, multi-tier duplicate claim detection, and calibrated SHAP-explained risk scoring pipeline.

## Quickstart (Windows)
```cmd
.venv\Scripts\activate
python run_phase1.py data/indian_receipts/ap_mart_01.jpg
set PYTHONPATH=src && python -m pytest
```

## Architecture Overview (Phases 1–6)
1. **Layer 1 — OCR Extraction & Business Rules (`v0.1`–`v0.2`):** Extracts vendor, date, and multi-currency totals (`₹`, `Rs.`, `INR`, `$`, `RM`) via Tesseract OCR (`src/extract_total.py`, `src/extract_date.py`) and validates calendar & positive-total rules (`src/rules.py`), plus a `LayoutLMv3-base` baseline (`src/train_layoutlmv3.py`).
2. **Layer 2 — Synthetic Data Factory & U-Net Pixel Tamper Localizer (`v0.3`–`v0.4`):** Generates leakage-isolated synthetic tampered receipts (`digit_replace`, `copy_move`, `date_edit`, `inpaint_erase`) and trains a ResNet34-encoded U-Net (`src/tamper_unet.py`, `src/tamper_inference.py`) outperforming classical Error Level Analysis (`0.5178` AUROC, `docs/ela_eval.md`).
3. **Layer 3 — Vendor Template Memory (`v0.5`):** Extracts 384-d `DINOv2-small` layout embeddings (`src/vendor_embedder.py`), enforces a `>= 5` genuine receipt cold-start gate, and computes calibrated per-vendor layout deviation scores (`docs/vendor_impostor_eval.md`, `src/qdrant_vendor_store.py`).
4. **Layer 4 — Multi-Tier Duplicate Claim Engine (`v0.6`):** Combines SHA-256 exact byte matching (Tier 1), 64-bit 2D-DCT `pHash` + `DINOv2` cosine similarity with legitimate repeat-purchase protection (Tier 2), and changed-detail total detection (Tier 3) backed by SQLite (`src/claims_db.py`, `src/duplicate_detector.py`, `docs/duplicate_eval.md`).
5. **Layer 5 — Calibrated Risk Scorer, SHAP Explanations & Ablation (`v0.7`):** Fuses all 13 multi-modal signals into a sigmoid-calibrated Gradient Boosted Decision Tree (`src/risk_scorer.py`, **1.0000 Test AUROC**, **0.0031 Brier Score**) with per-receipt `top_reasons()` SHAP attributions (`src/risk_explain.py`), layer-by-layer ablation (`docs/ablation_study.md`), and cold-start/degradation evaluation (`docs/results.md`).

## Phase 1 Extraction Benchmark
Evaluated against 20 ground-truth receipts (`eval/labels.csv`: 18 SROIE + 2 Indian Rupee receipts):

| Field | Phase 1 (Regex / Heuristics) | Phase 2 (`LayoutLMv3-base`, 15-receipt run) |
| :--- | :---: | :---: |
| Vendor | **60.0%** (12/20) | 40.0% (8/20) |
| Date | **90.0%** (18/20) | 85.0% (17/20) |
| Total | **80.0%** (16/20) | 65.0% (13/20) |

## Phase 5 Duplicate Detection Benchmark (`docs/duplicate_eval.md`)
Evaluated across exact file clones, compressed/cropped mobile re-captures (`JPEG Q=65`), tampered-total re-submissions, and legitimate repeat purchases:

| Detection Tier | Fixed Precision | Recall | True Positives | False Alarms (Repeat Purchases) |
| :--- | :---: | :---: | :---: | :---: |
| Tier 1 (SHA-256 Exact) | **100.0%** | **100.0%** | 25 / 25 | 0 |
| Tier 2 (pHash + DINOv2 Near-Dup) | **100.0%** | **56.0%** | 14 / 25 | 0 |
| Tier 3 (Changed-Detail Total) | **100.0%** | **100.0%** | 25 / 25 | 0 |
| **All Tiers Combined (End-to-End)** | **100.0%** | **85.3%** | **64 / 75** | **0** |

## Phase 6 Calibrated Risk Scorer & Ablation (`docs/ablation_study.md`, `docs/results.md`)
- **Held-Out Test Performance (`N = 100` balanced claims):** **1.0000 AUROC** | **0.0031 Brier Score**
- **Full Reports:**
  - Layer-by-layer ablation table: [`docs/ablation_study.md`](docs/ablation_study.md)
  - Cold-start vendor & per-degradation breakdown: [`docs/results.md`](docs/results.md)