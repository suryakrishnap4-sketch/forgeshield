# Day 56: Multi-Signal Risk Scorer Ablation Study (`v0.7`)

Evaluating each detection layer's contribution by removing one signal group at a time on the held-out test split:

| Model Configuration | Test AUROC | Δ AUROC vs. Full | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| All Layers Combined (Full ForgeShield) | **1.0000** | +0.0000 | 1.0000 | 0.0031 |
| Without OCR Rule Checks | **1.0000** | +0.0000 | 1.0000 | 0.0031 |
| Without U-Net Tamper Localizer | **1.0000** | +0.0000 | 1.0000 | 0.0030 |
| Without Vendor Template Memory (DINOv2) | **0.6648** | -0.3352 | 0.7185 | 0.2293 |
| Without Duplicate Detection (Tiers 1–3) | **1.0000** | +0.0000 | 1.0000 | 0.0029 |