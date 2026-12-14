# Day 52: Duplicate & Near-Duplicate Detection Benchmark (`v0.6`)

Evaluated across exact file clones, mobile re-captures (`JPEG Q=65` + crop), tampered-total re-submissions, and legitimate repeat purchases:

| Detection Tier | Fixed Precision | Recall | True Positives | False Alarms (Repeat Purchases) |
| :--- | :---: | :---: | :---: | :---: |
| Tier 1 (SHA-256 Exact) | **100.0%** | **100.0%** | 25 | 0 |
| Tier 2 (pHash + DINOv2 Near-Dup) | **100.0%** | **56.0%** | 14 | 0 |
| Tier 3 (Changed-Detail Total) | **100.0%** | **100.0%** | 25 | 0 |
| All Tiers Combined (End-to-End) | **100.0%** | **85.3%** | 64 | 0 |