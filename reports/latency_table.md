# ForgeShield Per-Stage Latency Benchmark (CPU)

| Pipeline Stage | Cold Run (ms) | Cached Run (ms) | Optimization Applied |
|---|---:|---:|---|
| 1. OCR & Business Rules | 249.7 | 241.8 | Regex + Tesseract fast-path |
| 2. U-Net Tamper Localization | 686.2 | 348.9 | ONNX Runtime CPU export (1.83x) |
| 3. DINOv2 Vendor Embedding | 648.2 | 0.5 | SHA-256 embedding cache |
| 4. Multi-Tier Duplicate DB | 17.7 | 10.2 | Indexed SQLite SHA-256/pHash |
| 5. Calibrated GBDT + SHAP | 354.5 | 43.2 | TreeExplainer exact attributions |
| **End-to-End Total** | **1956.3** | **644.5** | **Full response SHA-256 cache** |
