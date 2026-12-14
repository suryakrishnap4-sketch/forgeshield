# ForgeShield — Technical Architecture & Interview Q&A

## Measured Engineering Metrics
- **Tamper Localization ONNX CPU Optimization:** Exported `TamperUNet` (ResNet-34 encoder) to ONNX (`models/tamper_unet.onnx`), reducing standalone model CPU latency from **130.75 ms** (PyTorch) to **71.54 ms** (ONNX Runtime) — a **1.83x speedup** with `1.1e-07` max absolute probability difference (`reports/onnx_benchmark.json`).
- **End-to-End Pipeline Caching:** Added SHA-256 embedding and response caching in `src/api.py`, cutting DINOv2 vendor embedding latency from **648.2 ms** to **0.5 ms** and total pipeline latency from **1956.3 ms** to **644.5 ms** (`reports/latency_table.md`).
- **Containerization & Deployment:** Slim Python 3.11 `Dockerfile` with `tesseract-ocr`, `render.yaml` backend blueprint, and `frontend/vercel.json` SPA routing.

## Key System Design Questions

### 1. Why combine 5 signals instead of training a single end-to-end CNN classifier?
Receipt fraud spans orthogonal failure modes: arithmetic mismatches and future dates (symbolic OCR rules), localized pixel splicing (U-Net segmentation), layout drift from known vendor templates (DINOv2 embeddings), and exact/near-duplicate resubmissions (SHA-256 + pHash database). Combining specialized detectors into a calibrated tabular GBDT yields higher accuracy, graceful degradation on unseen vendors, and exact TreeSHAP explanations for auditors.

### 2. How did you verify ONNX export correctness before replacing PyTorch inference?
`src/export_onnx.py` runs identical inputs through both `TamperUNet` in PyTorch `eval()` mode and `onnxruntime.InferenceSession` (`CPUExecutionProvider`), asserting `max(|p_pytorch - p_onnx|) < 1e-4` (measured `1.1e-07`) before benchmarking 20 warm CPU passes.

### 3. How does duplicate detection protect user PII?
The duplicate store records salted SHA-256 digests, 64-bit perceptual hashes (pHash), and normalized `(vendor, total, date)` tuples in SQLite rather than retaining raw receipt images, enabling cross-claim deduplication without accumulating sensitive PII images.