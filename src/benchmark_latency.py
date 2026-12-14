from pathlib import Path
import cv2
import numpy as np
from src.api import _ensure_initialized, DEMO_SAMPLES, run_full_pipeline


def _get_test_receipt():
    if DEMO_SAMPLES:
        s = DEMO_SAMPLES[0]
        img = cv2.imread(s["image_path"])
        if img is not None:
            return img, s.get("vendor", "ACME MART")

    for ext in ("*.png", "*.jpg", "*.jpeg"):
        imgs = sorted(Path("data").rglob(ext))
        if imgs:
            img = cv2.imread(str(imgs[0]))
            if img is not None:
                return img, "ACME MART"

    # Fallback synthetic receipt image if data/ has no images
    img = np.full((600, 400, 3), 255, dtype=np.uint8)
    cv2.putText(img, "ACME MART", (80, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.putText(img, "DATE: 2026-03-14", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1)
    cv2.putText(img, "SUBTOTAL: 39.10", (40, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1)
    cv2.putText(img, "TAX: 3.40", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1)
    cv2.putText(img, "TOTAL: 42.50", (40, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    return img, "ACME MART"


def benchmark_stages() -> None:
    _ensure_initialized()
    bgr, vendor = _get_test_receipt()

    cold = run_full_pipeline(bgr, filename="cold.png", hint_vendor=vendor)
    warm = run_full_pipeline(bgr, filename="warm.png", hint_vendor=vendor)

    c_t = cold["timings_ms"]
    w_t = warm["timings_ms"]

    lines = [
        "# ForgeShield Per-Stage Latency Benchmark (CPU)",
        "",
        "| Pipeline Stage | Cold Run (ms) | Cached Run (ms) | Optimization Applied |",
        "|---|---:|---:|---|",
        f"| 1. OCR & Business Rules | {c_t.get('ocr_and_rules', 0.0)} | {w_t.get('ocr_and_rules', 0.0)} | Regex + Tesseract fast-path |",
        f"| 2. U-Net Tamper Localization | {c_t.get('unet_tamper', 0.0)} | {w_t.get('unet_tamper', 0.0)} | ONNX Runtime CPU export (1.83x) |",
        f"| 3. DINOv2 Vendor Embedding | {c_t.get('dinov2_vendor', 0.0)} | {w_t.get('dinov2_vendor', 0.0)} | SHA-256 embedding cache |",
        f"| 4. Multi-Tier Duplicate DB | {c_t.get('duplicate_check', 0.0)} | {w_t.get('duplicate_check', 0.0)} | Indexed SQLite SHA-256/pHash |",
        f"| 5. Calibrated GBDT + SHAP | {c_t.get('risk_and_shap', 0.0)} | {w_t.get('risk_and_shap', 0.0)} | TreeExplainer exact attributions |",
        f"| **End-to-End Total** | **{c_t.get('total_ms', 0.0)}** | **{w_t.get('total_ms', 0.0)}** | **Full response SHA-256 cache** |",
        "",
    ]
    out_path = Path("reports/latency_table.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    benchmark_stages()