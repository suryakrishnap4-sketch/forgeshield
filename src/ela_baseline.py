import io
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def compute_ela(bgr: np.ndarray, quality: int = 90, scale: float = 15.0) -> Tuple[np.ndarray, float]:
    """Compute Error Level Analysis (ELA) residual map and tamper anomaly score."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_orig = Image.fromarray(rgb)

    buf = io.BytesIO()
    pil_orig.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    pil_recomp = Image.open(buf).convert("RGB")

    diff = np.abs(np.asarray(pil_orig, dtype=np.float32) - np.asarray(pil_recomp, dtype=np.float32))
    ela_map = np.clip(diff * scale, 0, 255).astype(np.uint8)

    gray_diff = diff.mean(axis=2)
    p99 = float(np.percentile(gray_diff, 99.0))
    med = float(np.median(gray_diff)) + 1e-5
    score = p99 / med
    return ela_map, score


def save_ela_comparison(
    clean_path: Path,
    tampered_path: Path,
    out_path: Path = Path("docs/ela_comparison.png"),
) -> None:
    clean_bgr = cv2.imread(str(clean_path))
    tampered_bgr = cv2.imread(str(tampered_path))
    if clean_bgr is None or tampered_bgr is None:
        raise FileNotFoundError("Could not load clean or tampered sample for ELA comparison.")

    h, w = 360, 260
    clean_bgr = cv2.resize(clean_bgr, (w, h))
    tampered_bgr = cv2.resize(tampered_bgr, (w, h))

    clean_ela, clean_score = compute_ela(clean_bgr)
    tampered_ela, tampered_score = compute_ela(tampered_bgr)

    clean_ela_bgr = cv2.cvtColor(clean_ela, cv2.COLOR_RGB2BGR)
    tampered_ela_bgr = cv2.cvtColor(tampered_ela, cv2.COLOR_RGB2BGR)

    cv2.putText(clean_bgr, "Clean Receipt", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 0), 2)
    cv2.putText(clean_ela_bgr, f"Clean ELA (score={clean_score:.2f})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
    cv2.putText(tampered_bgr, "Tampered Receipt", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)
    cv2.putText(tampered_ela_bgr, f"Tampered ELA (score={tampered_score:.2f})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)

    top_row = np.hstack([clean_bgr, clean_ela_bgr])
    bot_row = np.hstack([tampered_bgr, tampered_ela_bgr])
    grid = np.vstack([top_row, bot_row])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"Saved ELA comparison -> {out_path} (clean={clean_score:.2f}, tampered={tampered_score:.2f})")


if __name__ == "__main__":
    clean_samples = sorted(Path("data/synthetic/images").glob("clean_*.jpg"))
    tampered_samples = sorted(Path("data/synthetic/images").glob("tampered_*.jpg"))
    save_ela_comparison(clean_samples[0], tampered_samples[0])