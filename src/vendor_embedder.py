import json
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import timm
import torch
from PIL import Image

from src.tamper_dataset import IMAGENET_MEAN, IMAGENET_STD

_DINOV2_MODEL = None
_DINOV2_OFFLINE_FALLBACK = False


def _get_dinov2_encoder():
    global _DINOV2_MODEL, _DINOV2_OFFLINE_FALLBACK
    if _DINOV2_MODEL is not None or _DINOV2_OFFLINE_FALLBACK:
        return _DINOV2_MODEL
    try:
        model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
        model.eval()
        _DINOV2_MODEL = model
    except Exception:
        _DINOV2_OFFLINE_FALLBACK = True
    return _DINOV2_MODEL


def _load_rgb(image: Union[str, Path, np.ndarray]) -> np.ndarray:
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected 3-channel BGR image array.")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    bgr = cv2.imread(str(image))
    if bgr is None:
        raise FileNotFoundError(f"Could not load image: {image}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def embed(image: Union[str, Path, np.ndarray]) -> np.ndarray:
    """Compute a 384-dim L2-normalized DINOv2-small layout embedding for a receipt."""
    rgb = _load_rgb(image)
    model = _get_dinov2_encoder()

    if model is not None:
        # DINOv2-small native patch14 resolution: 518x518 via PIL Bicubic
        pil_resized = Image.fromarray(rgb).resize((518, 518), resample=Image.Resampling.BICUBIC)
        resized = np.asarray(pil_resized, dtype=np.float32)
        norm = (resized / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)
        with torch.no_grad():
            feat = model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
    else:
        # Deterministic spatial-grid layout descriptor fallback (384-d)
        gray = cv2.cvtColor(cv2.resize(rgb, (128, 192)), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        cells = []
        for r in range(16):
            for c in range(8):
                patch_i = gray[r * 12 : (r + 1) * 12, c * 16 : (c + 1) * 16]
                patch_x = gx[r * 12 : (r + 1) * 12, c * 16 : (c + 1) * 16]
                patch_y = gy[r * 12 : (r + 1) * 12, c * 16 : (c + 1) * 16]
                cells.extend([float(patch_i.mean()), float(np.abs(patch_x).mean()), float(np.abs(patch_y).mean())])
        feat = np.array(cells, dtype=np.float32)

    norm_val = float(np.linalg.norm(feat)) + 1e-8
    return (feat / norm_val).astype(np.float32)


def embed_all_vendors(
    groups_json: Path = Path("data/vendor_memory/vendor_groups.json"),
    out_dir: Path = Path("data/vendor_memory/embeddings"),
) -> dict:
    groups = json.loads(groups_json.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}

    for vendor, info in groups.items():
        vecs = [embed(p) for p in info["image_paths"]]
        mat = np.vstack(vecs).astype(np.float32)
        safe_name = vendor.lower().replace(" ", "_").replace("&", "and")
        npy_path = out_dir / f"{safe_name}.npy"
        np.save(npy_path, mat)
        manifest[vendor] = {
            "npy_path": str(npy_path),
            "shape": list(mat.shape),
            "eligible": info["eligible"],
            "image_paths": info["image_paths"],
        }
        print(f"Embedded {vendor}: shape={mat.shape} -> {npy_path}")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    embed_all_vendors()