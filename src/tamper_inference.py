from pathlib import Path
from typing import Dict, Union

import cv2
import numpy as np
import torch

from src.tamper_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.tamper_unet import TamperUNet
from src.visualize_tamper import overlay_tamper_heatmap

DEFAULT_CHECKPOINT = Path("checkpoints/tamper_unet_aug_best.pt")
DEFAULT_THRESHOLD = 0.50

_MODEL_CACHE: Dict[str, TamperUNet] = {}


def _load_bgr(image: Union[str, Path, np.ndarray]) -> np.ndarray:
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR numpy array.")
        return image
    bgr = cv2.imread(str(image))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image from path: {image}")
    return bgr


def _get_model(checkpoint_path: Path, device: torch.device) -> TamperUNet:
    key = f"{checkpoint_path.resolve()}::{device}"
    if key not in _MODEL_CACHE:
        model = TamperUNet(encoder_name="resnet34", encoder_weights=None, in_channels=3).to(device)
        if checkpoint_path.exists():
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def predict_tamper(
    image: Union[str, Path, np.ndarray],
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """Run end-to-end receipt tamper localization and return heatmap + fraud score."""
    bgr = _load_bgr(image)
    orig_h, orig_w = bgr.shape[:2]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _get_model(Path(checkpoint_path), device)

    rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256)), cv2.COLOR_BGR2RGB)
    norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        prob_256 = torch.sigmoid(logits).squeeze().cpu().numpy()
        score = float(model.logits_to_image_score(logits).item())

    prob_map = cv2.resize(prob_256, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    heatmap_overlay = overlay_tamper_heatmap(bgr, prob_map)

    return {
        "score": round(score, 4),
        "is_tampered": bool(score >= threshold),
        "threshold": float(threshold),
        "prob_map": prob_map,
        "heatmap_overlay": heatmap_overlay,
    }


if __name__ == "__main__":
    sample = sorted(Path("data/synthetic/images").glob("tampered_*.jpg"))[0]
    res = predict_tamper(sample)
    print(f"Sample={sample.name} | score={res['score']} | is_tampered={res['is_tampered']} | heatmap={res['heatmap_overlay'].shape}")