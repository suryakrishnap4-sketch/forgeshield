import csv
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

from src.tamper_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.tamper_unet import TamperUNet


def overlay_tamper_heatmap(
    bgr: np.ndarray,
    prob_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] pixel tamper probability map onto a BGR receipt image."""
    h, w = bgr.shape[:2]
    prob_resized = cv2.resize(prob_map, (w, h), interpolation=cv2.INTER_LINEAR)
    heat_uint8 = np.clip(prob_resized * 255.0, 0, 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 1.0 - alpha, heat_color, alpha, 0)


def generate_example_figures(
    test_csv: Path = Path("data/synthetic/splits/test.csv"),
    checkpoint_path: Path = Path("checkpoints/tamper_unet_best.pt"),
    out_path: Path = Path("docs/tamper_heatmap_examples.png"),
    num_examples: int = 3,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TamperUNet(encoder_name="resnet34", encoder_weights=None).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    with open(test_csv, "r", encoding="utf-8") as f:
        tampered_rows = [r for r in csv.DictReader(f) if int(r["label"]) == 1][:num_examples]

    grid_rows: List[np.ndarray] = []
    panel_w, panel_h = 260, 340

    for row in tampered_rows:
        bgr = cv2.imread(row["image_path"])
        gt_mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)

        rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256)), cv2.COLOR_BGR2RGB)
        norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            prob_map = torch.sigmoid(logits).squeeze().cpu().numpy()
            score = float(model.logits_to_image_score(logits).item())

        orig_panel = cv2.resize(bgr, (panel_w, panel_h))
        gt_panel = cv2.cvtColor(cv2.resize(gt_mask, (panel_w, panel_h)), cv2.COLOR_GRAY2BGR)
        overlay_panel = overlay_tamper_heatmap(orig_panel, prob_map)

        cv2.putText(orig_panel, f"Input ({row['edit_type']})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 220), 2)
        cv2.putText(gt_panel, "Ground-Truth Mask", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 0), 2)
        cv2.putText(overlay_panel, f"Predicted Heatmap ({score:.2f})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)

        grid_rows.append(np.hstack([orig_panel, gt_panel, overlay_panel]))

    figure = np.vstack(grid_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), figure)
    print(f"Saved heatmap overlay figure -> {out_path}")
    return out_path


if __name__ == "__main__":
    generate_example_figures()