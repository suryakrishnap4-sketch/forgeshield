from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.metrics_utils import compute_auroc
from src.tamper_dataset import TamperDataset
from src.tamper_unet import TamperUNet


def evaluate_tamper_model(
    test_csv: Path = Path("data/synthetic/splits/test.csv"),
    checkpoint_path: Path = Path("checkpoints/tamper_unet_best.pt"),
    report_path: Path = Path("docs/tamper_eval.md"),
    thresh: float = 0.5,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = TamperDataset(test_csv)
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    model = TamperUNet(encoder_name="resnet34", encoder_weights=None).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    y_true = []
    y_score = []
    tp_total = 0.0
    fp_total = 0.0
    fn_total = 0.0

    with torch.no_grad():
        for imgs, masks, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            img_scores = model.logits_to_image_score(logits).cpu().tolist()
            y_score.extend(img_scores)
            y_true.extend(labels.tolist())

            preds = (torch.sigmoid(logits).cpu() > thresh).float()
            for i in range(imgs.size(0)):
                if labels[i].item() == 1.0:
                    p = preds[i]
                    t = masks[i]
                    tp_total += (p * t).sum().item()
                    fp_total += (p * (1.0 - t)).sum().item()
                    fn_total += ((1.0 - p) * t).sum().item()

    eps = 1e-6
    pixel_f1 = (2.0 * tp_total) / (2.0 * tp_total + fp_total + fn_total + eps)
    pixel_iou = tp_total / (tp_total + fp_total + fn_total + eps)
    image_auroc = compute_auroc(y_true, y_score)

    lines = [
        "# Day 34: U-Net Tamper Localization Evaluation (`test.csv`)",
        "",
        f"- **Test Samples:** {len(ds)}",
        f"- **Image-Level AUROC:** `{image_auroc:.4f}`",
        f"- **Pixel-Level F1 (Tampered Set):** `{pixel_f1:.4f}`",
        f"- **Pixel-Level IoU (Tampered Set):** `{pixel_iou:.4f}`",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    metrics = {
        "image_auroc": round(image_auroc, 4),
        "pixel_f1": round(pixel_f1, 4),
        "pixel_iou": round(pixel_iou, 4),
    }
    print("Tamper Test Evaluation:", metrics)
    return metrics


if __name__ == "__main__":
    evaluate_tamper_model()