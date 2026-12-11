import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.tamper_dataset import TamperDataset


class TamperUNet(nn.Module):
    """U-Net segmentation model with pretrained encoder for receipt tamper localization."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str | None = "imagenet",
    ) -> None:
        super().__init__()
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @staticmethod
    def logits_to_image_score(logits: torch.Tensor, top_k_ratio: float = 0.01) -> torch.Tensor:
        """Convert pixel logits [B, 1, H, W] into an image-level tamper probability [B]."""
        probs = torch.sigmoid(logits).flatten(start_dim=1)
        k = max(1, int(probs.shape[1] * top_k_ratio))
        topk_vals, _ = torch.topk(probs, k=k, dim=1)
        return topk_vals.mean(dim=1)


if __name__ == "__main__":
    ds = TamperDataset("data/synthetic/splits/train.csv", max_samples=4)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    imgs, masks, labels = next(iter(loader))

    net = TamperUNet(encoder_name="resnet34", encoder_weights="imagenet")
    logits = net(imgs)
    img_scores = net.logits_to_image_score(logits)
    print(f"Batch forward OK -> input={tuple(imgs.shape)}, logits={tuple(logits.shape)}, img_scores={img_scores.detach().tolist()}")