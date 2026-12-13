import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class TamperUNet(nn.Module):
    """U-Net segmentation model with pretrained encoder for receipt tamper localization."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str | None = "imagenet",
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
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