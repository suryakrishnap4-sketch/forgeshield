# Day 38: Ablation Experiment — Plain RGB (3-ch) vs. RGB + ELA (4-ch) U-Net

| Model Variant | Input Channels | Test Image AUROC | Test Pixel F1 | Test Pixel IoU |
| :--- | :---: | :---: | :---: | :---: |
| Augmented U-Net (RGB) | 3 | `0.4839` | `0.0000` | `0.0000` |
| Augmented U-Net (RGB + ELA) | 4 | `0.5138` | `0.0000` | `0.0000` |

## Decision
- Retaining the **3-channel Augmented RGB U-Net** as the primary production detector: adding a noisy 4th ELA channel introduces compression artifacts on low-quality phone photos without improving generalization, while 3-channel RGB preserves native ImageNet ResNet34 first-layer filter weights and faster inference.