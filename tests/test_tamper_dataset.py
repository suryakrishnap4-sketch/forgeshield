import torch
from src.tamper_dataset import TamperDataset


def test_tamper_dataset_shapes_and_values():
    ds = TamperDataset("data/synthetic/splits/train.csv", image_size=(256, 256), max_samples=12)
    assert len(ds) == 12
    img, mask, label = ds[0]
    assert img.shape == (3, 256, 256)
    assert mask.shape == (1, 256, 256)
    assert img.dtype == torch.float32
    assert mask.dtype == torch.float32
    unique_vals = set(torch.unique(mask).tolist())
    assert unique_vals.issubset({0.0, 1.0})
    assert label.item() in (0.0, 1.0)