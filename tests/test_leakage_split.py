import csv
from pathlib import Path
from src.split_synthetic_data import create_leakage_safe_splits


def test_no_original_receipt_leakage_across_splits():
    splits = create_leakage_safe_splits()
    train_sources = {r["source_receipt"] for r in splits["train"]}
    val_sources = {r["source_receipt"] for r in splits["val"]}
    test_sources = {r["source_receipt"] for r in splits["test"]}

    assert len(train_sources) > 0
    assert len(val_sources) > 0
    assert len(test_sources) > 0

    assert train_sources.isdisjoint(val_sources), "Leakage between train and val!"
    assert train_sources.isdisjoint(test_sources), "Leakage between train and test!"
    assert val_sources.isdisjoint(test_sources), "Leakage between val and test!"

    for name in ("train", "val", "test"):
        csv_path = Path(f"data/synthetic/splits/{name}.csv")
        assert csv_path.exists()
        with open(csv_path, "r", encoding="utf-8") as f:
            loaded = list(csv.DictReader(f))
        assert len(loaded) == len(splits[name])