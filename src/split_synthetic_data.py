import csv
import random
from pathlib import Path
from typing import Dict, List


def create_leakage_safe_splits(
    labels_csv: Path = Path("data/synthetic/labels.csv"),
    out_dir: Path = Path("data/synthetic/splits"),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[dict]]:
    if not labels_csv.exists():
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")

    with open(labels_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    unique_sources = sorted({r["source_receipt"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(unique_sources)

    n_total = len(unique_sources)
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))
    if n_train + n_val >= n_total:
        n_train = max(1, n_total - 2)
        n_val = 1

    train_sources = set(unique_sources[:n_train])
    val_sources = set(unique_sources[n_train : n_train + n_val])
    test_sources = set(unique_sources[n_train + n_val :])

    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for row in rows:
        src = row["source_receipt"]
        if src in train_sources:
            splits["train"].append(row)
        elif src in val_sources:
            splits["val"].append(row)
        else:
            splits["test"].append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    for split_name, split_rows in splits.items():
        split_path = out_dir / f"{split_name}.csv"
        with open(split_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(split_rows)

    print(
        f"Leakage-safe splits created -> "
        f"train: {len(splits['train'])} ({len(train_sources)} receipts), "
        f"val: {len(splits['val'])} ({len(val_sources)} receipts), "
        f"test: {len(splits['test'])} ({len(test_sources)} receipts)"
    )
    return splits


if __name__ == "__main__":
    create_leakage_safe_splits()