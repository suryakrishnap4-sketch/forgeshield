import json
from pathlib import Path
from typing import Dict, List, Union

import numpy as np

from src.vendor_embedder import embed
from src.vendor_grouping import clean_vendor_name

try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:
    faiss = None
    HAS_FAISS = False


class VendorVectorIndex:
    """Per-vendor L2-normalized vector index (FAISS IndexFlatIP with NumPy fallback)."""

    def __init__(self, vectors: np.ndarray, image_paths: List[str]) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.image_paths = image_paths
        self.dim = self.vectors.shape[1]
        if HAS_FAISS:
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(self.vectors)
        else:
            self.index = None

    def search(self, query_vec: np.ndarray, k: int = 5) -> List[dict]:
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        k_eff = min(k, len(self.image_paths))
        if self.index is not None:
            sims, idxs = self.index.search(q, k_eff)
            sims_row, idxs_row = sims[0], idxs[0]
        else:
            all_sims = (self.vectors @ q.T).squeeze(1)
            idxs_row = np.argsort(-all_sims)[:k_eff]
            sims_row = all_sims[idxs_row]

        results = []
        for sim, idx in zip(sims_row, idxs_row):
            sim_clamped = float(np.clip(sim, -1.0, 1.0))
            results.append({
                "image_path": self.image_paths[int(idx)],
                "similarity": round(sim_clamped, 6),
                "distance": round(1.0 - sim_clamped, 6),
            })
        return results


def load_vendor_indices(
    manifest_path: Path = Path("data/vendor_memory/embeddings/manifest.json"),
) -> Dict[str, VendorVectorIndex]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    indices: Dict[str, VendorVectorIndex] = {}
    for vendor, meta in manifest.items():
        vecs = np.load(meta["npy_path"])
        indices[vendor] = VendorVectorIndex(vecs, meta["image_paths"])
    return indices


def search_nearest_receipts(
    vendor: str,
    image: Union[str, Path, np.ndarray],
    k: int = 5,
    indices: Dict[str, VendorVectorIndex] | None = None,
) -> List[dict]:
    canonical = clean_vendor_name(vendor)
    if indices is None:
        indices = load_vendor_indices()
    if canonical not in indices:
        return []
    q_vec = embed(image)
    return indices[canonical].search(q_vec, k=k)


if __name__ == "__main__":
    idxs = load_vendor_indices()
    first_vendor = sorted(idxs.keys())[0]
    sample_img = idxs[first_vendor].image_paths[0]
    hits = search_nearest_receipts(first_vendor, sample_img, k=5, indices=idxs)
    print(f"Backend={'FAISS' if HAS_FAISS else 'NumPy-FlatIP'} | Vendor={first_vendor} | Top-5 hits:")
    for h in hits:
        print(" ", h)