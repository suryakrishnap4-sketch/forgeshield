import hashlib
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np
from PIL import Image


def _to_rgb(image: Union[str, Path, np.ndarray]) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    bgr = cv2.imread(str(image))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def compute_sha256(image: Union[str, Path, np.ndarray]) -> str:
    """Compute canonical SHA-256 digest of file bytes (or raw BGR array bytes)."""
    if isinstance(image, (str, Path)) and Path(image).exists():
        return hashlib.sha256(Path(image).read_bytes()).hexdigest()
    if isinstance(image, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
    raise FileNotFoundError(f"Invalid image input for SHA-256: {image}")


def _dct_1d(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    basis = np.cos(np.pi * (2 * i + 1) * k / (2.0 * n))
    return basis @ x


def compute_phash(image: Union[str, Path, np.ndarray], hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Compute a 64-bit 2D-DCT perceptual hash resistant to compression and minor contrast shifts."""
    rgb = _to_rgb(image)
    img_size = hash_size * highfreq_factor
    gray = np.asarray(
        Image.fromarray(rgb).convert("L").resize((img_size, img_size), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    dct_rows = np.apply_along_axis(_dct_1d, 1, gray)
    dct_2d = np.apply_along_axis(_dct_1d, 0, dct_rows)
    low_freq = dct_2d[:hash_size, :hash_size]
    # Exclude DC coefficient [0, 0] when computing median
    ac_vals = low_freq.flatten()[1:]
    med = float(np.median(ac_vals))
    bits = (low_freq > med).flatten()
    hex_chars = []
    for i in range(0, len(bits), 4):
        nibble = (int(bits[i]) << 3) | (int(bits[i + 1]) << 2) | (int(bits[i + 2]) << 1) | int(bits[i + 3])
        hex_chars.append(f"{nibble:x}")
    return "".join(hex_chars)


def hamming_distance(hash1: str, hash2: str) -> int:
    if len(hash1) != len(hash2):
        raise ValueError("Hash lengths must match.")
    xor_val = int(hash1, 16) ^ int(hash2, 16)
    return xor_val.bit_count()


def check_hash_duplicates(
    sha256: str,
    phash: str,
    existing_claims: List[dict],
    phash_cutoff: int = 10,
) -> Optional[dict]:
    """Check Tier 1 (exact SHA-256) and Tier 2a (perceptual hash Hamming distance)."""
    for claim in existing_claims:
        if claim["sha256"] == sha256:
            return {
                "is_duplicate": True,
                "tier": "tier1_exact_sha256",
                "matched_claim_id": claim["id"],
                "phash_distance": 0,
                "matched_claim": claim,
            }

    best_claim = None
    best_dist = 999
    for claim in existing_claims:
        dist = hamming_distance(phash, claim["phash"])
        if dist <= phash_cutoff and dist < best_dist:
            best_dist = dist
            best_claim = claim

    if best_claim is not None:
        return {
            "is_duplicate": True,
            "tier": "tier2_perceptual_hash",
            "matched_claim_id": best_claim["id"],
            "phash_distance": best_dist,
            "matched_claim": best_claim,
        }
    return None