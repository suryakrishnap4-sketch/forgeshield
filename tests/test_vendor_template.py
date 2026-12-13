import numpy as np

from src.vendor_deviation import compute_deviation_score
from src.vendor_grouping import clean_vendor_name
from src.vendor_index import VendorVectorIndex


def test_clean_vendor_name():
    assert clean_vendor_name("  ap mart pvt. ltd. #04 ") == "AP MART"
    assert clean_vendor_name("Green Leaf Cafe - No. 12") == "GREEN LEAF CAFE"


def test_deviation_score_in_distribution_vs_impostor():
    rng = np.random.default_rng(42)
    base = np.zeros(384, dtype=np.float32)
    base[0] = 1.0

    # 8 tight genuine templates around base
    templates = []
    for _ in range(8):
        v = base + rng.normal(0, 0.03, size=384).astype(np.float32)
        v /= np.linalg.norm(v)
        templates.append(v)
    mat = np.vstack(templates)

    idx = {"AP MART": VendorVectorIndex(mat, [f"img_{i}.jpg" for i in range(8)])}
    cal = {"AP MART": {"count": 8, "eligible": True, "p50_distance": 0.02, "p95_distance": 0.04}}

    # Impostor image with totally different layout orientation
    impostor_img = np.zeros((200, 200, 3), dtype=np.uint8)
    impostor_img[:, :100] = 255
    res = compute_deviation_score("AP Mart #1", impostor_img, indices=idx, calibration=cal)

    assert res["status"] == "ok"
    assert 0.0 <= res["deviation_score"] <= 1.0
    assert res["is_layout_anomalous"] is True


def test_cold_start_insufficient_data_rule():
    cal = {"NEW SHOP": {"count": 3, "eligible": False, "p50_distance": None, "p95_distance": None}}
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    res = compute_deviation_score("New Shop", dummy_img, indices={}, calibration=cal, min_receipts=5)

    assert res["status"] == "insufficient_data"
    assert res["deviation_score"] is None
    assert res["is_layout_anomalous"] is False