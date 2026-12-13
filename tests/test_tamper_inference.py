from pathlib import Path
import cv2
import numpy as np
import pytest

from src.tamper_inference import predict_tamper


def test_predict_tamper_from_path_and_array():
    sample_path = sorted(Path("data/synthetic/images").glob("tampered_*.jpg"))[0]
    bgr = cv2.imread(str(sample_path))
    h, w = bgr.shape[:2]

    res_path = predict_tamper(sample_path)
    res_arr = predict_tamper(bgr)

    for res in (res_path, res_arr):
        assert 0.0 <= res["score"] <= 1.0
        assert isinstance(res["is_tampered"], bool)
        assert res["prob_map"].shape == (h, w)
        assert res["heatmap_overlay"].shape == (h, w, 3)
        assert res["heatmap_overlay"].dtype == np.uint8

    assert res_path["score"] == res_arr["score"]


def test_predict_tamper_invalid_input_raises():
    with pytest.raises(FileNotFoundError):
        predict_tamper("nonexistent_receipt_xyz.jpg")

    with pytest.raises(ValueError):
        predict_tamper(np.zeros((64, 64), dtype=np.uint8))