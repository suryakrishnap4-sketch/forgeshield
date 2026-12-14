from src.risk_explain import top_reasons
from src.risk_scorer import predict_risk_score


def test_risk_scorer_and_top_reasons():
    clean_receipt = {
        "rule_invalid_date": 0,
        "rule_future_date": 0,
        "rule_invalid_total": 0,
        "rule_fail_count": 0,
        "tamper_confidence": 0.08,
        "tamper_mask_area_ratio": 0.0,
        "tamper_max_prob": 0.12,
        "vendor_known": 1,
        "vendor_deviation_score": 0.15,
        "dup_tier1_exact": 0,
        "dup_tier2_phash_sim": 0.45,
        "dup_tier2_emb_sim": 0.62,
        "dup_tier3_changed_total": 0,
    }
    tampered_receipt = {
        **clean_receipt,
        "rule_future_date": 1,
        "rule_fail_count": 1,
        "tamper_confidence": 0.94,
        "tamper_mask_area_ratio": 0.06,
        "tamper_max_prob": 0.99,
        "vendor_deviation_score": 0.85,
    }

    p_clean = predict_risk_score(clean_receipt)
    p_tampered = predict_risk_score(tampered_receipt)
    assert 0.0 <= p_clean <= 1.0
    assert 0.0 <= p_tampered <= 1.0
    assert p_tampered > p_clean

    reasons = top_reasons(tampered_receipt, k=3)
    assert len(reasons) == 3
    assert all("reason" in r and "contribution" in r for r in reasons)