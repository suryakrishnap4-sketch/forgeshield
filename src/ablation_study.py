from pathlib import Path
from typing import List

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.extract_features import FEATURE_COLUMNS
from src.risk_scorer import _make_base_gbdt, load_feature_matrix

LAYER_GROUPS = {
    "OCR Rule Checks": ["rule_invalid_date", "rule_future_date", "rule_invalid_total", "rule_fail_count"],
    "U-Net Tamper Localizer": ["tamper_confidence", "tamper_mask_area_ratio", "tamper_max_prob"],
    "Vendor Template Memory (DINOv2)": ["vendor_known", "vendor_deviation_score"],
    "Duplicate Detection (Tiers 1–3)": [
        "dup_tier1_exact",
        "dup_tier2_phash_sim",
        "dup_tier2_emb_sim",
        "dup_tier3_changed_total",
    ],
}


def run_ablation_study(
    val_csv: Path = Path("data/features_val.csv"),
    test_csv: Path = Path("data/features_test.csv"),
    out_md: Path = Path("docs/ablation_study.md"),
) -> List[dict]:
    configs = [("All Layers Combined (Full ForgeShield)", FEATURE_COLUMNS)]
    for layer_name, drop_cols in LAYER_GROUPS.items():
        kept = [c for c in FEATURE_COLUMNS if c not in drop_cols]
        configs.append((f"Without {layer_name}", kept))

    results = []
    full_auroc = None

    for config_name, cols in configs:
        X_val, y_val, _ = load_feature_matrix(val_csv, cols)
        X_test, y_test, _ = load_feature_matrix(test_csv, cols)

        n_pos = int((y_val == 1).sum())
        n_neg = int((y_val == 0).sum())
        n_splits = max(2, min(3, n_pos, n_neg))

        clf = CalibratedClassifierCV(estimator=_make_base_gbdt(), method="sigmoid", cv=n_splits)
        clf.fit(X_val, y_val)
        probs = clf.predict_proba(X_test)[:, 1]

        auroc = float(roc_auc_score(y_test, probs))
        pr_auc = float(average_precision_score(y_test, probs))
        brier = float(brier_score_loss(y_test, probs))

        if full_auroc is None:
            full_auroc = auroc
            delta = 0.0
        else:
            delta = auroc - full_auroc

        results.append({
            "config": config_name,
            "auroc": f"{auroc:.4f}",
            "delta_auroc": f"{delta:+.4f}",
            "pr_auc": f"{pr_auc:.4f}",
            "brier": f"{brier:.4f}",
        })

    md_lines = [
        "# Day 56: Multi-Signal Risk Scorer Ablation Study (`v0.7`)",
        "",
        "Evaluating each detection layer's contribution by removing one signal group at a time on the held-out test split:",
        "",
        "| Model Configuration | Test AUROC | Δ AUROC vs. Full | PR-AUC | Brier Score |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        md_lines.append(
            f"| {r['config']} | **{r['auroc']}** | {r['delta_auroc']} | {r['pr_auc']} | {r['brier']} |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print("Ablation Study Results:")
    for r in results:
        print(" ", r)
    return results


if __name__ == "__main__":
    run_ablation_study()