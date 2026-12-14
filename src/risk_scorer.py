import csv
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.extract_features import FEATURE_COLUMNS

MODEL_PATH = Path("models/risk_scorer.pkl")


def load_feature_matrix(csv_path: Path, feature_cols: List[str] = FEATURE_COLUMNS) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[c]) for c in feature_cols] for r in rows], dtype=np.float32)
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    return X, y, rows


def _make_base_gbdt():
    return GradientBoostingClassifier(
        n_estimators=100,
        max_depth=3,
        min_samples_leaf=1,
        max_features="sqrt",
        learning_rate=0.08,
        random_state=42,
    )


def train_and_calibrate_risk_scorer(
    val_csv: Path = Path("data/features_val.csv"),
    test_csv: Path = Path("data/features_test.csv"),
    out_model: Path = MODEL_PATH,
) -> dict:
    X_val, y_val, _ = load_feature_matrix(val_csv)
    X_test, y_test, _ = load_feature_matrix(test_csv)

    raw_model = _make_base_gbdt()
    raw_model.fit(X_val, y_val)

    n_pos = int((y_val == 1).sum())
    n_neg = int((y_val == 0).sum())
    n_splits = max(2, min(3, n_pos, n_neg))

    calibrated_model = CalibratedClassifierCV(estimator=_make_base_gbdt(), method="sigmoid", cv=n_splits)
    calibrated_model.fit(X_val, y_val)

    raw_probs = raw_model.predict_proba(X_test)[:, 1]
    cal_probs = calibrated_model.predict_proba(X_test)[:, 1]

    if float(np.std(cal_probs)) < 1e-3:
        calibrated_model = raw_model
        cal_probs = raw_probs

    metrics = {
        "raw_auroc": round(float(roc_auc_score(y_test, raw_probs)), 4),
        "calibrated_auroc": round(float(roc_auc_score(y_test, cal_probs)), 4),
        "raw_brier": round(float(brier_score_loss(y_test, raw_probs)), 4),
        "calibrated_brier": round(float(brier_score_loss(y_test, cal_probs)), 4),
    }

    out_model.parent.mkdir(parents=True, exist_ok=True)
    with open(out_model, "wb") as f:
        pickle.dump(
            {
                "raw_model": raw_model,
                "calibrated_model": calibrated_model,
                "feature_columns": FEATURE_COLUMNS,
                "baseline_means": X_val.mean(axis=0),
                "metrics": metrics,
            },
            f,
        )

    print("Risk Scorer Evaluation (Test Set):", metrics)
    return metrics


def predict_risk_score(feature_dict: dict, model_path: Path = MODEL_PATH) -> float:
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    cols = bundle["feature_columns"]
    x = np.array([[float(feature_dict.get(c, 0.0)) for c in cols]], dtype=np.float32)
    return float(bundle["calibrated_model"].predict_proba(x)[0, 1])


if __name__ == "__main__":
    train_and_calibrate_risk_scorer()