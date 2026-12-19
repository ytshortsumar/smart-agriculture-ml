"""Phase 2 tests for ML training, saved artifacts, leakage prevention, and predictions."""

import json
import math
import os
import joblib
import pandas as pd

import config
from ml.classification import get_top_k_predictions
from ml.data_loader import (
    CROP_FEATURES,
    LEAKAGE_EXCLUDED_COLUMNS,
    REGRESSION_FEATURES,
)


def test_saved_classification_models_and_top3():
    """Verify all 7 classifiers load, predict, and produce 3 unique top-3 crops."""
    model_keys = [
        "knn",
        "decision_tree",
        "naive_bayes",
        "logistic_regression",
        "random_forest",
        "bagging",
        "adaboost",
    ]
    sample = pd.DataFrame(
        [[90, 42, 43, 20.8, 82.0, 6.5, 202.9]], columns=CROP_FEATURES
    )

    for key in model_keys:
        path = os.path.join(config.CLASSIFICATION_MODELS_DIR, f"{key}.pkl")
        assert os.path.exists(path), f"Missing classifier artifact: {path}"
        model = joblib.load(path)
        pred = model.predict(sample)
        assert len(pred) == 1
        probs = model.predict_proba(sample)
        assert probs.shape[0] == 1
        top3 = get_top_k_predictions(model, sample, k=3)
        assert len(top3) == 3
        crops = [item["crop"] for item in top3]
        assert len(set(crops)) == 3


def test_saved_regression_models_and_no_leakage():
    """Verify all 6 regressors load, predict finite numbers, and exclude leakage columns."""
    assert REGRESSION_FEATURES == ["crop", "crop_group", "year", "area_harvested_ha"]
    for col in LEAKAGE_EXCLUDED_COLUMNS:
        assert col not in REGRESSION_FEATURES

    report_path = os.path.join(config.REPORTS_DIR, "regression_metrics.json")
    assert os.path.exists(report_path)
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    assert report["features"] == REGRESSION_FEATURES
    for col in LEAKAGE_EXCLUDED_COLUMNS:
        assert col not in report["features"]

    model_keys = [
        "multiple_linear_regression",
        "knn_regressor",
        "decision_tree_regressor",
        "random_forest_regressor",
        "bagging_regressor",
        "adaboost_regressor",
    ]
    sample = pd.DataFrame(
        [["Wheat", "cereal", 2023, 9000000.0]], columns=REGRESSION_FEATURES
    )

    for key in model_keys:
        path = os.path.join(config.REGRESSION_MODELS_DIR, f"{key}.pkl")
        assert os.path.exists(path), f"Missing regressor artifact: {path}"
        model = joblib.load(path)
        pred = float(model.predict(sample)[0])
        assert math.isfinite(pred)


def test_clustering_assignments_and_dendrogram():
    """Verify clustering assigns a cluster to every crop and saves dendrogram data."""
    model_path = os.path.join(
        config.CLUSTERING_MODELS_DIR, "hierarchical_clustering.pkl"
    )
    report_path = os.path.join(config.REPORTS_DIR, "clustering_metrics.json")
    assert os.path.exists(model_path)
    assert os.path.exists(report_path)

    bundle = joblib.load(model_path)
    assert len(bundle["assignments"]) == 79

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    assert report["total_crops"] == 79
    assert len(report["crop_assignments"]) == 79
    assert "icoord" in report["dendrogram"]
    assert "dcoord" in report["dendrogram"]
    assert len(report["dendrogram"]["ivl"]) == 79
