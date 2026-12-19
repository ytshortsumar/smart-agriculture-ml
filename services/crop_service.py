"""Crop recommendation service using cached classification pipelines."""

import json
import math
import os
import joblib
import pandas as pd

import config
from ml.classification import get_top_k_predictions
from ml.data_loader import CROP_FEATURES
from services.history_service import save_prediction

_MODEL_KEYS = [
    "knn",
    "decision_tree",
    "naive_bayes",
    "logistic_regression",
    "random_forest",
    "bagging",
    "adaboost",
]

_CROP_MODELS_CACHE = {}
_CROP_METRICS_CACHE = None
_CROP_RANGES_CACHE = None


def _load_crop_feature_ranges():
    """Compute and cache real min/max bounds for each feature from crop_recommendation.csv."""
    global _CROP_RANGES_CACHE
    if _CROP_RANGES_CACHE is not None:
        return _CROP_RANGES_CACHE

    df = pd.read_csv(config.CROP_DATA_PATH, usecols=CROP_FEATURES)
    _CROP_RANGES_CACHE = {
        col: (float(df[col].min()), float(df[col].max())) for col in CROP_FEATURES
    }
    return _CROP_RANGES_CACHE


def _load_crop_metrics():
    """Load and cache classification_metrics.json."""
    global _CROP_METRICS_CACHE
    if _CROP_METRICS_CACHE is not None:
        return _CROP_METRICS_CACHE

    report_path = os.path.join(config.REPORTS_DIR, "classification_metrics.json")
    if not os.path.exists(report_path):
        raise FileNotFoundError(f"Missing report file: {report_path}")

    with open(report_path, "r", encoding="utf-8") as f:
        _CROP_METRICS_CACHE = json.load(f)
    return _CROP_METRICS_CACHE


def _load_crop_models():
    """Load and cache all 7 trained classification pipelines."""
    if len(_CROP_MODELS_CACHE) == len(_MODEL_KEYS):
        return _CROP_MODELS_CACHE

    for key in _MODEL_KEYS:
        if key not in _CROP_MODELS_CACHE:
            model_path = os.path.join(config.CLASSIFICATION_MODELS_DIR, f"{key}.pkl")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Missing model file: {model_path}")
            _CROP_MODELS_CACHE[key] = joblib.load(model_path)

    return _CROP_MODELS_CACHE


def validate_crop_input(payload):
    """Validate 7 soil and weather inputs for crop recommendation."""
    if not isinstance(payload, dict):
        return None, {"body": "Request body must be a JSON object."}

    rules = {
        "N": (0.0, None, "Nitrogen (N) must be >= 0."),
        "P": (0.0, None, "Phosphorus (P) must be >= 0."),
        "K": (0.0, None, "Potassium (K) must be >= 0."),
        "temperature": (-10.0, 60.0, "Temperature must be between -10 and 60."),
        "humidity": (0.0, 100.0, "Humidity must be between 0 and 100."),
        "ph": (0.0, 14.0, "Soil pH must be between 0 and 14."),
        "rainfall": (0.0, None, "Rainfall must be >= 0."),
    }

    cleaned = {}
    errors = {}

    for field, (min_val, max_val, range_msg) in rules.items():
        if field not in payload or payload[field] is None or payload[field] == "":
            errors[field] = f"{field} is required."
            continue

        raw_val = payload[field]
        if isinstance(raw_val, bool):
            errors[field] = f"{field} must be a number."
            continue

        try:
            num = float(raw_val)
        except (TypeError, ValueError):
            errors[field] = f"{field} must be a valid number."
            continue

        if not math.isfinite(num):
            errors[field] = f"{field} must be a finite number."
            continue

        if min_val is not None and num < min_val:
            errors[field] = range_msg
            continue
        if max_val is not None and num > max_val:
            errors[field] = range_msg
            continue

        cleaned[field] = num

    return cleaned, errors


def recommend_crop(payload, db_path=None):
    """Generate top-3 crop recommendations and all 7 classifier predictions."""
    cleaned, errors = validate_crop_input(payload)
    if errors:
        return None, errors

    metrics = _load_crop_metrics()
    models = _load_crop_models()

    input_df = pd.DataFrame(
        [[cleaned[col] for col in CROP_FEATURES]], columns=CROP_FEATURES
    )

    best_key = metrics["best_model_key"]
    best_name = metrics["best_model_name"]
    best_model = models[best_key]

    top_3 = get_top_k_predictions(best_model, input_df, k=3)

    model_predictions = {}
    for key in _MODEL_KEYS:
        display_name = metrics["models"][key]["name"]
        if key == best_key:
            # Ensure best model row always matches Rank #1 from deterministic predict_proba ranking
            model_predictions[display_name] = top_3[0]["crop"]
        else:
            model_predictions[display_name] = str(models[key].predict(input_df)[0])

    ranges = _load_crop_feature_ranges()
    out_of_range = [
        f"{col} ({cleaned[col]} outside {ranges[col][0]:.2f}-{ranges[col][1]:.2f})"
        for col in CROP_FEATURES
        if cleaned[col] < ranges[col][0] or cleaned[col] > ranges[col][1]
    ]
    warnings = []
    if out_of_range:
        warnings.append(
            "Some inputs are outside the training data range ("
            + ", ".join(out_of_range)
            + "), so this recommendation is less reliable."
        )

    result = {
        "top_3": top_3,
        "model_predictions": model_predictions,
        "best_model": best_name,
        "warnings": warnings,
    }

    history_id = save_prediction(
        module="classification",
        input_data=cleaned,
        prediction_result=result,
        selected_model=best_name,
        db_path=db_path,
    )
    result["history_id"] = history_id
    return result, None


def get_crop_metrics():
    """Return classification evaluation metrics from reports."""
    return _load_crop_metrics()
