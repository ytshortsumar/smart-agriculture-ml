"""Crop yield prediction service using cached regression pipelines."""

import json
import math
import os
import joblib
import pandas as pd

import config
from ml.data_loader import REGRESSION_FEATURES
from services.history_service import save_prediction

_MODEL_KEYS = [
    "multiple_linear_regression",
    "knn_regressor",
    "decision_tree_regressor",
    "random_forest_regressor",
    "bagging_regressor",
    "adaboost_regressor",
]

_YIELD_MODELS_CACHE = {}
_YIELD_METRICS_CACHE = None
_YIELD_OPTIONS_CACHE = None
_CROP_AREA_RANGES_CACHE = None


def _load_crop_area_ranges():
    """Compute and cache historical min/max area_harvested_ha per crop from pak_crops.csv."""
    global _CROP_AREA_RANGES_CACHE
    if _CROP_AREA_RANGES_CACHE is not None:
        return _CROP_AREA_RANGES_CACHE

    df = pd.read_csv(config.PAK_CROPS_PATH, usecols=["crop", "area_harvested_ha"])
    grouped = df.groupby("crop")["area_harvested_ha"].agg(["min", "max"])
    _CROP_AREA_RANGES_CACHE = {
        crop: (float(row["min"]), float(row["max"])) for crop, row in grouped.iterrows()
    }
    return _CROP_AREA_RANGES_CACHE


def _load_yield_metrics():
    """Load and cache regression_metrics.json."""
    global _YIELD_METRICS_CACHE
    if _YIELD_METRICS_CACHE is not None:
        return _YIELD_METRICS_CACHE

    report_path = os.path.join(config.REPORTS_DIR, "regression_metrics.json")
    if not os.path.exists(report_path):
        raise FileNotFoundError(f"Missing report file: {report_path}")

    with open(report_path, "r", encoding="utf-8") as f:
        _YIELD_METRICS_CACHE = json.load(f)
    return _YIELD_METRICS_CACHE


def _load_yield_models():
    """Load and cache all 6 trained regression pipelines."""
    if len(_YIELD_MODELS_CACHE) == len(_MODEL_KEYS):
        return _YIELD_MODELS_CACHE

    for key in _MODEL_KEYS:
        if key not in _YIELD_MODELS_CACHE:
            model_path = os.path.join(config.REGRESSION_MODELS_DIR, f"{key}.pkl")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Missing model file: {model_path}")
            _YIELD_MODELS_CACHE[key] = joblib.load(model_path)

    return _YIELD_MODELS_CACHE


def get_yield_options():
    """Return sorted crop/crop_group pairs and unique crop groups from pak_crops.csv."""
    global _YIELD_OPTIONS_CACHE
    if _YIELD_OPTIONS_CACHE is not None:
        return _YIELD_OPTIONS_CACHE

    if not os.path.exists(config.PAK_CROPS_PATH):
        raise FileNotFoundError(f"Missing dataset file: {config.PAK_CROPS_PATH}")

    df = pd.read_csv(config.PAK_CROPS_PATH, usecols=["crop", "crop_group"])
    pairs_df = df.drop_duplicates().sort_values(["crop", "crop_group"])

    crops = [
        {"crop": row["crop"], "crop_group": row["crop_group"]}
        for _, row in pairs_df.iterrows()
    ]
    crop_groups = sorted(pairs_df["crop_group"].unique().tolist())
    crop_to_group = {item["crop"]: item["crop_group"] for item in crops}

    _YIELD_OPTIONS_CACHE = {
        "crops": crops,
        "crop_groups": crop_groups,
        "crop_to_group": crop_to_group,
    }
    return _YIELD_OPTIONS_CACHE


def validate_yield_input(payload):
    """Validate crop, crop_group, year, and area_harvested_ha against pak_crops.csv."""
    if not isinstance(payload, dict):
        return None, {"body": "Request body must be a JSON object."}

    options = get_yield_options()
    crop_to_group = options["crop_to_group"]
    valid_groups = set(options["crop_groups"])

    cleaned = {}
    errors = {}

    crop = payload.get("crop")
    crop_group = payload.get("crop_group")

    if not isinstance(crop, str) or not crop.strip():
        errors["crop"] = "crop is required."
    elif crop not in crop_to_group:
        errors["crop"] = (
            f"Unknown crop '{crop}'. Select a supported crop from pak_crops.csv."
        )
    else:
        cleaned["crop"] = crop

    if not isinstance(crop_group, str) or not crop_group.strip():
        errors["crop_group"] = "crop_group is required."
    elif crop_group not in valid_groups:
        errors["crop_group"] = f"Unknown crop_group '{crop_group}'."
    else:
        cleaned["crop_group"] = crop_group

    if "crop" in cleaned and "crop_group" in cleaned:
        expected_group = crop_to_group[cleaned["crop"]]
        if cleaned["crop_group"] != expected_group:
            errors["crop_group"] = (
                f"Crop '{cleaned['crop']}' belongs to group '{expected_group}', "
                f"not '{cleaned['crop_group']}'."
            )

    raw_year = payload.get("year")
    if raw_year is None or raw_year == "" or isinstance(raw_year, bool):
        errors["year"] = "year must be an integer between 1961 and 2035."
    else:
        try:
            if isinstance(raw_year, float) and not raw_year.is_integer():
                raise ValueError("Non-integer float")
            if isinstance(raw_year, str) and "." in raw_year:
                raise ValueError("Non-integer string")
            year_int = int(raw_year)
            if year_int < 1961 or year_int > 2035:
                errors["year"] = "year must be between 1961 and 2035."
            else:
                cleaned["year"] = year_int
        except (TypeError, ValueError):
            errors["year"] = "year must be an integer between 1961 and 2035."

    raw_area = payload.get("area_harvested_ha")
    if raw_area is None or raw_area == "" or isinstance(raw_area, bool):
        errors["area_harvested_ha"] = (
            "area_harvested_ha must be a number greater than 0."
        )
    else:
        try:
            area_val = float(raw_area)
            if not math.isfinite(area_val) or area_val <= 0:
                errors["area_harvested_ha"] = "area_harvested_ha must be greater than 0."
            else:
                cleaned["area_harvested_ha"] = area_val
        except (TypeError, ValueError):
            errors["area_harvested_ha"] = "area_harvested_ha must be a valid number."

    return cleaned, errors


def predict_yield(payload, db_path=None):
    """Predict crop yield (kg/ha) using all 6 saved regressors."""
    cleaned, errors = validate_yield_input(payload)
    if errors:
        return None, errors

    metrics = _load_yield_metrics()
    models = _load_yield_models()

    input_df = pd.DataFrame(
        [[cleaned[col] for col in REGRESSION_FEATURES]],
        columns=REGRESSION_FEATURES,
    )

    best_name = metrics["best_model_name"]

    model_predictions = {}
    for key in _MODEL_KEYS:
        display_name = metrics["models"][key]["name"]
        pred_val = round(float(models[key].predict(input_df)[0]), 2)
        model_predictions[display_name] = pred_val

    best_pred = model_predictions[best_name]
    is_future = cleaned["year"] > 2024

    warnings = []
    if is_future:
        warnings.append(
            "Year is after 2024 (beyond historical dataset range 1961-2024); "
            "this prediction is a future extrapolation estimate."
        )

    area_ranges = _load_crop_area_ranges()
    if cleaned["crop"] in area_ranges:
        min_area, max_area = area_ranges[cleaned["crop"]]
        if cleaned["area_harvested_ha"] < min_area or cleaned["area_harvested_ha"] > max_area:
            warnings.append(
                f"Area harvested ({cleaned['area_harvested_ha']:,.0f} ha) is outside the historical range "
                f"for {cleaned['crop']} ({min_area:,.0f} - {max_area:,.0f} ha)."
            )

    result = {
        "predicted_yield_kg_per_ha": best_pred,
        "model_predictions": model_predictions,
        "best_model": best_name,
        "is_future_extrapolation": is_future,
        "warnings": warnings,
    }
    if is_future:
        result["warning"] = warnings[0]

    history_id = save_prediction(
        module="regression",
        input_data=cleaned,
        prediction_result=result,
        selected_model=best_name,
        db_path=db_path,
    )
    result["history_id"] = history_id
    return result, None


def get_yield_metrics():
    """Return regression evaluation metrics from reports."""
    return _load_yield_metrics()
