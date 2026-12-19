"""Yield prediction API controller."""

from flask import Blueprint, current_app, jsonify, request
from services.yield_service import get_yield_metrics, get_yield_options, predict_yield

yield_bp = Blueprint("yield", __name__, url_prefix="/api/yield")


@yield_bp.route("/options", methods=["GET"])
def yield_options_route():
    """Return sorted crops and crop groups from pak_crops.csv."""
    try:
        data = get_yield_options()
    except FileNotFoundError as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Dataset file is missing.",
                    "errors": {"artifact": str(exc)},
                }
            ),
            503,
        )

    return (
        jsonify(
            {
                "success": True,
                "message": "Yield options loaded successfully.",
                "data": data,
            }
        ),
        200,
    )


@yield_bp.route("/predict", methods=["POST"])
def predict_yield_route():
    """Validate yield inputs and return predictions from all 6 regressors."""
    payload = request.get_json(silent=True)
    if payload is None:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Invalid or missing JSON payload.",
                    "errors": {"body": "Request body must be valid JSON."},
                }
            ),
            400,
        )

    db_path = current_app.config.get("DATABASE_PATH")
    try:
        result, errors = predict_yield(payload, db_path=db_path)
    except FileNotFoundError as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Trained regression models or metrics are missing.",
                    "errors": {"artifact": str(exc)},
                }
            ),
            503,
        )

    if errors:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Validation failed for yield prediction input.",
                    "errors": errors,
                }
            ),
            400,
        )

    return (
        jsonify(
            {
                "success": True,
                "message": "Yield prediction generated successfully.",
                "data": result,
            }
        ),
        200,
    )


@yield_bp.route("/metrics", methods=["GET"])
def yield_metrics_route():
    """Return regression metrics from reports/regression_metrics.json."""
    try:
        data = get_yield_metrics()
    except FileNotFoundError as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Regression metrics report is missing.",
                    "errors": {"artifact": str(exc)},
                }
            ),
            503,
        )

    return (
        jsonify(
            {
                "success": True,
                "message": "Regression metrics loaded successfully.",
                "data": data,
            }
        ),
        200,
    )
