"""Crop recommendation API controller."""

from flask import Blueprint, current_app, jsonify, request
from services.crop_service import get_crop_metrics, recommend_crop

crop_bp = Blueprint("crop", __name__, url_prefix="/api/crop")


@crop_bp.route("/recommend", methods=["POST"])
def recommend_crop_route():
    """Validate 7 soil/weather inputs and return top-3 and all 7 classifier predictions."""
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
        result, errors = recommend_crop(payload, db_path=db_path)
    except FileNotFoundError as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Trained classification models or metrics are missing.",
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
                    "message": "Validation failed for crop recommendation input.",
                    "errors": errors,
                }
            ),
            400,
        )

    return (
        jsonify(
            {
                "success": True,
                "message": "Crop recommendation generated successfully.",
                "data": result,
            }
        ),
        200,
    )


@crop_bp.route("/metrics", methods=["GET"])
def crop_metrics_route():
    """Return classification metrics from reports/classification_metrics.json."""
    try:
        data = get_crop_metrics()
    except FileNotFoundError as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Classification metrics report is missing.",
                    "errors": {"artifact": str(exc)},
                }
            ),
            503,
        )

    return (
        jsonify(
            {
                "success": True,
                "message": "Classification metrics loaded successfully.",
                "data": data,
            }
        ),
        200,
    )
