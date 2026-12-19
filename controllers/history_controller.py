"""History, model comparison reports, and dataset info API controller."""

from flask import Blueprint, current_app, jsonify, request
from services.clustering_service import get_full_clustering_report
from services.crop_service import get_crop_metrics
from services.history_service import (
    clear_all_history,
    delete_history_by_id,
    get_dataset_info_data,
    get_history_by_id,
    get_history_list,
)
from services.yield_service import get_yield_metrics

history_bp = Blueprint("history", __name__, url_prefix="/api")


@history_bp.route("/models/classification", methods=["GET"])
def models_classification_route():
    """Return classification metrics report for model comparison."""
    try:
        data = get_crop_metrics()
    except FileNotFoundError as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Classification report is missing.",
                    "errors": {"artifact": str(exc)},
                }
            ),
            503,
        )
    return jsonify({"success": True, "message": "Classification report loaded.", "data": data}), 200


@history_bp.route("/models/regression", methods=["GET"])
def models_regression_route():
    """Return regression metrics report for model comparison."""
    try:
        data = get_yield_metrics()
    except FileNotFoundError as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Regression report is missing.",
                    "errors": {"artifact": str(exc)},
                }
            ),
            503,
        )
    return jsonify({"success": True, "message": "Regression report loaded.", "data": data}), 200


@history_bp.route("/models/clustering", methods=["GET"])
def models_clustering_route():
    """Return clustering metrics report for model comparison."""
    try:
        data = get_full_clustering_report()
    except FileNotFoundError as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Clustering report is missing.",
                    "errors": {"artifact": str(exc)},
                }
            ),
            503,
        )
    return jsonify({"success": True, "message": "Clustering report loaded.", "data": data}), 200


@history_bp.route("/history", methods=["GET"])
def list_history_route():
    """Return latest prediction history records."""
    limit_raw = request.args.get("limit", "50")
    module = request.args.get("module")
    try:
        limit = max(1, min(int(limit_raw), 200))
    except ValueError:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Invalid limit parameter.",
                    "errors": {"limit": "limit must be an integer."},
                }
            ),
            400,
        )

    db_path = current_app.config.get("DATABASE_PATH")
    records = get_history_list(limit=limit, module=module, db_path=db_path)
    return (
        jsonify(
            {
                "success": True,
                "message": "Prediction history loaded successfully.",
                "data": {"records": records, "count": len(records)},
            }
        ),
        200,
    )


@history_bp.route("/history/<int:record_id>", methods=["GET"])
def get_history_item_route(record_id):
    """Retrieve a single prediction history record by id."""
    db_path = current_app.config.get("DATABASE_PATH")
    record = get_history_by_id(record_id, db_path=db_path)
    if not record:
        return (
            jsonify(
                {
                    "success": False,
                    "message": f"History record {record_id} not found.",
                    "errors": {"id": "Record does not exist."},
                }
            ),
            404,
        )
    return (
        jsonify(
            {
                "success": True,
                "message": "History record loaded successfully.",
                "data": record,
            }
        ),
        200,
    )


@history_bp.route("/history/<int:record_id>", methods=["DELETE"])
def delete_history_item_route(record_id):
    """Delete a single prediction history record by id."""
    db_path = current_app.config.get("DATABASE_PATH")
    deleted = delete_history_by_id(record_id, db_path=db_path)
    if not deleted:
        return (
            jsonify(
                {
                    "success": False,
                    "message": f"History record {record_id} not found.",
                    "errors": {"id": "Record does not exist."},
                }
            ),
            404,
        )
    return (
        jsonify(
            {
                "success": True,
                "message": f"History record {record_id} deleted.",
                "data": {"deleted_id": record_id},
            }
        ),
        200,
    )


@history_bp.route("/history/clear", methods=["DELETE"])
def clear_history_route():
    """Delete all prediction history records."""
    db_path = current_app.config.get("DATABASE_PATH")
    deleted_count = clear_all_history(db_path=db_path)
    return (
        jsonify(
            {
                "success": True,
                "message": "All prediction history cleared.",
                "data": {"deleted_count": deleted_count},
            }
        ),
        200,
    )


@history_bp.route("/dataset-info", methods=["GET"])
def dataset_info_api_route():
    """Return real metadata and limitations for both CSV datasets."""
    try:
        data = get_dataset_info_data()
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
                "message": "Dataset information loaded successfully.",
                "data": data,
            }
        ),
        200,
    )
