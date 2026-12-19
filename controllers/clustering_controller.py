"""Clustering API controller."""

from flask import Blueprint, jsonify
from services.clustering_service import get_clustering_dendrogram, get_clustering_results

clustering_bp = Blueprint("clustering", __name__, url_prefix="/api/clustering")


@clustering_bp.route("/results", methods=["GET"])
def clustering_results_route():
    """Return crop cluster assignments, summaries, and evaluation metrics."""
    try:
        data = get_clustering_results()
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

    return (
        jsonify(
            {
                "success": True,
                "message": "Clustering results loaded successfully.",
                "data": data,
            }
        ),
        200,
    )


@clustering_bp.route("/dendrogram", methods=["GET"])
def clustering_dendrogram_route():
    """Return dendrogram linkage coordinates and crop labels as JSON."""
    try:
        data = get_clustering_dendrogram()
    except FileNotFoundError as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Clustering dendrogram report is missing.",
                    "errors": {"artifact": str(exc)},
                }
            ),
            503,
        )

    return (
        jsonify(
            {
                "success": True,
                "message": "Clustering dendrogram loaded successfully.",
                "data": data,
            }
        ),
        200,
    )
