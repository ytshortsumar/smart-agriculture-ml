"""Crop clustering service using cached clustering report artifacts."""

import json
import os
import config

_CLUSTERING_REPORT_CACHE = None


def _load_clustering_report():
    """Load and cache clustering_metrics.json."""
    global _CLUSTERING_REPORT_CACHE
    if _CLUSTERING_REPORT_CACHE is not None:
        return _CLUSTERING_REPORT_CACHE

    report_path = os.path.join(config.REPORTS_DIR, "clustering_metrics.json")
    if not os.path.exists(report_path):
        raise FileNotFoundError(f"Missing report file: {report_path}")

    with open(report_path, "r", encoding="utf-8") as f:
        _CLUSTERING_REPORT_CACHE = json.load(f)
    return _CLUSTERING_REPORT_CACHE


def get_clustering_results():
    """Return cluster assignments, summaries, Silhouette Score, and Davies-Bouldin Index."""
    report = _load_clustering_report()
    return {
        "algorithm": report["algorithm"],
        "n_clusters": report["n_clusters"],
        "total_crops": report["total_crops"],
        "features": report["features"],
        "log_transform_note": report["log_transform_note"],
        "metrics": report["metrics"],
        "cluster_summaries": report["cluster_summaries"],
        "crop_assignments": report["crop_assignments"],
    }


def get_clustering_dendrogram():
    """Return dendrogram linkage coordinates and crop labels as JSON."""
    report = _load_clustering_report()
    return {
        "algorithm": report["algorithm"],
        "total_crops": report["total_crops"],
        "dendrogram": report["dendrogram"],
    }


def get_full_clustering_report():
    """Return full clustering report for model comparison."""
    return _load_clustering_report()
