"""Evaluation metrics and JSON report persistence helpers."""

import json
import os
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)


def evaluate_classifier(model, X_test, y_test):
    """Compute classification metrics and confusion matrix on test data."""
    y_pred = model.predict(X_test)
    labels = sorted(y_test.unique().tolist())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "class_labels": labels,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_regressor(model, X_test, y_test):
    """Compute MAE, MSE, RMSE, and R2 on regression test data."""
    y_pred = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def evaluate_clustering(scaled_features, cluster_labels):
    """Compute Silhouette Score and Davies-Bouldin Index for clustering."""
    return {
        "silhouette_score": round(
            float(silhouette_score(scaled_features, cluster_labels)), 4
        ),
        "davies_bouldin_index": round(
            float(davies_bouldin_score(scaled_features, cluster_labels)), 4
        ),
    }


def save_json_report(payload, filepath):
    """Save a dictionary as formatted JSON."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
