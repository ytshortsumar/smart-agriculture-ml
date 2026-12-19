"""Prediction history and dataset information service."""

import json
import pandas as pd
import config
from database.db import get_db_connection
from ml.data_loader import (
    CROP_FEATURES,
    CROP_TARGET,
    LEAKAGE_EXCLUDED_COLUMNS,
    REGRESSION_FEATURES,
    REGRESSION_TARGET,
)


def save_prediction(
    module, input_data, prediction_result, selected_model, db_path=None
):
    """Save a prediction record to SQLite prediction_history using parameterised SQL."""
    conn = get_db_connection(db_path)
    try:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history (module, input_data, prediction_result, selected_model)
            VALUES (?, ?, ?, ?)
            """,
            (
                module,
                json.dumps(input_data),
                json.dumps(prediction_result),
                selected_model,
            ),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def _format_history_row(row):
    """Convert a SQLite Row from prediction_history into a JSON-serialisable dict."""
    return {
        "id": row["id"],
        "module": row["module"],
        "input_data": json.loads(row["input_data"]),
        "prediction_result": json.loads(row["prediction_result"]),
        "selected_model": row["selected_model"],
        "created_at": row["created_at"],
    }


def get_history_list(limit=50, module=None, db_path=None):
    """Return latest prediction history records, optionally filtered by module."""
    conn = get_db_connection(db_path)
    try:
        if module:
            rows = conn.execute(
                """
                SELECT id, module, input_data, prediction_result, selected_model, created_at
                FROM prediction_history
                WHERE module = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (module, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, module, input_data, prediction_result, selected_model, created_at
                FROM prediction_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_format_history_row(r) for r in rows]
    finally:
        conn.close()


def get_history_by_id(record_id, db_path=None):
    """Return a single prediction history record by id, or None if not found."""
    conn = get_db_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT id, module, input_data, prediction_result, selected_model, created_at
            FROM prediction_history
            WHERE id = ?
            """,
            (record_id,),
        ).fetchone()
        return _format_history_row(row) if row else None
    finally:
        conn.close()


def delete_history_by_id(record_id, db_path=None):
    """Delete a prediction history record by id. Returns True if a row was deleted."""
    conn = get_db_connection(db_path)
    try:
        cursor = conn.execute(
            "DELETE FROM prediction_history WHERE id = ?", (record_id,)
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def clear_all_history(db_path=None):
    """Delete all records from prediction_history and return count deleted."""
    conn = get_db_connection(db_path)
    try:
        cursor = conn.execute("DELETE FROM prediction_history")
        conn.commit()
        return cursor.rowcount
    finally:
        conn.close()


def get_dataset_info_data():
    """Compute real metadata and limitations for both CSV datasets."""
    crop_df = pd.read_csv(config.CROP_DATA_PATH)
    pak_df = pd.read_csv(config.PAK_CROPS_PATH)

    return {
        "datasets": [
            {
                "filename": "crop_recommendation.csv",
                "rows": int(crop_df.shape[0]),
                "columns": int(crop_df.shape[1]),
                "column_names": crop_df.columns.tolist(),
                "features": CROP_FEATURES,
                "target": CROP_TARGET,
                "unique_crops": int(crop_df[CROP_TARGET].nunique()),
                "limitations": (
                    "Contains 22 crops (100 rows each) and does not include wheat or sugarcane. "
                    "Recommendations reflect learned dataset patterns only, not a certified agricultural advisory."
                ),
            },
            {
                "filename": "pak_crops.csv",
                "rows": int(pak_df.shape[0]),
                "columns": int(pak_df.shape[1]),
                "column_names": pak_df.columns.tolist(),
                "features": REGRESSION_FEATURES,
                "excluded_leakage_columns": LEAKAGE_EXCLUDED_COLUMNS,
                "target": REGRESSION_TARGET,
                "unique_crops": int(pak_df["crop"].nunique()),
                "unique_crop_groups": int(pak_df["crop_group"].nunique()),
                "year_range": {
                    "min": int(pak_df["year"].min()),
                    "max": int(pak_df["year"].max()),
                },
                "limitations": (
                    "National-level FAOSTAT data only (no province or district breakdown such as Sahiwal). "
                    "Future-year predictions beyond 2024 are extrapolations, and many weather/soil/irrigation factors are not included."
                ),
            },
        ]
    }
