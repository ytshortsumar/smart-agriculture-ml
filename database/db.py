"""SQLite database helper functions with parameterised queries."""

import os
import sqlite3
import config


def get_db_connection(db_path=None):
    """Open and return a SQLite connection with row factory enabled."""
    target_path = db_path or config.DATABASE_PATH
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path=None):
    """Initialise the SQLite database tables from schema.sql."""
    conn = get_db_connection(db_path)
    try:
        with open(config.SCHEMA_PATH, "r", encoding="utf-8") as f:
            schema_sql = f.read()
        conn.executescript(schema_sql)
        conn.commit()
    finally:
        conn.close()


def seed_dataset_info(db_path=None):
    """Insert initial metadata for the two project datasets if not present."""
    datasets = [
        (
            "crop_recommendation.csv",
            2200,
            8,
            "Soil and weather features (N, P, K, temperature, humidity, pH, rainfall) for 22 crops (100 rows each).",
        ),
        (
            "pak_crops.csv",
            4202,
            10,
            "FAOSTAT national-level Pakistan crop statistics (1961-2024) covering 79 crops.",
        ),
    ]
    conn = get_db_connection(db_path)
    try:
        conn.executemany(
            """
            INSERT OR IGNORE INTO dataset_info (dataset_name, total_rows, total_columns, description)
            VALUES (?, ?, ?, ?)
            """,
            datasets,
        )
        conn.commit()
    finally:
        conn.close()
