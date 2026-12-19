"""Phase 1 smoke tests for MVC skeleton, SQLite setup, routes, and datasets."""

import os
import sqlite3
import pandas as pd
import config
from app import create_app


def test_datasets_unchanged():
    """Verify both CSV files exist with expected dimensions."""
    crop_df = pd.read_csv(config.CROP_DATA_PATH)
    pak_df = pd.read_csv(config.PAK_CROPS_PATH)
    assert crop_df.shape == (2200, 8)
    assert pak_df.shape == (4202, 10)


def test_sqlite_tables_created(tmp_path):
    """Verify SQLite database initialises with all 3 required tables."""
    db_file = str(tmp_path / "test_smart_agri.db")
    create_app(db_path=db_file)

    assert os.path.exists(db_file)
    conn = sqlite3.connect(db_file)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"prediction_history", "training_runs", "dataset_info"}.issubset(tables)
        count = conn.execute("SELECT COUNT(*) FROM dataset_info").fetchone()[0]
        assert count == 2
    finally:
        conn.close()


def test_page_routes_and_static_files(tmp_path):
    """Verify all 7 page routes and key static assets return HTTP 200."""
    db_file = str(tmp_path / "test_routes.db")
    app = create_app(db_path=db_file)
    client = app.test_client()

    routes = [
        "/",
        "/crop-recommendation",
        "/yield-prediction",
        "/crop-clustering",
        "/model-comparison",
        "/history",
        "/dataset-info",
    ]
    for route in routes:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} failed with {resp.status_code}"

    for asset in ["/static/css/style.css", "/static/js/main.js"]:
        resp = client.get(asset)
        assert resp.status_code == 200, f"Static asset {asset} failed"
