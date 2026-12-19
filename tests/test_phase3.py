"""Phase 3 Flask API tests using Flask test client and isolated SQLite DB."""

import math
from app import create_app


def _make_client(tmp_path):
    db_file = str(tmp_path / "test_phase3.db")
    app = create_app(db_path=db_file)
    return app.test_client()


def test_crop_recommend_valid_and_invalid(tmp_path):
    """Test valid crop recommendation and 400 validation errors."""
    client = _make_client(tmp_path)

    valid_payload = {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 20.8,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.9,
    }
    resp = client.post("/api/crop/recommend", json=valid_payload)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True

    top_3 = body["data"]["top_3"]
    assert len(top_3) == 3
    assert len({item["crop"] for item in top_3}) == 3
    for item in top_3:
        assert 0.0 <= item["probability"] <= 1.0

    assert len(body["data"]["model_predictions"]) == 7

    # Missing field -> 400
    missing_payload = dict(valid_payload)
    del missing_payload["rainfall"]
    assert client.post("/api/crop/recommend", json=missing_payload).status_code == 400

    # Negative rainfall -> 400
    neg_rain = dict(valid_payload, rainfall=-5)
    assert client.post("/api/crop/recommend", json=neg_rain).status_code == 400

    # pH > 14 -> 400
    bad_ph = dict(valid_payload, ph=14.5)
    assert client.post("/api/crop/recommend", json=bad_ph).status_code == 400

    # Invalid JSON -> 400
    resp_bad_json = client.post(
        "/api/crop/recommend", data="not json", content_type="application/json"
    )
    assert resp_bad_json.status_code == 400


def test_yield_options_and_predict(tmp_path):
    """Test yield options, valid/future predictions, and invalid crop/group errors."""
    client = _make_client(tmp_path)

    opt_resp = client.get("/api/yield/options")
    assert opt_resp.status_code == 200
    opt_data = opt_resp.get_json()["data"]
    assert len(opt_data["crops"]) == 79

    # Valid historical prediction
    resp = client.post(
        "/api/yield/predict",
        json={
            "crop": "Wheat",
            "crop_group": "cereal",
            "year": 2023,
            "area_harvested_ha": 9000000,
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert math.isfinite(data["predicted_yield_kg_per_ha"])
    assert data["predicted_yield_kg_per_ha"] > 0
    assert len(data["model_predictions"]) == 6
    assert data["is_future_extrapolation"] is False

    # Future year (> 2024) -> 200 with extrapolation warning
    future_resp = client.post(
        "/api/yield/predict",
        json={
            "crop": "Wheat",
            "crop_group": "cereal",
            "year": 2028,
            "area_harvested_ha": 9000000,
        },
    )
    assert future_resp.status_code == 200
    future_data = future_resp.get_json()["data"]
    assert future_data["is_future_extrapolation"] is True
    assert "warning" in future_data

    # Unknown crop -> 400
    assert (
        client.post(
            "/api/yield/predict",
            json={
                "crop": "UnknownCrop",
                "crop_group": "cereal",
                "year": 2023,
                "area_harvested_ha": 1000,
            },
        ).status_code
        == 400
    )

    # Wrong crop/group pair -> 400
    assert (
        client.post(
            "/api/yield/predict",
            json={
                "crop": "Wheat",
                "crop_group": "fruit",
                "year": 2023,
                "area_harvested_ha": 1000,
            },
        ).status_code
        == 400
    )


def test_clustering_metrics_and_dataset_info(tmp_path):
    """Test clustering, dendrogram, model metrics, and dataset-info endpoints."""
    client = _make_client(tmp_path)

    clu_resp = client.get("/api/clustering/results")
    assert clu_resp.status_code == 200
    clu_data = clu_resp.get_json()["data"]
    assert clu_data["total_crops"] == 79
    assert len(clu_data["crop_assignments"]) == 79
    assert len(clu_data["cluster_summaries"]) == 3

    den_resp = client.get("/api/clustering/dendrogram")
    assert den_resp.status_code == 200
    den_data = den_resp.get_json()["data"]["dendrogram"]
    assert len(den_data["ivl"]) == 79
    assert len(den_data["icoord"]) == 78

    for endpoint in [
        "/api/crop/metrics",
        "/api/yield/metrics",
        "/api/models/classification",
        "/api/models/regression",
        "/api/models/clustering",
        "/api/dataset-info",
    ]:
        resp = client.get(endpoint)
        assert resp.status_code == 200, f"{endpoint} returned {resp.status_code}"
        assert resp.get_json()["success"] is True


def test_history_crud(tmp_path):
    """Test saving predictions to history, retrieving, deleting, and 404 handling."""
    client = _make_client(tmp_path)

    resp = client.post(
        "/api/crop/recommend",
        json={
            "N": 90,
            "P": 42,
            "K": 43,
            "temperature": 20.8,
            "humidity": 82.0,
            "ph": 6.5,
            "rainfall": 202.9,
        },
    )
    assert resp.status_code == 200
    history_id = resp.get_json()["data"]["history_id"]

    list_resp = client.get("/api/history")
    assert list_resp.status_code == 200
    records = list_resp.get_json()["data"]["records"]
    assert any(r["id"] == history_id for r in records)

    item_resp = client.get(f"/api/history/{history_id}")
    assert item_resp.status_code == 200
    assert item_resp.get_json()["data"]["id"] == history_id

    del_resp = client.delete(f"/api/history/{history_id}")
    assert del_resp.status_code == 200

    # Deleting again or non-existent ID -> 404
    assert client.delete(f"/api/history/{history_id}").status_code == 404
    assert client.get(f"/api/history/{history_id}").status_code == 404

    clear_resp = client.delete("/api/history/clear")
    assert clear_resp.status_code == 200
