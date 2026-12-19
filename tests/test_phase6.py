"""Phase 6 final tests for tie consistency, range warnings, edge cases, and favicon."""

from app import create_app


def _make_client(tmp_path):
    db_file = str(tmp_path / "test_phase6.db")
    app = create_app(db_path=db_file)
    return app.test_client()


def test_crop_tie_consistency_and_range_warning(tmp_path):
    """Best model row in model_predictions must match top_3[0], and out-of-range inputs warn."""
    client = _make_client(tmp_path)

    # In-range sample
    resp_ok = client.post(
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
    assert resp_ok.status_code == 200
    d_ok = resp_ok.get_json()["data"]
    assert d_ok["model_predictions"][d_ok["best_model"]] == d_ok["top_3"][0]["crop"]
    assert d_ok["warnings"] == []

    # Out-of-range sample (N=500, rainfall=1000)
    resp_warn = client.post(
        "/api/crop/recommend",
        json={
            "N": 500,
            "P": 42,
            "K": 43,
            "temperature": 20.8,
            "humidity": 82.0,
            "ph": 6.5,
            "rainfall": 1000.0,
        },
    )
    assert resp_warn.status_code == 200
    d_warn = resp_warn.get_json()["data"]
    assert d_warn["model_predictions"][d_warn["best_model"]] == d_warn["top_3"][0]["crop"]
    assert len(d_warn["warnings"]) == 1
    assert "N" in d_warn["warnings"][0]
    assert "rainfall" in d_warn["warnings"][0]


def test_yield_area_range_warning_and_edge_cases(tmp_path):
    """Verify area range warning and all required 400/404 edge cases."""
    client = _make_client(tmp_path)

    # Out-of-range area for Wheat + future year 2030
    resp = client.post(
        "/api/yield/predict",
        json={
            "crop": "Wheat",
            "crop_group": "cereal",
            "year": 2030,
            "area_harvested_ha": 100,
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["is_future_extrapolation"] is True
    assert len(data["warnings"]) == 2

    # Edge cases -> 400
    assert client.post("/api/crop/recommend", json={}).status_code == 400
    assert (
        client.post(
            "/api/crop/recommend", data="{bad", content_type="application/json"
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/crop/recommend",
            json={
                "N": 90,
                "P": 42,
                "K": 43,
                "temperature": 20.8,
                "humidity": 82,
                "ph": 15,
                "rainfall": 200,
            },
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/yield/predict",
            json={
                "crop": "Wheat",
                "crop_group": "cereal",
                "year": 2023,
                "area_harvested_ha": 0,
            },
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/yield/predict",
            json={
                "crop": "FakeCrop",
                "crop_group": "cereal",
                "year": 2023,
                "area_harvested_ha": 1000,
            },
        ).status_code
        == 400
    )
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

    # Non-existent history ID -> 404
    assert client.delete("/api/history/999999").status_code == 404


def test_all_pages_and_favicon_200(tmp_path):
    """Verify all 7 pages and /favicon.ico return HTTP 200."""
    client = _make_client(tmp_path)
    for route in [
        "/",
        "/crop-recommendation",
        "/yield-prediction",
        "/crop-clustering",
        "/model-comparison",
        "/history",
        "/dataset-info",
        "/favicon.ico",
    ]:
        assert client.get(route).status_code == 200
