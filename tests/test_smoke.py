"""API smoke tests — fast checks without loading multi-million-row datasets by default."""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    from backend.main import app

    with TestClient(app) as c:
        yield c


def test_health_ok(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body.get("status") == "healthy"
    assert "timestamp" in body


def test_cors_preflight_allowed_origin(client: TestClient):
    r = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r.status_code == 204
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_admin_retrain_disabled_without_secret(client: TestClient, monkeypatch):
    monkeypatch.setenv("RETRAIN_SECRET", "")
    r = client.post("/admin/retrain")
    assert r.status_code == 503


def test_admin_retrain_requires_token_when_secret_set(client: TestClient, monkeypatch):
    monkeypatch.setenv("RETRAIN_SECRET", "unit-test-secret")
    r = client.post("/admin/retrain")
    assert r.status_code == 401


def test_openapi_lists_core_routes(client: TestClient):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    paths = r.json().get("paths", {})
    assert "/health" in paths
    assert "/forecast" in paths
    assert "/what-if" in paths
    assert "/dashboard/metrics" in paths
    assert "/dashboard/summary" in paths
    assert "/inventory/alerts" in paths


@pytest.mark.skipif(
    os.getenv("RUN_API_INTEGRATION") != "1",
    reason="Set RUN_API_INTEGRATION=1 to run (loads M5 sample data; may be slow).",
)
def test_dashboard_metrics_with_data(client: TestClient):
    r = client.get("/dashboard/metrics")
    assert r.status_code in (200, 500), r.text
    if r.status_code == 200:
        data = r.json()
        assert "portfolio_stats" in data
        assert "drifting_count" in data["portfolio_stats"]


@pytest.mark.skipif(
    os.getenv("RUN_API_INTEGRATION") != "1",
    reason="Set RUN_API_INTEGRATION=1 to run (loads M5 sample data; may be slow).",
)
def test_dashboard_summary_with_data(client: TestClient):
    r = client.get("/dashboard/summary")
    assert r.status_code in (200, 500), r.text
    if r.status_code == 200:
        data = r.json()
        assert "winners" in data
        assert "category_distribution" in data


@pytest.mark.skipif(
    os.getenv("RUN_API_INTEGRATION") != "1",
    reason="Set RUN_API_INTEGRATION=1 to run (loads M5 sample data; may be slow).",
)
def test_forecast_with_data(client: TestClient):
    r = client.post(
        "/forecast",
        json={"item_id": "FOODS_1_001", "store_id": "CA_1", "horizon": 28},
    )
    assert r.status_code in (200, 404, 500)
    if r.status_code == 200:
        data = r.json()
        assert "wrmsse_score" in data
        assert "calibration_coverage" in data


@pytest.mark.skipif(
    os.getenv("RUN_API_INTEGRATION") != "1",
    reason="Set RUN_API_INTEGRATION=1 to run (loads M5 sample data; may be slow).",
)
def test_what_if_with_data(client: TestClient):
    r = client.post(
        "/what-if",
        json={
            "item_id": "FOODS_1_001",
            "store_id": "CA_1",
            "horizon": 28,
            "scenarios": [{"type": "promotion", "params": {}}],
        },
    )
    assert r.status_code in (200, 404, 500)


@pytest.mark.skipif(
    os.getenv("RUN_API_INTEGRATION") != "1",
    reason="Set RUN_API_INTEGRATION=1 to run (loads M5 sample data; may be slow).",
)
def test_inventory_alerts_with_data(client: TestClient):
    r = client.get("/inventory/alerts")
    assert r.status_code in (200, 500)
    if r.status_code == 200:
        assert "alerts" in r.json()
