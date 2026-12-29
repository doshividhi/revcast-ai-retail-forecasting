import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(warehouse):
    from revcast.api import app

    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["first_date"] == "2026-07-01"


def test_kpis_and_previous_period(client):
    k = client.get("/kpis", params={"start": "2026-09-01", "end": "2026-09-28"}).json()
    assert k["net_revenue"] == pytest.approx(k["gross_revenue"] - k["cancelled_revenue"], abs=0.01)
    assert k["previous_period"]["end"] == "2026-08-31"


def test_bad_dates_are_rejected(client):
    assert client.get("/kpis", params={"start": "2026-09-30", "end": "2026-09-01"}).status_code == 422
    assert client.get("/kpis", params={"start": "not-a-date"}).status_code == 422


def test_country_shares_are_of_the_total(client):
    rows = client.get("/countries", params={"n": 1}).json()
    assert len(rows) == 1 and rows[0]["share"] < 1


def test_trend_months_sum_to_total(client):
    months = client.get("/revenue/trend", params={"granularity": "month"}).json()
    k = client.get("/kpis").json()
    assert sum(m["net_revenue"] for m in months) == pytest.approx(k["net_revenue"], abs=0.05)


def test_data_quality_is_valid_json(client):
    assert client.get("/data-quality").status_code == 200


def test_forecast_endpoints_explain_what_to_run(client):
    r = client.get("/inventory")
    assert r.status_code == 503 and "revcast forecast" in r.json()["detail"]


def test_ask_without_key_is_503(client):
    r = client.post("/ask", json={"question": "What was revenue in September?"})
    assert r.status_code == 503


def test_chat_page_is_served(client):
    r = client.get("/chat")
    assert r.status_code == 200 and "AI Copilot" in r.text


def test_copilot_eval_missing_is_404(client):
    assert client.get("/copilot/eval").status_code == 404
