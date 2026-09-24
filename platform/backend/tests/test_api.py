import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app


client = TestClient(app)


def test_health():
    with client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_readiness_has_all_states():
    with client:
        payload = client.get("/api/v1/readiness").json()
        assert payload["status"] == "ready"
    assert payload["forecast_count"] == 37


def test_monitoring_contract():
    response = client.get("/api/v1/monitoring")
    assert response.status_code == 200
    payload = response.json()
    assert payload["validation"]["coverage_complete"] is True
    assert payload["evaluation"]["sample_size"] == 37
    assert payload["policy_study"]["policy"]["status"] == "candidate-for-shadow-validation"
    assert payload["transition_challengers"]["summaries"]["emergence"]["locked_audit"]["events"] == 3


def test_dashboard_is_research_mode_and_reconciles():
    with client:
        payload = client.get("/api/v1/dashboard").json()
        assert payload["metadata"]["research_mode"] is True
        assert payload["summary"]["total"] == 37
        assert sum(payload["summary"][key] for key in ("critical", "elevated", "watch", "low")) == 37


def test_state_profile():
    with client:
        response = client.get("/api/v1/states/FCT/profile")
        assert response.status_code == 200
        assert response.json()["state"]["state_name"] == "FCT"
