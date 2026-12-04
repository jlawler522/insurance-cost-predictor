"""Tests for the /predict endpoint (Jake - feature/prediction)."""
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

VALID_INPUT = {
    "age": 30,
    "sex": "male",
    "bmi": 28.5,
    "children": 1,
    "smoker": "no",
    "region": "northeast",
}


def test_health_reports_model_loaded():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["model_loaded"] is True


def test_predict_valid_input_returns_positive_charge():
    resp = client.post("/predict", json=VALID_INPUT)
    assert resp.status_code == 200
    assert resp.json()["predicted_charge"] > 0


def test_smoker_predicted_higher_than_non_smoker():
    non_smoker = client.post("/predict", json=VALID_INPUT).json()["predicted_charge"]
    smoker = client.post("/predict", json={**VALID_INPUT, "smoker": "yes"}).json()["predicted_charge"]
    assert smoker > non_smoker


def test_predict_rejects_age_out_of_range():
    resp = client.post("/predict", json={**VALID_INPUT, "age": 5})
    assert resp.status_code == 422


def test_predict_rejects_invalid_category():
    resp = client.post("/predict", json={**VALID_INPUT, "smoker": "maybe"})
    assert resp.status_code == 422


def test_predict_rejects_missing_field():
    incomplete = {k: v for k, v in VALID_INPUT.items() if k != "bmi"}
    resp = client.post("/predict", json=incomplete)
    assert resp.status_code == 422
