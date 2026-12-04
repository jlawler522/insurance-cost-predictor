from fastapi.testclient import TestClient

import api.main as main

FAKE_ROW = {"id": 1, "created_at": "2026-12-04T10:00:00+00:00", "age": 30,
            "sex": "female", "bmi": 25.0, "children": 1, "smoker": "no",
            "region": "northeast", "predicted_charge": 5000.0}


def test_history_returns_rows(monkeypatch):
    monkeypatch.setattr(main, "get_predictions", lambda limit: [FAKE_ROW])
    client = TestClient(main.app)
    response = client.get("/history", params={"limit": 5})
    assert response.status_code == 200
    assert response.json() == [FAKE_ROW]


def test_history_rejects_zero_limit():
    client = TestClient(main.app)
    response = client.get("/history", params={"limit": 0})
    assert response.status_code == 422