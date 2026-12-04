from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.metrics import router
from ml import metrics

app = FastAPI()
app.include_router(router)
client = TestClient(app)


def test_get_metrics():
    # Arrange
    expected = metrics.load_metrics()

    # Act
    response = client.get("/metrics")

    # Assert
    assert response.status_code == 200
    assert response.json() == expected


def test_metrics_missing_file(monkeypatch, tmp_path):
    # Arrange
    monkeypatch.setattr(
        metrics, "METRICS_PATH", tmp_path / "missing.json"
    )

    # Act
    response = client.get("/metrics")

    # Assert
    assert response.status_code == 500
    assert response.json()["detail"] == "Cannot load model metrics."