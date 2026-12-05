from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.batch import router

app = FastAPI()
app.include_router(router)
client = TestClient(app)

def make_row(**changes):
    row = {
        "age": 30, "sex": "male", "bmi": 28.5,
        "children": 1, "smoker": "no", "region": "northeast",
    }
    row.update(changes)
    return row


def test_valid_rows():
    rows = [make_row(), make_row(age=45, sex="female", smoker="yes")]

    response = client.post("/predict/batch", json={"rows": rows})

    assert response.status_code == 200
    body = response.json()
    assert body["predicted"] == 2
    assert body["failed"] == 0
    assert len(body["results"]) == 2
    assert body["results"][0]["predicted_charge"] > 0


def test_bad_row_is_rejected():
    rows = [make_row(), make_row(age=12)]

    response = client.post("/predict/batch", json={"rows": rows})

    body = response.json()
    assert body["predicted"] == 1
    assert body["failed"] == 1
    assert body["errors"][0]["row"] == 2
    assert body["errors"][0]["errors"][0].startswith("age")


def test_messy_text_cleaned():
    rows = [make_row(sex=" Male ", smoker="NO", region="NorthEast")]

    response = client.post("/predict/batch", json={"rows": rows})

    body = response.json()
    assert body["predicted"] == 1
    assert body["results"][0]["sex"] == "male"
    assert body["results"][0]["region"] == "northeast"


def test_empty_batch():
    response = client.post("/predict/batch", json={"rows": []})

    assert response.status_code == 422

