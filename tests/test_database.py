import sqlite3

import pytest

from db.database import count_predictions, get_predictions, save_prediction


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test_predictions.db"


@pytest.fixture
def inputs():
    return {"age": 35, "sex": "female", "bmi": 27.5, "children": 1,
            "smoker": "no", "region": "southeast"}


def test_save_creates_table_and_returns_id(db_path, inputs):
    assert not db_path.exists()
    assert save_prediction(inputs, 5101.11, db_path=db_path) == 1
    assert save_prediction(inputs, 6000.0, db_path=db_path) == 2
    assert count_predictions(db_path=db_path) == 2


def test_saved_row_matches_inputs(db_path, inputs):
    save_prediction(inputs, 5101.11, db_path=db_path)
    row = get_predictions(db_path=db_path)[0]
    assert {key: row[key] for key in inputs} == inputs
    assert row["predicted_charge"] == 5101.11
    assert row["created_at"]


def test_data_is_on_disk(db_path, inputs):
    save_prediction(inputs, 5101.11, db_path=db_path)
    # Read with a plain connection to prove the row was committed.
    with sqlite3.connect(db_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 1


def test_get_predictions_newest_first_with_limit(db_path, inputs):
    for age in (20, 40, 60):
        save_prediction({**inputs, "age": age}, age * 100, db_path=db_path)
    rows = get_predictions(limit=2, db_path=db_path)
    assert [row["age"] for row in rows] == [60, 40]


def test_numpy_float_is_accepted(db_path, inputs):
    # model.predict returns numpy floats; they should store as plain REAL.
    numpy = pytest.importorskip("numpy")
    save_prediction(inputs, numpy.float64(4321.5), db_path=db_path)
    assert get_predictions(db_path=db_path)[0]["predicted_charge"] == 4321.5


def test_missing_input_raises_and_saves_nothing(db_path, inputs):
    incomplete = {key: value for key, value in inputs.items() if key != "bmi"}
    with pytest.raises(KeyError, match="bmi"):
        save_prediction(incomplete, 5000.0, db_path=db_path)
    assert count_predictions(db_path=db_path) == 0
