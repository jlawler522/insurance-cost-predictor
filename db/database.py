"""SQLite storage for prediction history.

Usage from the API, after each prediction:
    from db.database import save_prediction
    save_prediction(inputs, predicted_charge)

`inputs` is a dict with age, sex, bmi, children, smoker and region.
The database file and table are created automatically on first use.
"""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "db" / "predictions.db"

INPUT_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    age INTEGER NOT NULL,
    sex TEXT NOT NULL,
    bmi REAL NOT NULL,
    children INTEGER NOT NULL,
    smoker TEXT NOT NULL,
    region TEXT NOT NULL,
    predicted_charge REAL NOT NULL
)
"""


def get_connection(db_path=DB_PATH):
    """Open the database, creating the file and the predictions table if needed."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute(CREATE_TABLE)
    return connection


def save_prediction(inputs, predicted_charge, db_path=DB_PATH):
    """Store one prediction and return its new id.

    Raises KeyError if `inputs` is missing any of INPUT_COLUMNS.
    """
    missing = [column for column in INPUT_COLUMNS if column not in inputs]
    if missing:
        raise KeyError(f"inputs is missing: {missing}")

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    values = [inputs[column] for column in INPUT_COLUMNS]
    connection = get_connection(db_path)
    try:
        with connection:
            cursor = connection.execute(
                f"""
                INSERT INTO predictions (created_at, {", ".join(INPUT_COLUMNS)}, predicted_charge)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [created_at, *values, float(predicted_charge)],
            )
        return cursor.lastrowid
    finally:
        connection.close()


def get_predictions(limit=20, db_path=DB_PATH):
    """Return the most recent predictions as dicts, newest first."""
    connection = get_connection(db_path)
    try:
        rows = connection.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", [limit]
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def count_predictions(db_path=DB_PATH):
    """Return how many predictions are stored."""
    connection = get_connection(db_path)
    try:
        return connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    finally:
        connection.close()
