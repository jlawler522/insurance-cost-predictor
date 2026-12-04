import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "ml" / "metrics.json"


def load_metrics():
    """Load the saved model performance metrics."""
    with open(METRICS_PATH, "r") as file:
        return json.load(file)