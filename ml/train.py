"""Train and compare models for insurance cost prediction.

Run from the project root:
    python -m ml.train

Outputs:
    ml/model.pkl     - the best model (preprocessing + model in one pipeline)
    ml/metrics.json  - test-set scores for every model
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "insurance.csv"
MODEL_PATH = ROOT / "ml" / "model.pkl"
METRICS_PATH = ROOT / "ml" / "metrics.json"

NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "charges"


def load_data(path=DATA_PATH):
    """Load the dataset and drop exact duplicate rows."""
    df = pd.read_csv(path)
    return df.drop_duplicates().reset_index(drop=True)


def build_models():
    """Return each candidate model wrapped in its own preprocessing pipeline."""
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    candidates = {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, random_state=42
        ),
    }
    return {
        name: Pipeline([("preprocess", clone(preprocess)), ("model", model)])
        for name, model in candidates.items()
    }


def evaluate(model, X_test, y_test):
    """Score a fitted model on the test set."""
    pred = model.predict(X_test)
    return {
        "mae": round(float(mean_absolute_error(y_test, pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_test, pred)), 2),
        "r2": round(float(r2_score(y_test, pred)), 4),
    }


def main():
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results, fitted = {}, {}
    for name, pipe in build_models().items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        r = results[name]
        print(f"{name:<18} MAE ${r['mae']:>9,.2f}   RMSE ${r['rmse']:>9,.2f}   R2 {r['r2']:.3f}")

    best = min(results, key=lambda name: results[name]["mae"])
    joblib.dump(fitted[best], MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "best_model": best,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "results": results,
    }, indent=2))
    print(f"\nBest model: {best} -> saved to {MODEL_PATH.name}, scores in {METRICS_PATH.name}")


if __name__ == "__main__":
    main()
