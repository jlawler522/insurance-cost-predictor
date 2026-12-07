"""FastAPI server for insurance cost predictions.

Run from the project root:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs to try the endpoints.
"""
import logging
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query  # added Query
from pydantic import BaseModel, Field

from api.batch import router as batch_router
from api.metrics import router as metrics_router
from db.database import get_predictions, save_prediction  # added get_predictions

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "ml" / "model.pkl"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("insurance_api")

app = FastAPI(title="Insurance Cost Predictor")
app.include_router(metrics_router)
app.include_router(batch_router)


class PredictionInput(BaseModel):
    """One person's info. Ranges match the training data, so the model
    is never asked to predict for people unlike anyone it learned from."""
    age: int = Field(..., ge=18, le=64)
    sex: Literal["male", "female"]
    bmi: float = Field(..., ge=15, le=55)
    children: int = Field(..., ge=0, le=5)
    smoker: Literal["yes", "no"]
    region: Literal["northeast", "northwest", "southeast", "southwest"]


class PredictionOutput(BaseModel):
    predicted_charge: float


# shape of one saved prediction returned by /history
class PredictionRecord(BaseModel):
    """One saved prediction from the history table."""
    id: int
    created_at: str
    age: int
    sex: str
    bmi: float
    children: int
    smoker: str
    region: str
    predicted_charge: float


def load_model(path=MODEL_PATH):
    """Load the trained pipeline, or return None if the file is missing."""
    if not path.exists():
        logger.error("Model file not found at %s. Run: python -m ml.train", path)
        return None
    logger.info("Loaded model from %s", path)
    return joblib.load(path)


model = load_model()


@app.get("/health")
def health():
    """Quick check that the server is up and the model is loaded."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput):
    """Predict yearly medical insurance charges for one person and save it to history."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run: python -m ml.train")

    inputs = data.model_dump()
    try:
        prediction = round(float(model.predict(pd.DataFrame([inputs]))[0]), 2)
    except Exception:
        logger.exception("Prediction failed for %s", inputs)
        raise HTTPException(status_code=500, detail="Prediction failed")

    logger.info("Prediction %s -> %.2f", inputs, prediction)

    # Saving history should never block the user from getting their prediction.
    try:
        save_prediction(inputs, prediction)
    except Exception:
        logger.exception("Could not save prediction to the database")

    return {"predicted_charge": prediction}


# prediction history endpoint
@app.get("/history", response_model=list[PredictionRecord])
def history(limit: int = Query(default=20, ge=1, le=100)):
    """Return the most recent predictions, newest first."""
    try:
        rows = get_predictions(limit=limit)
    except Exception:
        logger.exception("Could not load prediction history")
        raise HTTPException(status_code=500, detail="Could not load prediction history")
    logger.info("Returned prediction history: rows=%d", len(rows))
    return rows