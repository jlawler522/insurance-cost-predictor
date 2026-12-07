"""Batch Prediction endpoint (feature/batch-prediction)"""

import logging

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_ROWS = 1000
TEXT_FIELDS = ["sex", "smoker", "region"]

class BatchInput(BaseModel):
    """A list of row, each one person's info. Rows are checked one at a time in the endpoint, 
    so a bad row is reported instead of rejecting the whole request.
    """
    rows: list[dict] = Field(..., min_length=1, max_length=MAX_ROWS)


def clean_row(row):
    """Trim spaces and lowercase the text fields, so 'Male' and 'YES' are treated the same as 'male' and 'yes'."""
    cleaned = {}
    for key, value in row.items():
        if isinstance(value, str):
            value = value.strip()
            if key in TEXT_FIELDS:
                value = value.lower()
        cleaned[key] = value 
    return cleaned
    
def validate_rows(rows, rules):
    """Check each row with the same rules as /predict. Returns two lists: good rows and bad rows"""
    good_rows = []
    bad_rows = []
    row_number = 0

    for row in rows:
        row_number = row_number + 1
        row = clean_row(row)

        try:
            checked = rules.model_validate(row)
        except ValidationError as error:
            problems = []
            for problem in error.errors():
                field = problem["loc"][0]
                problems.append(f"{field}: {problem['msg']}")
            bad_rows.append({"row": row_number, "errors": problems})
            continue

        good_rows.append({"row": row_number, "data": checked.model_dump()})

    return good_rows, bad_rows

@router.post("/predict/batch")
def batch_predict(data: BatchInput):
    """Predict yearly medial insurance charges for every valid row."""
    # Imported here instead of at the top so there's no circular import
    # once api/main.py imports this router
    from api import main
    
    if main.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    good_rows, bad_rows = validate_rows(data.rows, main.PredictionInput)

    results = []
    if good_rows:
        people = []
        for good in good_rows:
            people.append(good["data"])

        try: 
            predictions = main.model.predict(pd.DataFrame(people))
        except Exception:
            logger.exception("Batch prediction failed")
            raise HTTPException(status_code=500, detail="Batch prediction failed")
        
        for i in range(len(good_rows)):
            result = dict(good_rows[i]["data"])
            result["row"] = good_rows[i]["row"]
            result["predicted_charge"] = round(float(predictions[i]), 2)
            results.append(result)

    logger.info(f"Batch prediction: {len(results)} predicted, {len(bad_rows)} rejected.")
    return {
        "total_rows": len(data.rows),
        "predicted": len(results),
        "failed": len(bad_rows),
        "results": results,
        "errors": bad_rows,
    }

