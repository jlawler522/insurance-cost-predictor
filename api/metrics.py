import json
import logging

from fastapi import APIRouter, HTTPException

from ml.metrics import load_metrics

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/metrics")
def get_metrics():
    """Return the saved model performance metrics."""
    try:
        metrics = load_metrics()
    except (OSError, json.JSONDecodeError) as error:
        logger.warning(f"Cannot load model metrics: {error}")
        raise HTTPException(
            status_code=500,
            detail="Cannot load model metrics."
        )

    logger.info("Retrieved model metrics")
    return metrics