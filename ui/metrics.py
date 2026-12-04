import logging

import pandas as pd
import requests
import streamlit as st

logger = logging.getLogger(__name__)
API_URL = "http://127.0.0.1:8000"


def fetch_metrics():
    response = requests.get(
        f"{API_URL}/metrics", timeout=10
    )
    response.raise_for_status()
    return response.json()


def show_metrics():
    st.header("Model Performance")
    st.write("Compare the performance of insurance cost prediction models.")

    try:
        metrics = fetch_metrics()
    except requests.RequestException as error:
        logger.warning(f"Cannot retrieve model metrics: {error}")
        st.error("Cannot load model metrics. Check that the API is running.")
        return

    if not metrics or not metrics.get("results"):
        st.info("No model metrics available.")
        return

    st.write("Best model:", metrics["best_model"].replace("_", " ").title())
    st.write("Training rows:", metrics["train_rows"])
    st.write("Testing rows:", metrics["test_rows"])

    records = []

    for model, scores in metrics["results"].items():
        records.append({
            "Model": model.replace("_", " ").title(),
            "MAE ($)": scores["mae"],
            "RMSE ($)": scores["rmse"],
            "R2": scores["r2"]
        })

    metrics_df = pd.DataFrame(records)

    st.header("Model Comparison")
    st.dataframe(metrics_df, hide_index=True)

    metric = st.selectbox(
        "Select a metric to compare",
        ["MAE ($)", "RMSE ($)", "R2"]
    )

    st.bar_chart(metrics_df, x="Model", y=metric)

    if metric == "R2":
        st.write("Higher R2 indicates better model performance.")
    else:
        st.write("Lower error indicates better model performance.")

    logger.info(f"Displayed model metrics: models={len(metrics_df)}")


if __name__ == "__main__":
    show_metrics()