import json
import logging

import pandas as pd
import requests
import streamlit as st

logger = logging.getLogger(__name__)
API_URL = "http://127.0.0.1:8000"

REQUIRED_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]
TEMPLATE = (
    "age,sex,bmi,children,smoker,region\n"
    "30,male,28.5,1,no,northeast\n"
    "45,female,32.2,2,yes,southeast\n"
)

def read_csv(uploaded): 
    """Read the uploaded file into a table or return None if it isn't a valid CSV."""

    try:
        df = pd.read_csv(uploaded)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        logger.warning(f"Cannot read uploaded CSV: {error}")
        return None
    
    cleaned_columns = []
    for column in df.columns:
        cleaned_columns.append(column.strip().lower())
    df.columns = cleaned_columns
    return df


def send_rows(rows):
    """Send the rows to the API and return the response."""
    return requests.post(f"{API_URL}/predict/batch", json={"rows": rows}, timeout=30)

def show_results(body):
    """Show the summary numbers, the predictions tables, and the rejected rows."""
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows in the file", body["total_rows"])
    col2.metric("Rows predicted", body["predicted"])
    col3.metric("Rejected", body["failed"])

    if body["results"]:
        results = pd.DataFrame(body["results"])
        st.subheader("Predictions")
        st.dataframe(results, hide_index=True)
        st.write(f"Average predicted charge: ${results['predicted_charge'].mean():,.2f}")
        st.download_button(
            "Download predictions as CSV",
            results.to_csv(index=False),
            "predictions.csv",
            "text/csv",
        )

    if body["errors"]:
        st.subheader("Rejected rows")
        error_table = []
        for error in body["errors"]:
            error_table.append({"Row": error["row"], "Problem": "; ".join(error["errors"])})
        st.dataframe(pd.DataFrame(error_table), hide_index=True)


def show_batch():
    st.header("Batch Predictions")
    st.write(
        "Upload a CSV with the columns age, sex, bmi, children, smoker, and region " \
        "to estimate yearly charges for many people at once."
    )
    st.download_button("Download a template CSV", TEMPLATE, "batch_template.csv", "text/csv")

    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is None:
        st.session_state.pop("batch_result", None)
        return
    
    df = read_csv(uploaded)
    if df is None:
        st.error("Couldn't read that file. Make sure it's a CSV.")
        return
    
    missing = []
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            missing.append(column)

    if missing:
        st.error(f"Missing columns in the uploaded file: {', '.join(missing)}")
        return

    st.write(f"Preview ({len(df)}):")
    st.dataframe(df[REQUIRED_COLUMNS].head(), hide_index=True)

    if st.button("Predict all rows"):
        rows = json.loads(df[REQUIRED_COLUMNS].to_json(orient="records"))
        try:
            resp = send_rows(rows)
        except requests.exceptions.RequestException as error:
            logger.warning(f"Cannot reach the API: {error}")
            st.error("Couldn't reach the API. Start it first with: uvicorn api.main:app --reload")
            return
        
        if resp.status_code == 200:
            st.session_state["batch_result"] = {"file": uploaded.name, "body": resp.json()}
            logger.info(f"Displayed batch predictions for {uploaded.name}")
        elif resp.status_code == 422:
            st.error(f"The file must have between 1 and 1,000 rows.")
            return
        else:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            st.error(f"API error ({resp.status_code}): {detail}")
            return
        
    saved = st.session_state.get("batch_result")
    if saved and saved["file"] == uploaded.name:
        show_results(saved["body"])

    

if __name__ == "__main__":
    show_batch()