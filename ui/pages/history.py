"""Prediction history page: shows recent predictions from GET /history."""
import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.title("Prediction History")
st.write("Recent predictions, newest first.")

limit = st.number_input("Show last N predictions", min_value=1, max_value=100, value=20)

try:
    response = requests.get(f"{API_URL}/history", params={"limit": limit}, timeout=5)
    response.raise_for_status()
    rows = response.json()
except requests.ConnectionError:
    st.error("Could not reach the API. Is it running? (uvicorn api.main:app --reload)")
    st.stop()
except requests.RequestException as error:
    st.error(f"Could not load history: {error}")
    st.stop()

if not rows:
    st.info("No predictions yet. Make one on the main page!")
else:
    df = pd.DataFrame(rows)
    df = df[["created_at", "age", "sex", "bmi", "children", "smoker", "region", "predicted_charge"]]
    df["predicted_charge"] = df["predicted_charge"].map("${:,.2f}".format)
    st.dataframe(df, hide_index=True)