"""Streamlit interface for insurance cost predictions.

Run with the API already running in another terminal:
    streamlit run ui/app.py
"""
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Insurance Cost Predictor")
st.title("Insurance Cost Predictor")
st.write("Enter a person's details to estimate their yearly medical insurance charges.")

with st.form("predict_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=64, value=30, step=1)
        bmi = st.number_input("BMI", min_value=15.0, max_value=55.0, value=28.5, step=0.1)
        children = st.number_input("Children", min_value=0, max_value=5, value=0, step=1)
    with col2:
        sex = st.selectbox("Sex", ["male", "female"])
        smoker = st.selectbox("Smoker", ["no", "yes"])
        region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
    submitted = st.form_submit_button("Predict")

if submitted:
    payload = {
        "age": int(age),
        "sex": sex,
        "bmi": float(bmi),
        "children": int(children),
        "smoker": smoker,
        "region": region,
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    except requests.exceptions.RequestException:
        st.error("Couldn't reach the API. Start it first with: uvicorn api.main:app --reload")
    else:
        if resp.status_code == 200:
            charge = resp.json()["predicted_charge"]
            st.metric("Predicted yearly charges", f"${charge:,.2f}")
        elif resp.status_code == 422:
            st.error("Some inputs are invalid. Check the values and try again.")
        else:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            st.error(f"API error ({resp.status_code}): {detail}")
