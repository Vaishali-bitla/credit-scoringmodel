
import streamlit as st
import pandas as pd
import joblib
import json

from features import add_features

st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Scoring Prediction System")
st.write("Upload applicant financial details to predict credit risk.")

# Load trained model
try:
    model = joblib.load("models/best_model.joblib")

    with open("models/input_columns.json", "r") as file:
        input_columns = json.load(file)

except FileNotFoundError:
    st.error("Model files not found. Please run train.py first.")
    st.stop()

# Upload CSV
uploaded_file = st.file_uploader(
    "Upload applicant data (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")
    st.dataframe(data.head())

    # Feature engineering
    processed_data = add_features(data)

    # Match training columns
    processed_data = processed_data.reindex(
        columns=input_columns
    )

    if st.button("Predict Credit Risk"):

        predictions = model.predict(processed_data)
        probabilities = model.predict_proba(processed_data)[:, 1]

        results = data.copy()

        results["Credit Risk"] = [
            "Bad Credit Risk" if p == 1 else "Good Credit Risk"
            for p in predictions
        ]

        results["Bad Credit Probability"] = probabilities

        st.subheader("Prediction Results")
        st.dataframe(results)

        st.download_button(
            label="Download Predictions",
            data=results.to_csv(index=False),
            file_name="credit_predictions.csv",
            mime="text/csv"
        )
