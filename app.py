
import json
import joblib
import pandas as pd
import streamlit as st

from pathlib import Path
from features import add_features


# ------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Scoring Model")
st.write(
    "Machine Learning Based Credit Risk Prediction System"
)

st.divider()


# ------------------------------------------------
# 2. LOAD MODEL AND VALIDATION SCHEMA
# ------------------------------------------------

MODEL_PATH = Path("models/best_model.joblib")
SCHEMA_PATH = Path("models/input_columns.json")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Please run python train.py first.")
    st.stop()

if not SCHEMA_PATH.exists():
    st.error("Input schema not found. Please run python train.py first.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)

    with open(SCHEMA_PATH, "r") as file:
        schema = json.load(file)

except Exception as error:
    st.error(f"Could not load the model or schema: {error}")
    st.stop()


# ------------------------------------------------
# 3. CSV UPLOAD
# ------------------------------------------------

st.subheader("Upload Customer Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload a CSV file to continue.")
    st.stop()


# ------------------------------------------------
# 4. READ CSV FILE
# ------------------------------------------------

try:
    df = pd.read_csv(uploaded_file)

except Exception as error:
    st.error(f"Unable to read CSV file: {error}")
    st.stop()

if df.empty:
    st.error("The uploaded CSV file is empty.")
    st.stop()

if len(df.columns) == 0:
    st.error("No columns found in the uploaded file.")
    st.stop()

# Clean column names
df.columns = df.columns.astype(str).str.strip()

if df.columns.duplicated().any():
    st.error("Duplicate column names detected.")
    st.stop()

st.success("CSV file uploaded successfully!")

st.write("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

st.write(f"Total records: {len(df)}")


# ------------------------------------------------
# 5. CHECK REQUIRED COLUMNS
# ------------------------------------------------

required_columns = schema["raw_columns"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

extra_columns = [
    col for col in df.columns
    if col not in required_columns
]

if missing_columns:
    st.error("Required columns are missing from your CSV.")

    st.write("Missing columns:")
    st.write(missing_columns)

    st.stop()

if extra_columns:
    st.warning(
        f"Extra columns will be ignored: {extra_columns}"
    )

# Use only the columns required by the model
df = df[required_columns].copy()


# ------------------------------------------------
# 6. CHECK MISSING AND BLANK VALUES
# ------------------------------------------------

missing_mask = df.isna()

for col in schema["categorical_columns"]:
    blank_mask = df[col].astype("string").str.strip().eq("").fillna(False)
    missing_mask[col] = missing_mask[col] | blank_mask

if missing_mask.any().any():
    st.error("Missing or blank values detected.")

    st.write(
        "Rows containing missing values:",
        df.index[missing_mask.any(axis=1)].tolist()
    )

    st.dataframe(df[missing_mask.any(axis=1)])
    st.stop()


# ------------------------------------------------
# 7. NUMERICAL VALIDATION
# ------------------------------------------------

st.subheader("Data Validation")

rules = schema["validation_rules"]
validation_errors = []

for column, rule in rules.items():

    if column not in df.columns:
        continue

    original_values = df[column].copy()

    numeric_values = pd.to_numeric(
        original_values,
        errors="coerce"
    )

    # Check non-numeric values
    invalid_numeric = numeric_values.isna()

    if invalid_numeric.any():
        validation_errors.append(
            f"{column}: contains non-numeric values."
        )
        continue

    # Check minimum value
    invalid_min = numeric_values < rule["min"]

    # Check maximum value
    invalid_max = numeric_values > rule["max"]

    # Check integer requirement
    if rule.get("integer", False):
        invalid_integer = (
            numeric_values % 1 != 0
        )
    else:
        invalid_integer = pd.Series(
            False, index=df.index
        )

    invalid_rows = (
        invalid_min | invalid_max | invalid_integer
    )

    if invalid_rows.any():

        validation_errors.append(
            f"{column}: allowed range is "
            f"{rule['min']} to {rule['max']}."
        )

        st.write(f"Invalid values in {column}:")
        st.dataframe(
            df.loc[invalid_rows, [column]]
        )

    else:
        df[column] = numeric_values


# ------------------------------------------------
# 8. CATEGORICAL VALIDATION
# ------------------------------------------------

for column in schema["categorical_columns"]:

    if column not in df.columns:
        continue

    df[column] = df[column].astype(str).str.strip()

    allowed_values = schema["categorical_values"][column]

    invalid_categories = ~df[column].isin(allowed_values)

    if invalid_categories.any():

        invalid_values = (
            df.loc[invalid_categories, column]
            .unique()
            .tolist()
        )

        validation_errors.append(
            f"{column}: invalid categories {invalid_values}. "
            f"Allowed values: {allowed_values}"
        )


# ------------------------------------------------
# 9. DUPLICATE RECORD VALIDATION
# ------------------------------------------------

if df.duplicated().any():

    duplicate_count = int(df.duplicated().sum())

    st.warning(
        f"{duplicate_count} duplicate records detected. "
        "Please review them before making predictions."
    )

    st.dataframe(
        df[df.duplicated(keep=False)]
    )


# ------------------------------------------------
# 10. STOP IF VALIDATION FAILS
# ------------------------------------------------

if validation_errors:

    st.error(
        "Dataset validation failed. "
        "Please correct the following problems:"
    )

    for error in validation_errors:
        st.write("❌", error)

    st.stop()

st.success("All validation checks passed!")


# ------------------------------------------------
# 11. GENERATE PREDICTIONS
# ------------------------------------------------

st.divider()

st.subheader("Credit Risk Prediction")

if st.button(
    "Generate Predictions",
    type="primary",
    use_container_width=True
):

    try:

        # Apply feature engineering
        prediction_data = add_features(df)

        # Match training-time feature order
        prediction_data = prediction_data.reindex(
            columns=schema["model_columns"]
        )

        predictions = model.predict(prediction_data)

        probabilities = model.predict_proba(
            prediction_data
        )[:, 1]

        # Create output
        results = df.copy()

        results["Predicted Credit Risk"] = [
            "Bad Credit Risk" if value == 1
            else "Good Credit Risk"
            for value in predictions
        ]

        results["Bad Credit Risk Probability (%)"] = (
            probabilities * 100
        ).round(2)

        # Display results
        st.success("Predictions generated successfully!")

        st.dataframe(
            results,
            use_container_width=True
        )

        # Summary
        good_count = int((predictions == 0).sum())
        bad_count = int((predictions == 1).sum())

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Customers", len(results))
        col2.metric("Good Credit Risk", good_count)
        col3.metric("Bad Credit Risk", bad_count)

        # Download CSV
        csv_data = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Prediction Results",
            data=csv_data,
            file_name="credit_risk_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )


# ------------------------------------------------
# 12. FOOTER
# ------------------------------------------------

st.divider()

st.caption(
    "Credit Scoring Model | Machine Learning Project | "
    "For educational purposes only. Not for actual lending decisions."
)
