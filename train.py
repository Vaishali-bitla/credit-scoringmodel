
from sklearn.base import clone
import json
import os
import joblib
import pandas as pd

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from features import add_features


# ------------------------------------------------
# 1. CREATE PROJECT DIRECTORIES
# ------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# ------------------------------------------------
# 2. LOAD GERMAN CREDIT DATASET
# ------------------------------------------------

print("Loading German Credit dataset...")

dataset = fetch_openml(
    name="credit-g",
    version=1,
    as_frame=True
)

df = dataset.data.copy()
target = dataset.target.copy()

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ------------------------------------------------
# 3. CLEAN DATA
# ------------------------------------------------

df.columns = df.columns.astype(str).str.strip()

# Convert target into numerical values:
# bad = 1, good = 0

target = target.astype(str).str.lower().str.strip()

y = target.map({
    "bad": 1,
    "good": 0
})

if y.isna().any():
    raise ValueError("Unexpected target labels found.")

# Original input columns
raw_columns = df.columns.tolist()

# Apply feature engineering
X = add_features(df)

# Identify numerical and categorical columns
numeric_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = [
    col for col in X.columns
    if col not in numeric_columns
]


# ------------------------------------------------
# 4. PREPROCESSING
# ------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_columns),
        ("categorical", categorical_transformer, categorical_columns)
    ]
)


# ------------------------------------------------
# 5. TRAIN AND TEST SPLIT
# ------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ------------------------------------------------
# 6. MACHINE LEARNING MODELS
# ------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}


# ------------------------------------------------
# 7. MODEL TRAINING AND EVALUATION
# ------------------------------------------------

results = []
trained_models = {}

print("\nTraining machine learning models...\n")

for name, classifier in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    }

    results.append(metrics)
    trained_models[name] = pipeline

    print(name)
    print("Accuracy:", round(metrics["Accuracy"], 4))
    print("Precision:", round(metrics["Precision"], 4))
    print("Recall:", round(metrics["Recall"], 4))
    print("F1 Score:", round(metrics["F1 Score"], 4))
    print("ROC AUC:", round(metrics["ROC AUC"], 4))
    print("-" * 40)


# ------------------------------------------------
# 8. SELECT BEST MODEL USING F1 SCORE
# ------------------------------------------------

metrics_df = pd.DataFrame(results)

metrics_df = metrics_df.sort_values(
    by="F1 Score",
    ascending=False
)

best_model_name = metrics_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)


# ------------------------------------------------
# 9. SAVE MODEL
# ------------------------------------------------

joblib.dump(
    best_model,
    "models/best_model.joblib"
)

metrics_df.to_csv(
    "outputs/model_metrics.csv",
    index=False
)


# ------------------------------------------------
# 10. SAVE INPUT SCHEMA AND VALIDATION RULES
# ------------------------------------------------

validation_rules = {
    "age": {
        "min": 18,
        "max": 100,
        "integer": True
    },
    "credit_amount": {
        "min": 1,
        "max": 1000000,
        "integer": True
    },
    "duration": {
        "min": 1,
        "max": 120,
        "integer": True
    },
    "installment_commitment": {
        "min": 1,
        "max": 4,
        "integer": True
    },
    "residence_since": {
        "min": 1,
        "max": 4,
        "integer": True
    },
    "existing_credits": {
        "min": 1,
        "max": 10,
        "integer": True
    },
    "num_dependents": {
        "min": 0,
        "max": 20,
        "integer": True
    }
}

categorical_values = {}

for col in categorical_columns:
    categorical_values[col] = sorted(
        X[col].dropna().astype(str).unique().tolist()
    )

schema = {
    "raw_columns": raw_columns,
    "model_columns": X.columns.tolist(),
    "numeric_columns": numeric_columns,
    "categorical_columns": categorical_columns,
    "categorical_values": categorical_values,
    "validation_rules": validation_rules
}

with open("models/input_columns.json", "w") as file:
    json.dump(schema, file, indent=4)


print("\nTraining completed successfully!")
print("Best model saved in models/best_model.joblib")
print("Metrics saved in outputs/model_metrics.csv")
print("Input validation schema saved in models/input_columns.json")
