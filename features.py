
import pandas as pd

def add_features(data):
    data = data.copy()

    if "credit_amount" in data.columns and "duration" in data.columns:
        data["credit_amount_per_month"] = (
            data["credit_amount"] / data["duration"]
        )

    return data
