
import pandas as pd


def add_features(data):
    """
    Create additional features required by the credit scoring model.
    """

    df = data.copy()

    if "credit_amount" in df.columns and "duration" in df.columns:
        duration = pd.to_numeric(df["duration"], errors="coerce")
        amount = pd.to_numeric(df["credit_amount"], errors="coerce")

        df["credit_amount_per_month"] = (
            amount / duration.where(duration > 0)
        )

    return df
