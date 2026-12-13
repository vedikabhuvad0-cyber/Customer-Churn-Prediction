
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Total Spend",
    "days_since_last_interaction",
    "average_spend_per_tenure_month",
    "usage_frequency_per_tenure_month",
    "support_calls_per_tenure_month"
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Subscription Type",
    "Contract Length"
]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        required_columns = [
            "Age", "Tenure", "Usage Frequency",
            "Support Calls", "Payment Delay",
            "Subscription Type", "Contract Length",
            "Total Spend", "Last Interaction", "Gender"
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        numeric_columns = [
            "Age", "Tenure", "Usage Frequency",
            "Support Calls", "Payment Delay",
            "Total Spend", "Last Interaction"
        ]

        for col in numeric_columns:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        tenure = df["Tenure"].clip(lower=1)

        df["days_since_last_interaction"] = (
            df["Last Interaction"]
        )

        df["average_spend_per_tenure_month"] = (
            df["Total Spend"] / tenure
        )

        df["usage_frequency_per_tenure_month"] = (
            df["Usage Frequency"] / tenure
        )

        df["support_calls_per_tenure_month"] = (
            df["Support Calls"] / tenure
        )

        df = df.replace(
            [np.inf, -np.inf], np.nan
        )

        return df[
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        ]


def build_pipeline():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    pipeline = Pipeline([
        (
            "feature_engineering",
            ChurnFeatureEngineer()
        ),
        (
            "preprocessing",
            preprocessor
        ),
        (
            "feature_selection",
            SelectPercentile(
                score_func=f_classif,
                percentile=80
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    return pipeline
