
import os
import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from churn_pipeline import build_pipeline


DATA_FILE = "customer_churn_clean_data.csv"
MODEL_FILE = "churn_model.joblib"


def load_dataset():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    data = pd.read_csv(DATA_FILE)

    if "Churn" not in data.columns:
        raise ValueError("Churn target column is missing.")

    data["Churn"] = pd.to_numeric(
        data["Churn"], errors="coerce"
    )

    data = data.dropna(subset=["Churn"]).copy()

    if not data["Churn"].isin([0, 1]).all():
        raise ValueError(
            "Churn must contain only 0 and 1."
        )

    y = data["Churn"].astype(int)

    X = data.drop(
        columns=["Churn", "CustomerID"],
        errors="ignore"
    )

    return X, y


def main():
    print("Loading customer churn dataset...")

    X, y = load_dataset()

    print("Total records:", len(X))
    print("Churn distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    pipeline = build_pipeline()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1"
    }

    print("\nStarting 5-Fold Cross-Validation...")

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

    roc_mean = cv_results["test_roc_auc"].mean()
    roc_std = cv_results["test_roc_auc"].std()

    f1_mean = cv_results["test_f1"].mean()
    f1_std = cv_results["test_f1"].std()

    print("\nCross-Validation Results")
    print("------------------------")
    print(f"ROC AUC Mean: {roc_mean:.4f}")
    print(f"ROC AUC Std:  {roc_std:.4f}")
    print(f"F1 Mean:      {f1_mean:.4f}")
    print(f"F1 Std:       {f1_std:.4f}")

    print("\nTraining final model...")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    test_roc_auc = roc_auc_score(
        y_test, probabilities
    )

    test_f1 = f1_score(
        y_test, predictions
    )

    print("\nTest Set Results")
    print("----------------")
    print(f"ROC AUC: {test_roc_auc:.4f}")
    print(f"F1 Score: {test_f1:.4f}")

    print("\nClassification Report")
    print(classification_report(
        y_test, predictions,
        target_names=["Not Churned", "Churned"]
    ))

    print("Confusion Matrix")
    print(confusion_matrix(y_test, predictions))

    joblib.dump(pipeline, MODEL_FILE)

    print("\nModel saved successfully:", MODEL_FILE)

    metrics = pd.DataFrame({
        "Metric": [
            "Cross Validation ROC AUC Mean",
            "Cross Validation ROC AUC Std",
            "Cross Validation F1 Mean",
            "Cross Validation F1 Std",
            "Test ROC AUC",
            "Test F1 Score"
        ],
        "Value": [
            roc_mean,
            roc_std,
            f1_mean,
            f1_std,
            test_roc_auc,
            test_f1
        ]
    })

    metrics.to_csv(
        "evaluation_metrics.csv",
        index=False
    )

    print("Evaluation metrics saved successfully.")


if __name__ == "__main__":
    main()
