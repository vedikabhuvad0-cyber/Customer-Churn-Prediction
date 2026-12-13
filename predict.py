
import os
import joblib
import pandas as pd


MODEL_FILE = "churn_model.joblib"
INPUT_FILE = "new_customers.csv"
OUTPUT_FILE = "churn_predictions.csv"


def create_sample_data():
    sample = pd.DataFrame({
        "CustomerID": [500001, 500002, 500003],
        "Age": [28, 45, 35],
        "Gender": ["Female", "Male", "Female"],
        "Tenure": [12, 36, 24],
        "Usage Frequency": [15, 8, 20],
        "Support Calls": [2, 8, 1],
        "Payment Delay": [5, 25, 2],
        "Subscription Type": [
            "Standard", "Basic", "Premium"
        ],
        "Contract Length": [
            "Annual", "Monthly", "Annual"
        ],
        "Total Spend": [500, 1200, 900],
        "Last Interaction": [10, 25, 5]
    })

    sample.to_csv(INPUT_FILE, index=False)
    return sample


def main():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            "Model file not found. Run train_model.py first."
        )

    model = joblib.load(MODEL_FILE)

    print("Saved churn model loaded successfully.")

    if not os.path.exists(INPUT_FILE):
        print("Creating sample customer data...")
        data = create_sample_data()
    else:
        data = pd.read_csv(INPUT_FILE)

    customer_ids = data["CustomerID"].copy() if "CustomerID" in data.columns else pd.Series(
        range(1, len(data) + 1)
    )

    X = data.drop(
        columns=["CustomerID", "Churn"],
        errors="ignore"
    )

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    results = pd.DataFrame({
        "CustomerID": customer_ids,
        "Churn_Prediction": [
            "Churn" if value == 1 else "Not Churn"
            for value in predictions
        ],
        "Churn_Probability": probabilities.round(4)
    })

    results.to_csv(OUTPUT_FILE, index=False)

    print("\nCustomer Churn Predictions")
    print(results.to_string(index=False))

    print("\nPrediction report saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
