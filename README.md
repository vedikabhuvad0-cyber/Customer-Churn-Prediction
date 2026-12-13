# Customer Churn Prediction Using Machine Learning

## Project Overview

This project builds a custom feature engineering and machine learning pipeline to predict customer churn using customer demographic, subscription, usage, and support data.

The project uses Python and Scikit-learn to preprocess customer data, create meaningful features, train a Logistic Regression model, and evaluate its performance using cross-validation.

## Objectives

- Analyze customer churn data.
- Perform custom feature engineering.
- Build a reusable Scikit-learn pipeline.
- Apply numerical and categorical preprocessing.
- Perform feature selection.
- Train a Logistic Regression classifier.
- Evaluate the model using 5-Fold Cross-Validation.
- Save and reload the trained pipeline using Joblib.
- Predict churn for new customers.

## Technologies Used

- Python 3.13
- NumPy
- Pandas
- Scikit-learn
- Joblib

## Dataset Information

Dataset file: `customer_churn_clean_data.csv`

Total records: 440,832

The dataset contains customer information such as:

- Age
- Gender
- Tenure
- Usage Frequency
- Support Calls
- Payment Delay
- Subscription Type
- Contract Length
- Total Spend
- Last Interaction
- Churn

The `Churn` column is the target variable:
- 0 = Not Churned
- 1 = Churned

## Feature Engineering

The project creates the following features:

1. Days Since Last Interaction – Uses the dataset's Last Interaction value.
2. Average Spend Per Tenure Month – Total Spend divided by Tenure.
3. Usage Frequency Per Tenure Month – Usage Frequency divided by Tenure.
4. Support Calls Per Tenure Month – Support Calls divided by Tenure.

These features help represent customer spending, usage, and support activity.

## Machine Learning Pipeline

The Scikit-learn pipeline includes:

1. Custom Feature Engineering
2. Numerical Preprocessing
   - Missing value imputation
   - Standard Scaling
3. Categorical Preprocessing
   - Missing value imputation
   - One-Hot Encoding
4. Feature Selection using SelectPercentile
5. Logistic Regression Classification

## Model Evaluation

The model was evaluated using Stratified 5-Fold Cross-Validation.

### Cross-Validation Results

| Metric | Result |
|---|---:|
| ROC AUC Mean | 0.9596 |
| ROC AUC Standard Deviation | 0.0004 |
| F1 Score Mean | 0.9052 |
| F1 Score Standard Deviation | 0.0007 |

### Test Results

| Metric | Result |
|---|---:|
| Test ROC AUC | 0.9589 |
| Test F1 Score | 0.9036 |
| Test Accuracy | 0.89 |

## Model Saving

The trained Scikit-learn pipeline is saved using Joblib.

Model file: `churn_model.joblib`

The saved pipeline includes feature engineering, preprocessing, feature selection, and classification steps.

## Prediction on New Customers

The `predict.py` script loads the saved model and predicts customer churn for new customer records.

Generated prediction file:

`churn_predictions.csv`

The output contains customer IDs, churn predictions, and churn probabilities.

## Project Structure

```text
Customer_Churn_Prediction/
│
├── customer_churn_clean_data.csv
├── churn_pipeline.py
├── train_model.py
├── predict.py
├── churn_model.joblib
├── evaluation_metrics.csv
├── new_customers.csv
├── churn_predictions.csv
├── requirements.txt
└── README.md
```

## How to Run the Project

### Step 1: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 2: Train the Model

```bash
python train_model.py
```

### Step 3: Generate Predictions

```bash
python predict.py
```

The prediction script creates sample customer data when `new_customers.csv` is not available.

## Conclusion

This project demonstrates a complete customer churn prediction workflow using custom feature engineering, a reusable Scikit-learn pipeline, feature selection, Logistic Regression, cross-validation, model persistence, and prediction on new customer data.

It demonstrates how machine learning can help businesses identify customers who may be likely to leave their services.