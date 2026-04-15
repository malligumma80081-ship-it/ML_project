# Customer Churn Prediction System

This is a production-grade end-to-end ML system for predicting customer churn. It includes synthetic data generation, automated feature engineering, hyperparameter optimization with Optuna, anomaly detection, real-time serving via FastAPI, and drift monitoring.

## System Architecture

1.  **Data Generation**: Generates 2,000 realistic customer records with churn patterns.
2.  **ML Pipeline**: 
    - Imputation & Encoding
    - Custom Feature Engineering (Charge Ratios)
    - XGBoost Classifier
3.  **Optimization**: Optuna runs 30 search trials to find the best hyperparameters.
4.  **Anomaly Detection**: Isolation Forest flags out-of-distribution inputs during inference.
5.  **Serving**: FastAPI endpoint `/predict` for real-time inference.
6.  **Monitoring**: Drift detection using Kolmogorov-Smirnov tests comparing production batches against training baselines.

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
This script triggers data generation, training, tuning, and monitoring in one go.
```bash
python pipeline.py
```

### 3. Start the Serving API
```bash
uvicorn app.main:app --reload
```

## API Usage

- **Endpoint**: `POST http://localhost:8000/predict`
- **Payload Example**:
  ```json
  {
    "Tenure": 24,
    "MonthlyCharges": 70.5,
    "TotalCharges": 1600.0,
    "IsSenior": 0,
    "HasDependents": "No",
    "Contract": "Month-to-month"
  }
  ```

## Monitoring Metrics
The system tracks:
- **F1-Score**: Primary metric for churn classification.
- **Drift (p-value)**: Kolmogorov-Smirnov test results for key features.
- **Anomaly Score**: Confidence metric from Isolation Forest.
