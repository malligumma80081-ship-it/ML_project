from fastapi.testclient import TestClient
import sys
import os
import joblib

# Ensure the root directory is in the path so we can import 'app'
sys.path.append(os.getcwd())

from app.main import app

def test_inference_logic():
    # Using 'with' triggers the @app.on_event("startup")
    with TestClient(app) as client:
        # Check if models exist
        if not os.path.exists("models/xgb_model.joblib"):
            print("Models not found. Please run 'python pipeline.py' first.")
            return

        # Sample input data
        payload = {
            "Tenure": 24,
            "MonthlyCharges": 70.5,
            "PrevMonthCharges": 68.0,
            "TotalCharges": 1600.0,
            "IsSenior": 0,
            "HasDependents": "No",
            "Contract": "Month-to-month"
        }

        print("\nSending Test Request to Serving Layer...")
        response = client.post("/predict", json=payload)
    
    if response.status_code == 200:
        data = response.json()
        print("Success! Response:")
        print(f"- Prediction: {data['churn_prediction']}")
        print(f"- Probability: {data['churn_probability']:.4f}")
        print(f"- Is Anomaly: {data['is_anomaly']}")
        print(f"- Message: {data['message']}")
    else:
        print(f"Error: {response.status_code}")
        print(response.json())

if __name__ == "__main__":
    test_inference_logic()
