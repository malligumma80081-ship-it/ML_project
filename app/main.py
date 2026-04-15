from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
import numpy as np
import os
import sys
from scripts.utils import FeatureEngineer
from app.schemas import CustomerData, PredictionResponse

# Ensure scripts directory is in path to import FeatureEngineer if needed 
# (though it might be serialized in the joblib if defined in a module)
sys.path.append(os.path.abspath("scripts"))

app = FastAPI(title="Customer Churn Prediction API")

# Global variables for models
preprocessor = None
model = None
anomaly_detector = None

@app.on_event("startup")
def load_models():
    global preprocessor, model, anomaly_detector
    try:
        preprocessor = joblib.load("models/preprocessor.joblib")
        model = joblib.load("models/xgb_model.joblib")
        anomaly_detector = joblib.load("models/anomaly_detector.joblib")
        print("Models loaded successfully.")
    except Exception as e:
        print(f"Error loading models: {e}")

@app.get("/")
def read_root():
    return {"status": "Online", "model": "XGBoost-Churn-v1"}

@app.post("/predict", response_model=PredictionResponse)
def predict(data: CustomerData):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=500, detail="Models not loaded")

    # Convert input to DataFrame
    input_df = pd.DataFrame([data.dict()])
    
    # Apply Feature Engineering (Ratio & Lag) via shared Utility
    fe = FeatureEngineer()
    input_df = fe.transform(input_df)
    
    # Ensure columns match training (handle order and missingness)
    # Note: Preprocessor expects specific order if not using named columns
    try:
        X_preprocessed = preprocessor.transform(input_df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Preprocessing error: {e}")

    # Check for anomaly
    # Isolation Forest returns -1 for anomalies, 1 for normal
    anomaly_flag = anomaly_detector.predict(X_preprocessed)[0]
    is_anomaly = True if anomaly_flag == -1 else False
    anomaly_score = float(anomaly_detector.decision_function(X_preprocessed)[0])

    # Predict probability and class
    prob = float(model.predict_proba(X_preprocessed)[0][1])
    prediction = int(model.predict(X_preprocessed)[0])

    message = "Normal prediction"
    if is_anomaly:
        message = "WARNING: Input detected as anomaly. Prediction may be unreliable."

    return {
        "churn_prediction": prediction,
        "churn_probability": prob,
        "is_anomaly": is_anomaly,
        "anomaly_score": anomaly_score,
        "message": message
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
