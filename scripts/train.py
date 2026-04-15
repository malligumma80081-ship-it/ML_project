import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, classification_report
import joblib
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.utils import FeatureEngineer


def get_preprocessor(numeric_features, categorical_features):
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

def objective(trial, X_train, y_train):
    param = {
        'verbosity': 0,
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'lambda': trial.suggest_float('lambda', 1e-8, 1.0, log=True),
        'alpha': trial.suggest_float('alpha', 1e-8, 1.0, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 9),
        'eta': trial.suggest_float('eta', 1e-3, 0.5, log=True),
        'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log=True),
        'grow_policy': trial.suggest_categorical('grow_policy', ['depthwise', 'lossguide'])
    }
    
    # Simple split for validation within Optuna
    x_tr, x_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    model = xgb.XGBClassifier(**param)
    model.fit(x_tr, y_tr)
    preds = model.predict(x_val)
    return f1_score(y_val, preds)

def run_training():
    print("Loading data...")
    if not os.path.exists("data/customer_data.csv"):
        print("Data not found. Please run scripts/data_generator.py first.")
        return

    df = pd.read_csv("data/customer_data.csv")
    X = df.drop(columns=['CustomerID', 'Churn'])
    y = df['Churn']

    # Define feature groups
    numeric_features = ['Tenure', 'MonthlyCharges', 'PrevMonthCharges', 'TotalCharges', 'IsSenior']
    categorical_features = ['HasDependents', 'Contract']

    # 1. Feature Engineering (Ratio features added)
    fe = FeatureEngineer()
    X_engineered = fe.transform(X)
    # Update numeric features to include the new ones
    numeric_features_extended = numeric_features + ['ChargeRatio', 'ChargeTrend']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_engineered, y, test_size=0.2, random_state=42)

    # 2. Preprocessing Pipeline
    preprocessor = get_preprocessor(numeric_features_extended, categorical_features)
    
    print("Fitting preprocessor...")
    X_train_preprocessed = preprocessor.fit_transform(X_train)
    X_test_preprocessed = preprocessor.transform(X_test)

    # 3. Optuna Hyperparameter Tuning
    print("Starting Optuna tuning (30 trials)...")
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, X_train_preprocessed, y_train), n_trials=30)

    print(f"Best trial: {study.best_trial.params}")

    # 4. Train final model with best params
    print("Training final XGBoost model...")
    best_model = xgb.XGBClassifier(**study.best_trial.params)
    best_model.fit(X_train_preprocessed, y_train)

    # 5. Evaluate
    y_pred = best_model.predict(X_test_preprocessed)
    print("\nModel Performance on Test Set:")
    print(classification_report(y_test, y_pred))

    # 6. Ensemble/Anomaly Detection: Isolation Forest
    print("Training Anomaly Detector (Isolation Forest)...")
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    iso_forest.fit(X_train_preprocessed)

    # 7. Save artifacts
    print("Saving models and pipeline...")
    os.makedirs("models", exist_ok=True)
    
    # Save preprocessing + feature engineering combined if possible, or separately
    # For simplicity in serving, we'll save the preprocessor and model
    joblib.dump(preprocessor, "models/preprocessor.joblib")
    joblib.dump(best_model, "models/xgb_model.joblib")
    joblib.dump(iso_forest, "models/anomaly_detector.joblib")
    joblib.dump(numeric_features_extended, "models/numeric_features.joblib")
    joblib.dump(categorical_features, "models/categorical_features.joblib")
    
    print("Training complete. Artifacts saved in 'models/'.")

if __name__ == "__main__":
    run_training()
