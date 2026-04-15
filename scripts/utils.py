import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom transformer to calculate ratio and lag features for churn prediction.
    """
    def __init__(self):
        pass
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        X_copy = X.copy()
        
        # 1. Ratio feature: TotalCharges per month of tenure
        # Handles tenure=0 cases by adding 1
        X_copy['ChargeRatio'] = X_copy['TotalCharges'] / (X_copy['Tenure'] + 1)
        
        # 2. Lag feature: Trend of monthly charges
        # Compares current month to previous month
        if 'PrevMonthCharges' in X_copy.columns:
            X_copy['ChargeTrend'] = X_copy['MonthlyCharges'] / (X_copy['PrevMonthCharges'] + 1)
        else:
            # Fallback for if for some reason the feature is missing at inference
            X_copy['ChargeTrend'] = 1.0
            
        return X_copy
