import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import joblib

def monitor_drift(current_data_path, baseline_data_path):
    print("Running Drift Monitoring...")
    
    if not os.path.exists(current_data_path) or not os.path.exists(baseline_data_path):
        print("Required data files for monitoring not found.")
        return

    current_df = pd.read_csv(current_data_path)
    baseline_df = pd.read_csv(baseline_data_path)
    
    features_to_monitor = ['Tenure', 'MonthlyCharges', 'TotalCharges']
    drift_results = {}

    print("\nFeature Drift Analysis (KS Test):")
    for feature in features_to_monitor:
        # Dropping NaNs for the test
        baseline_sample = baseline_df[feature].dropna()
        current_sample = current_df[feature].dropna()
        
        # KS Test
        statistic, p_value = ks_2samp(baseline_sample, current_sample)
        
        is_drift = p_value < 0.05
        drift_results[feature] = {
            "statistic": statistic,
            "p_value": p_value,
            "drift_detected": is_drift
        }
        
        status = "DRIFT DETECTED" if is_drift else "Stable"
        print(f"- {feature}: p-value = {p_value:.4f} | Status: {status}")

    return drift_results

if __name__ == "__main__":
    # In a real scenario, current_data would be a recent batch of production data
    # Here, we'll just compare the generated data against itself (no drift expected)
    # or generate a slightly shifted dataset to demonstrate.
    
    baseline = "data/customer_data.csv"
    
    # Simulate production data with drift (e.g. higher charges)
    from scripts.data_generator import generate_customer_data
    print("Simulating fresh production batch...")
    prod_df = generate_customer_data(seed=43) # Different seed
    prod_df['MonthlyCharges'] = prod_df['MonthlyCharges'] * 1.2 # Shift upward
    prod_df.to_csv("data/prod_batch.csv", index=False)
    
    monitor_drift("data/prod_batch.csv", baseline)
