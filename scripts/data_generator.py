import pandas as pd
import numpy as np
import os

def generate_customer_data(n_records=2000, seed=42):
    np.random.seed(seed)
    
    # Generate base features
    customer_ids = [f"CUST-{i:04d}" for i in range(n_records)]
    tenure = np.random.randint(1, 72, size=n_records)
    monthly_charges = np.random.uniform(20, 120, size=n_records)
    is_senior = np.random.choice([0, 1], size=n_records, p=[0.85, 0.15])
    has_dependents = np.random.choice(["Yes", "No"], size=n_records)
    contract_type = np.random.choice(["Month-to-month", "One year", "Two year"], size=n_records)
    
    # Derive TotalCharges with some noise and missingness
    total_charges = (tenure * monthly_charges) + np.random.normal(0, 50, size=n_records)
    total_charges = np.clip(total_charges, a_min=monthly_charges, a_max=None)
    
    # Introduce missing values in TotalCharges (approx 5%)
    missing_indices = np.random.choice(n_records, size=int(n_records * 0.05), replace=False)
    total_charges[missing_indices] = np.nan
    
    # Realistic Churn logic: 
    # Probability increases for: Month-to-month contracts, low tenure, high monthly charges
    logit = (
        -1.5 
        + (contract_type == "Month-to-month") * 1.5 
        - (tenure / 12) * 0.4 
        + (monthly_charges / 50) * 0.8
        + is_senior * 0.5
    )
    prob_churn = 1 / (1 + np.exp(-logit))
    churn = np.random.binomial(1, prob_churn)
    
    # Create a 'lag' feature: PreviousMonthCharges
    # Usually slightly different from current MonthlyCharges
    prev_monthly_charges = monthly_charges * np.random.uniform(0.9, 1.1, size=n_records)

    data = pd.DataFrame({
        "CustomerID": customer_ids,
        "Tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "PrevMonthCharges": prev_monthly_charges,
        "TotalCharges": total_charges,
        "IsSenior": is_senior,
        "HasDependents": has_dependents,
        "Contract": contract_type,
        "Churn": churn
    })
    
    return data

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_customer_data()
    output_path = "data/customer_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset generated with {len(df)} records.")
    print(f"Saved to: {output_path}")
    print("\nData Sample:")
    print(df.head())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nChurn Balance:")
    print(df["Churn"].value_counts(normalize=True))
