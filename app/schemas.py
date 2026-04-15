from pydantic import BaseModel, Field
from typing import Optional, List

class CustomerData(BaseModel):
    Tenure: int = Field(..., example=24)
    MonthlyCharges: float = Field(..., example=70.5)
    PrevMonthCharges: float = Field(..., example=68.0)
    TotalCharges: Optional[float] = Field(None, example=1600.0)
    IsSenior: int = Field(0, example=0)
    HasDependents: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")

class PredictionResponse(BaseModel):
    customer_id: Optional[str] = "input_customer"
    churn_prediction: int
    churn_probability: float
    is_anomaly: bool
    anomaly_score: float
    message: str

class DriftReport(BaseModel):
    drift_detected: bool
    p_value: float
    feature: str
