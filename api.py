import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

bundle = joblib.load("models/fraud.joblib")
app = FastAPI(title="SentinelGuard API")

class Tx(BaseModel):
    amount: float
    hour: int
    device_risk: float
    ip_risk: float

@app.post("/predict")
def predict(tx: Tx):
    row = pd.DataFrame([tx.model_dump()])[bundle["features"]]
    score = float(bundle["model"].predict_proba(row)[:, 1][0])
    shap_vals = bundle["explainer"].shap_values(row)[0]
    reasons = sorted(zip(bundle["features"], [round(float(v), 4) for v in shap_vals]), key=lambda x: abs(x[1]), reverse=True)
    return {
        "risk_score": round(score, 4),
        "alert": score >= bundle["threshold"],
        "top_reasons": reasons[:2],
    }