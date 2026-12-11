from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

Path("models").mkdir(exist_ok=True)
rng = np.random.default_rng(42)
n = 10000

df = pd.DataFrame({
    "amount": np.round(rng.exponential(120, n), 2),
    "hour": rng.integers(0, 24, n),
    "device_risk": np.round(rng.uniform(0, 1, n), 3),
    "ip_risk": np.round(rng.uniform(0, 1, n), 3),
})
prob = 1 / (1 + np.exp(-(-5.0 + 0.008 * df["amount"] + 2.3 * df["device_risk"] + 2.0 * df["ip_risk"])))
df["is_fraud"] = rng.binomial(1, prob)

X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train_bal, y_train_bal = SMOTE(random_state=42).fit_resample(X_train, y_train)

model = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
model.fit(X_train_bal, y_train_bal)

probs = model.predict_proba(X_test)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
threshold = next((float(t) for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds) if r >= 0.80 and p >= 0.25), 0.5)

print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f} | Threshold: {threshold:.3f}")
print(classification_report(y_test, (probs >= threshold).astype(int), digits=4))

joblib.dump({
    "model": model,
    "explainer": shap.TreeExplainer(model),
    "features": list(X.columns),
    "threshold": threshold,
}, "models/fraud.joblib")
