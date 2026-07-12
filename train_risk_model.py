"""
Risk Stratification Model — trained on synthetic patient data
Modeled on Shukhee's actual top consultation categories: hypertension, diabetes,
chronic disease risk. In production this would train on real (anonymized) EMR/
consultation records instead of synthetic data.
"""
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

np.random.seed(42)
N = 4000

age = np.random.normal(45, 15, N).clip(18, 90)
bmi = np.random.normal(26, 5, N).clip(15, 45)
systolic_bp = np.random.normal(125, 18, N).clip(90, 200)
diastolic_bp = np.random.normal(80, 12, N).clip(60, 130)
glucose = np.random.normal(105, 30, N).clip(70, 300)
smoker = np.random.binomial(1, 0.22, N)
family_history = np.random.binomial(1, 0.30, N)
physical_activity_score = np.random.uniform(0, 10, N)  # 0=sedentary, 10=very active

# Rule-based ground truth risk score (mirrors clinical risk-factor logic),
# plus noise, to produce a learnable but realistic label.
risk_score = (
    0.03 * (age - 45)
    + 0.08 * (bmi - 25)
    + 0.04 * (systolic_bp - 120)
    + 0.03 * (diastolic_bp - 80)
    + 0.05 * (glucose - 100)
    + 1.8 * smoker
    + 1.0 * family_history
    - 0.15 * physical_activity_score
    + np.random.normal(0, 2.0, N)
)

# 3-tier risk label: 0=low, 1=moderate, 2=high
risk_label = pd.cut(
    risk_score, bins=[-np.inf, 2, 6, np.inf], labels=[0, 1, 2]
).astype(int)

df = pd.DataFrame({
    "age": age,
    "bmi": bmi,
    "systolic_bp": systolic_bp,
    "diastolic_bp": diastolic_bp,
    "glucose": glucose,
    "smoker": smoker,
    "family_history": family_history,
    "physical_activity_score": physical_activity_score,
    "risk_label": risk_label,
})

FEATURES = ["age", "bmi", "systolic_bp", "diastolic_bp", "glucose",
            "smoker", "family_history", "physical_activity_score"]

X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df["risk_label"], test_size=0.2, random_state=42, stratify=df["risk_label"]
)

model = XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=42,
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
print(classification_report(y_test, preds, target_names=["Low", "Moderate", "High"]))

joblib.dump({"model": model, "features": FEATURES}, "risk_model.joblib")
print("\nSaved model to risk_model.joblib")
