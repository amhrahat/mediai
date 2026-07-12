"""
Shukhee AI Demo — FastAPI wrapper
Three endpoints:
  POST /risk-score        -> XGBoost chronic-disease risk stratification
  POST /triage             -> LangGraph urgency classification + specialty routing
  POST /structure-note      -> LLM-based clinical note structuring
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os

from triage_agent import run_triage
from note_structurer import structure_note

app = FastAPI(title="Shukhee AI Demo", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "risk_model.joblib")
_bundle = joblib.load(MODEL_PATH)
risk_model = _bundle["model"]
FEATURES = _bundle["features"]
RISK_LABELS = {0: "Low", 1: "Moderate", 2: "High"}


class RiskInput(BaseModel):
    age: float = Field(..., ge=0, le=120)
    bmi: float = Field(..., ge=10, le=70)
    systolic_bp: float = Field(..., ge=60, le=260)
    diastolic_bp: float = Field(..., ge=40, le=160)
    glucose: float = Field(..., ge=40, le=500)
    smoker: bool
    family_history: bool
    physical_activity_score: float = Field(..., ge=0, le=10)


class TriageInput(BaseModel):
    complaint: str = Field(..., min_length=3)


class NoteInput(BaseModel):
    note: str = Field(..., min_length=3)


@app.get("/")
def serve_demo():
    return FileResponse(os.path.join(os.path.dirname(__file__), "demo.html"))


@app.post("/risk-score")
def risk_score(payload: RiskInput):
    row = np.array([[
        payload.age, payload.bmi, payload.systolic_bp, payload.diastolic_bp,
        payload.glucose, int(payload.smoker), int(payload.family_history),
        payload.physical_activity_score,
    ]])
    proba = risk_model.predict_proba(row)[0]
    pred_class = int(np.argmax(proba))
    return {
        "risk_category": RISK_LABELS[pred_class],
        "confidence": round(float(proba[pred_class]), 3),
        "probabilities": {
            RISK_LABELS[i]: round(float(p), 3) for i, p in enumerate(proba)
        },
    }


@app.post("/triage")
def triage(payload: TriageInput):
    try:
        return run_triage(payload.complaint)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Triage agent error (is Ollama running?): {e}")


@app.post("/structure-note")
def structure(payload: NoteInput):
    try:
        return structure_note(payload.note)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Note structurer error (is Ollama running?): {e}")


@app.get("/health")
def health():
    return {"status": "ok"}
