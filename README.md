# Shukhee AI Demo

A small working demo built for the Shukhee CEO interview, showing three AI
capabilities mapped directly to Shukhee's actual use cases:

1. **Risk stratification** (XGBoost) — flags patients as Low/Moderate/High
   risk for chronic disease (hypertension, diabetes) based on vitals.
2. **AI triage agent** (LangGraph) — classifies a patient's free-text
   complaint by urgency (Emergency/Urgent/Routine) and routes it to the
   right specialty, mirroring Shukhee's top consultation categories
   (dermatology, GI, sexual health, chronic disease, mental health).
3. **Clinical note structuring** (LLM) — turns a raw teleconsultation note
   into structured JSON (symptoms, diagnosis, meds, follow-up) usable by a
   dashboard or analytics pipeline.

All three are wrapped in one FastAPI app with a single-page live demo UI.

## Before the interview — run this once

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency
management. Dependencies are declared in `pyproject.toml`; `uv sync`
installs them into a local `.venv` and `uv run` runs commands in that venv.

```bash
cd shukhee_demo

# Install uv once (skip if already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create the venv and install all dependencies (fastapi, xgboost,
# scikit-learn, langgraph, langchain-ollama, ollama, joblib, …)
uv sync

# Make sure Ollama is running with a small instruct model pulled, e.g.:
ollama pull granite4:3b
# (or set OLLAMA_MODEL env var to whatever model you already have, e.g. llama3.2:3b)

# Train the risk model (takes a few seconds, only needs to run once)
uv run python train_risk_model.py

# Start the app
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

### Without uv (plain pip)

```bash
cd shukhee_demo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 train_risk_model.py
uvicorn main:app --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000** — that's the live demo page.

## During the interview

- Open the page in a browser tab beforehand and leave it loaded.
- Run all three demos once *before* the interview to warm up Ollama
  (first inference call is always slower).
- If Ollama is slow/unavailable live, the risk-score demo (endpoint 1)
  has zero LLM dependency and always works instantly — lead with that
  one if anything looks shaky, then do triage and note structuring.

## Environment variables (optional)

- `OLLAMA_MODEL` — defaults to `granite4:3b`
- `OLLAMA_BASE_URL` — defaults to `http://localhost:11434`

## Notes on the risk model

Trained on synthetic data with realistic clinical relationships (age, BMI,
BP, glucose, smoking, family history, activity level → risk). In production
this would train on de-identified Shukhee consultation/EMR data instead —
worth saying explicitly in the interview so it's clear you know the
difference between a demo and a production model.
