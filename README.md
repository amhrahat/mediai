# Shukhee AI Demo

A small working demo built for the Shukhee CEO interview, showing three AI
capabilities mapped directly to Shukhee's actual use cases:

1. **Risk stratification** (`main.py:46` → XGBoost) — flags patients as
   Low / Moderate / High risk for chronic disease (hypertension, diabetes)
   based on vitals. Pure on-device inference, no LLM dependency.
2. **AI triage agent** (`triage_agent.py` → LangGraph + LLM via OpenRouter) —
   classifies a patient's free-text complaint by urgency
   (Emergency / Urgent / Routine) and routes it to the right specialty,
   mirroring Shukhee's top consultation categories (dermatology, GI,
   sexual health, chronic disease, mental health, etc.).
3. **Clinical note structuring** (`note_structurer.py` → LLM via OpenRouter)
   — turns a raw teleconsultation note into structured JSON
   (symptoms, diagnosis, meds, follow-up) usable by a dashboard or
   analytics pipeline.

All three are wrapped in one FastAPI app with a single-page live demo UI
(`demo.html`, served at `/`).

## Stack

| Layer            | Choice                                            |
|------------------|---------------------------------------------------|
| Web framework    | FastAPI + Uvicorn                                 |
| Package manager  | [`uv`](https://docs.astral.sh/uv/)                |
| Risk model       | XGBoost (scikit-learn train/test split)           |
| Agent runtime    | LangGraph state machine                           |
| LLM client       | `langchain-openai` → OpenRouter (OpenAI-compat)   |
| Config           | `.env` (loaded via `python-dotenv`)               |

## Project layout

```
shukhee_demo/
├── main.py              # FastAPI app: /risk-score, /triage, /structure-note
├── triage_agent.py      # LangGraph triage + specialty routing
├── note_structurer.py   # LLM-based clinical note → JSON
├── train_risk_model.py  # Trains the XGBoost risk model → risk_model.joblib
├── risk_model.joblib    # Saved model bundle (model + feature names)
├── demo.html            # Single-page live demo UI
├── pyproject.toml       # All deps, locked by uv
├── .env                 # OPENROUTER_API_KEY, MODEL, TEMPERATURE (not committed)
├── .env.example         # Template for .env
├── requirements.txt     # Mirror of pyproject deps, for pip users
└── README.md
```

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency
management. `uv sync` creates a local `.venv` and installs everything from
`pyproject.toml`; `uv run …` runs commands inside that venv.

```bash
cd shukhee_demo

# 1. Install uv once (skip if you already have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create the venv and install all dependencies
#    (fastapi, uvicorn, xgboost, scikit-learn, langgraph,
#     langchain-openai, python-multipart, joblib, …)
uv sync

# 3. Configure your OpenRouter key
cp .env.example .env
# then edit .env and set OPENROUTER_API_KEY=sk-or-...
# MODEL defaults to openai/gpt-4o-mini — change to any OpenRouter model id.

# 4. Train the risk model (one-time, takes a few seconds; uses synthetic data)
uv run python train_risk_model.py

# 5. Start the app
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** — that's the live demo page.

### Without uv (plain pip)

```bash
cd shukhee_demo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # then edit OPENROUTER_API_KEY
python train_risk_model.py
uvicorn main:app --host 0.0.0.0 --port 8000
```

## API

All endpoints are POST `application/json`. FastAPI also exposes
auto-generated docs at **`/docs`** (Swagger UI) and **`/redoc`**.

| Method | Path             | Body                                                | Returns                                                                 |
|--------|------------------|-----------------------------------------------------|-------------------------------------------------------------------------|
| POST   | `/risk-score`    | `RiskInput` — age, bmi, BP, glucose, smoker, …      | `{ risk_category, confidence, probabilities }`                          |
| POST   | `/triage`        | `{ "complaint": "..." }`                            | `{ complaint, urgency, urgency_reason, specialty, specialty_reason }`    |
| POST   | `/structure-note`| `{ "note": "..." }`                                 | `{ symptoms[], possible_diagnosis, medications_prescribed[], … }`       |
| GET    | `/health`        | —                                                   | `{ "status": "ok" }`                                                    |
| GET    | `/`              | —                                                   | `demo.html` (the single-page UI)                                       |

### Example requests

```bash
# Risk score (no LLM, instant)
curl -X POST http://localhost:8000/risk-score \
  -H 'content-type: application/json' \
  -d '{"age":58,"bmi":31,"systolic_bp":152,"diastolic_bp":96,
       "glucose":172,"smoker":true,"family_history":true,
       "physical_activity_score":2.5}'

# Triage (LLM via OpenRouter)
curl -X POST http://localhost:8000/triage \
  -H 'content-type: application/json' \
  -d '{"complaint":"Chest pain and shortness of breath for the last hour."}'

# Note structuring (LLM via OpenRouter)
curl -X POST http://localhost:8000/structure-note \
  -H 'content-type: application/json' \
  -d '{"note":"Patient with itchy red rash on both forearms for a week.
       Prescribed hydrocortisone 1% BID and oral antihistamine.
       Follow up in 10 days if not improved."}'
```

## Configuration (`.env`)

| Variable               | Required | Default                          | Notes                                                                  |
|------------------------|----------|----------------------------------|------------------------------------------------------------------------|
| `OPENROUTER_API_KEY`   | yes      | —                                | Get one at https://openrouter.ai/keys                                  |
| `MODEL`                | no       | `openai/gpt-4o-mini`             | Any OpenRouter model id (e.g. `anthropic/claude-3.5-sonnet`)          |
| `TEMPERATURE`          | no       | `0`                              | Set >0 if you want more varied triage/structuring output              |
| `OPENROUTER_BASE_URL`  | no       | `https://openrouter.ai/api/v1`   | Override for a self-hosted OpenAI-compatible proxy                    |

## How the agent works

`triage_agent.py` builds a tiny LangGraph with two nodes:

```
[classify_urgency] -> [route_specialty] -> END
```

Each node asks the LLM (via OpenRouter) to return strict JSON; the code
defensively falls back to a safe default (`ROUTINE` urgency,
`General Medicine` specialty) if the response can't be parsed — so a
malformed LLM response never silently produces a wrong answer.

`note_structurer.py` is a single LLM call with a schema-prompt that
constrains output to the fields a downstream dashboard would need.

## Notes on the risk model

`train_risk_model.py` generates 4,000 synthetic patient records with
realistic clinical relationships (age, BMI, BP, glucose, smoking, family
history, activity level → risk), fits an XGBoost classifier on them, and
saves it to `risk_model.joblib` for the API to load at startup.

In production this would train on de-identified Shukhee consultation/EMR
data instead — worth saying explicitly in the interview so it's clear
you know the difference between a demo model and a production one.

## During the interview

- Open the page in a browser tab beforehand and leave it loaded.
- Hit all three demos once *before* the interview to warm up the
  OpenRouter call (first inference is usually slower).
- If OpenRouter is slow or unavailable live, the risk-score demo
  (endpoint 1) has no LLM dependency and always works instantly — lead
  with that one if anything looks shaky, then do triage and note
  structuring.
