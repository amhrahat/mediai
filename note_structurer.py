"""
Clinical Note Structurer
Turns a raw, free-text teleconsultation note into structured fields a
doctor's dashboard or population-health analytics pipeline could use.
"""
import os
import json
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
        api_key= os.getenv("OPENROUTER_API_KEY")    ,
        base_url="https://openrouter.ai/api/v1",
        model=os.getenv("MODEL"),
        temperature=0.0,
    )



SCHEMA_PROMPT = """You are a clinical documentation assistant. Convert the raw consultation
note below into structured JSON with exactly these fields:

- "symptoms": list of symptoms mentioned
- "possible_diagnosis": short string, doctor's working diagnosis if stated, else "not specified"
- "medications_prescribed": list of medications mentioned (empty list if none)
- "follow_up_needed": true or false
- "follow_up_timeframe": string like "1 week", "2 weeks", "none", based on note
- "urgency_flag": "low", "medium", or "high" based on severity implied in note

Raw consultation note:
\"\"\"{note}\"\"\"

Respond ONLY with valid JSON matching the schema above, no other text."""


def _extract_json(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model output")
    return text[start:end + 1]


def structure_note(raw_note: str) -> dict:
    prompt = SCHEMA_PROMPT.format(note=raw_note)
    response = llm.invoke(prompt)
    try:
        parsed = json.loads(_extract_json(response.content))
    except Exception:
        parsed = {
            "symptoms": [],
            "possible_diagnosis": "not specified",
            "medications_prescribed": [],
            "follow_up_needed": False,
            "follow_up_timeframe": "none",
            "urgency_flag": "low",
            "parse_error": "Model output could not be parsed as JSON; showing raw text below.",
            "raw_model_output": response.content,
        }
    return parsed
