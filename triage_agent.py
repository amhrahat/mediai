"""
AI Triage Agent — LangGraph state machine
Classifies a patient's free-text complaint by urgency, then routes to the
right specialty. The specialty list covers common telehealth consultation
categories (dermatology, GI, sexual health, chronic disease, mental health).
"""
import os
import json
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()




SPECIALTIES = [
    "General Medicine", "Dermatology", "Gastroenterology", "Cardiology",
    "Endocrinology (Diabetes)", "Mental Health", "Sexual Health",
    "Respiratory Medicine", "Emergency / Immediate Care",
]

llm = ChatOpenAI(
        api_key= os.getenv("OPENROUTER_API_KEY")    ,
        base_url="https://openrouter.ai/api/v1",
        model=os.getenv("MODEL"),
        temperature=0.0,
    )

class TriageState(TypedDict):
    complaint: str
    urgency: Optional[str]
    urgency_reason: Optional[str]
    specialty: Optional[str]
    specialty_reason: Optional[str]


def classify_urgency(state: TriageState) -> TriageState:
    prompt = f"""You are a medical triage assistant for a Bangladeshi telehealth platform.
Classify the urgency of this patient complaint as exactly one of: EMERGENCY, URGENT, ROUTINE.

EMERGENCY = life-threatening, needs immediate in-person/emergency care (chest pain, severe bleeding, difficulty breathing, stroke signs)
URGENT = needs care within 24 hours, not life-threatening
ROUTINE = can be scheduled as a normal teleconsultation

Patient complaint: "{state['complaint']}"

Respond ONLY with valid JSON, no other text:
{{"urgency": "EMERGENCY|URGENT|ROUTINE", "reason": "one short sentence"}}"""

    response = llm.invoke(prompt)
    try:
        parsed = json.loads(_extract_json(response.content))
        state["urgency"] = parsed.get("urgency", "ROUTINE")
        state["urgency_reason"] = parsed.get("reason", "")
    except Exception:
        state["urgency"] = "ROUTINE"
        state["urgency_reason"] = "Could not parse model output; defaulted to routine for safety review."
    return state


def route_specialty(state: TriageState) -> TriageState:
    prompt = f"""You are routing a patient to the correct specialty on a telehealth platform.
Available specialties: {", ".join(SPECIALTIES)}

Patient complaint: "{state['complaint']}"
Urgency level already determined: {state['urgency']}

Respond ONLY with valid JSON, no other text:
{{"specialty": "<one of the exact specialty names above>", "reason": "one short sentence"}}"""

    response = llm.invoke(prompt)
    try:
        parsed = json.loads(_extract_json(response.content))
        state["specialty"] = parsed.get("specialty", "General Medicine")
        state["specialty_reason"] = parsed.get("reason", "")
    except Exception:
        state["specialty"] = "General Medicine"
        state["specialty_reason"] = "Could not parse model output; defaulted to general medicine."
    return state


def _extract_json(text: str) -> str:
    """Pull the first {...} block out of a model response that may include extra text."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model output")
    return text[start:end + 1]


def build_triage_graph():
    graph = StateGraph(TriageState)
    graph.add_node("classify_urgency", classify_urgency)
    graph.add_node("route_specialty", route_specialty)
    graph.set_entry_point("classify_urgency")
    graph.add_edge("classify_urgency", "route_specialty")
    graph.add_edge("route_specialty", END)
    return graph.compile()


triage_graph = build_triage_graph()


def run_triage(complaint: str) -> dict:
    result = triage_graph.invoke({"complaint": complaint})
    return {
        "complaint": complaint,
        "urgency": result["urgency"],
        "urgency_reason": result["urgency_reason"],
        "specialty": result["specialty"],
        "specialty_reason": result["specialty_reason"],
    }
