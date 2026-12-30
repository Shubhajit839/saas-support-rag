import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.rag import answer, llm

TICKETS = Path("data/tickets.jsonl")


class State(TypedDict, total=False):
    question: str
    action: str
    reply: str
    sources: list[str]


def route(state):
    prompt = f"""Classify this Supabase support message. Reply with one word.
ESCALATE: billing, refunds, account access, outage, data loss, or asks for a human.
CLARIFY: too vague to search, such as "it is not working".
ANSWER: anything else.

Message: {state["question"]}"""
    word = llm.invoke(prompt).content.upper()
    action = next((a for a in ("ESCALATE", "CLARIFY") if a in word), "ANSWER")
    return {"action": action.lower()}


def respond(state):
    text, sources = answer(state["question"])
    if "based on the documentation" in text:
        return {"action": "escalate"}
    return {"reply": text, "sources": sources}


def clarify(state):
    prompt = f"Ask one short follow-up question to understand this Supabase problem: {state['question']}"
    return {"reply": llm.invoke(prompt).content, "sources": []}


def escalate(state):
    ticket = {"time": datetime.now(timezone.utc).isoformat(), "question": state["question"]}
    with TICKETS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ticket) + "\n")
    return {"action": "escalate", "reply": "I've logged this for a human support agent.", "sources": []}


graph = StateGraph(State)
graph.add_node("route", route)
graph.add_node("answer", respond)
graph.add_node("clarify", clarify)
graph.add_node("escalate", escalate)
graph.add_edge(START, "route")
graph.add_conditional_edges("route", lambda s: s["action"], ["answer", "clarify", "escalate"])
graph.add_conditional_edges(
    "answer", lambda s: "escalate" if s["action"] == "escalate" else END, ["escalate", END]
)
graph.add_edge("clarify", END)
graph.add_edge("escalate", END)
agent = graph.compile()