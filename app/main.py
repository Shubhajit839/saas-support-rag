from fastapi import FastAPI, HTTPException
from groq import RateLimitError
from pydantic import BaseModel, Field

from app.agent import agent

app = FastAPI(title="SaaS Support RAG")


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.post("/ask")
def ask(query: Query):
    try:
        result = agent.invoke({"question": query.question})
    except RateLimitError:
        raise HTTPException(429, "Model rate limit reached. Try again shortly.")
    return {
        "action": result["action"],
        "answer": result["reply"],
        "sources": result["sources"],
    }