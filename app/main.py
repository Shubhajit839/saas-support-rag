from fastapi import FastAPI, HTTPException
from groq import RateLimitError
from pydantic import BaseModel, Field

from app.rag import answer

app = FastAPI(title="SaaS Support RAG")


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.post("/ask")
def ask(query: Query):
    try:
        text, sources = answer(query.question)
    except RateLimitError:
        raise HTTPException(429, "Model rate limit reached. Try again shortly.")
    if "based on the documentation" in text:
        sources = []
    return {"answer": text, "sources": sources}