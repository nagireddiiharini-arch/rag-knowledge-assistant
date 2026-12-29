"""FastAPI app: ask questions, get cited answers from the manual."""

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.answer import ask

app = FastAPI(title="RAG Knowledge Assistant")


class QuestionIn(BaseModel):
    question: str = Field(min_length=1, description="Question about the manual")


class Citation(BaseModel):
    title: str
    score: float
    text: str


class AnswerOut(BaseModel):
    answer: str
    citations: list[Citation]
    source: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerOut)
def ask_question(payload: QuestionIn) -> dict:
    return ask(payload.question)
