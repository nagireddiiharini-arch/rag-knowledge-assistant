# RAG Knowledge Assistant

## The problem
Operations teams hold the answers in manuals nobody can search fast
enough. Staff ask the same questions, answers vary by person, and a
generic chatbot invents policy that does not exist.

## What I am building
A retrieval-augmented generation (RAG) API. Manuals go in, cited
answers come out. Every answer shows the manual section it came from,
and questions the manual does not cover get an honest refusal instead
of a guess.

## Status
Version 1 working: section chunking, TF-IDF retrieval, extractive
answers with citations, refusal below a relevance threshold, and an
optional LLM answer path grounded in the retrieved chunks only.
Synthetic warehouse manual included as demo data. Next step is
embeddings and a vector store behind the same interface.

## Tech
Python, FastAPI, TF-IDF retrieval, LLM structured grounding, PyTest

## Run it locally
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Then open http://127.0.0.1:8000/docs and try POST /ask with:
```
{"question": "What is the forklift speed limit in the warehouse?"}
```

## Enable the LLM path
```
export LLM_API_KEY=your-key-here
export LLM_MODEL=gpt-4o-mini
```
Any OpenAI-compatible endpoint works via LLM_BASE_URL. Without a key,
the extractive answer returns the top manual section with its citation.

## Run the tests
```
python -m pytest
```

## Run the eval
```
python -m evals.run_eval
```
10 labelled questions, including one the manual cannot answer.
Current retrieval score: 10/10 cited the right section, and the
unanswerable question was refused. Small synthetic set, a smoke test,
not a production accuracy claim.
