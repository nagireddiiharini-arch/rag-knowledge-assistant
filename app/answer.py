"""Answering: grounded answers with citations, or an honest refusal.

If LLM_API_KEY is set, the model answers using only the retrieved
chunks. Otherwise the top chunk is returned as an extractive answer.
If retrieval finds nothing relevant, we refuse instead of guessing.
"""

import os

import httpx

from app.rag import load_index

MIN_SCORE = 0.08
_index = None


def get_index():
    global _index
    if _index is None:
        _index = load_index()
    return _index


def llm_answer(question: str, chunks: list[dict]) -> str | None:
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        return None
    base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    context = "\n\n".join(f"[{c['title']}] {c['text']}" for c in chunks)
    prompt = (
        "Answer the question using ONLY the manual excerpts below. "
        "If the excerpts do not contain the answer, say you do not know. "
        "Cite the section title in square brackets.\n\n"
        f"Manual excerpts:\n{context}\n\nQuestion: {question}"
    )
    try:
        response = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=20,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def ask(question: str) -> dict:
    results = get_index().search(question, top_k=3)
    relevant = [r for r in results if r["score"] >= MIN_SCORE]
    if not relevant:
        return {
            "answer": "I do not know. The manual does not cover that.",
            "citations": [],
            "source": "refusal",
        }
    citations = [
        {"title": r["title"], "score": r["score"], "text": r["text"]} for r in relevant
    ]
    generated = llm_answer(question, relevant)
    if generated:
        return {"answer": generated, "citations": citations, "source": "llm"}
    top = relevant[0]
    return {
        "answer": f"{top['text']} [{top['title']}]",
        "citations": citations,
        "source": "extractive",
    }
