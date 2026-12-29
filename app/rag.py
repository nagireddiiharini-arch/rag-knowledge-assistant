"""Retrieval: chunk documents, score chunks against a question.

Version 1 uses TF-IDF, a classic keyword-scoring method, so the whole
pipeline works with no API key and no vector database. The interface
stays the same when embeddings replace TF-IDF later.
"""

import math
import re
from collections import Counter
from pathlib import Path

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "what",
    "how", "when", "who", "do", "does", "i", "we", "you", "it", "for",
    "on", "with", "must", "should", "be", "if", "at", "by", "from",
}

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "manuals.md"


def tokenise(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def chunk_document(text: str) -> list[dict]:
    """Split a markdown manual into one chunk per ## section."""
    chunks = []
    title = "Introduction"
    lines: list[str] = []

    def flush():
        body = " ".join(lines).strip()
        if body:
            chunks.append({"title": title, "text": body})

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            title = line[3:].strip()
            lines = []
        elif line.startswith("# "):
            continue
        elif line.strip():
            lines.append(line.strip())
    flush()
    return chunks


class Index:
    """TF-IDF index over document chunks."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.chunk_tokens = [Counter(tokenise(c["title"] + " " + c["text"])) for c in chunks]
        doc_count = len(chunks)
        document_frequency = Counter()
        for tokens in self.chunk_tokens:
            for word in tokens:
                document_frequency[word] += 1
        self.idf = {
            word: math.log((doc_count + 1) / (count + 1)) + 1
            for word, count in document_frequency.items()
        }

    def _vector(self, tokens: Counter) -> dict[str, float]:
        return {word: count * self.idf.get(word, 1.0) for word, count in tokens.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        shared = set(a) & set(b)
        if not shared:
            return 0.0
        dot = sum(a[w] * b[w] for w in shared)
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, question: str, top_k: int = 3) -> list[dict]:
        query_vector = self._vector(Counter(tokenise(question)))
        scored = []
        for chunk, tokens in zip(self.chunks, self.chunk_tokens):
            score = self._cosine(query_vector, self._vector(tokens))
            scored.append({**chunk, "score": round(score, 4)})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


def load_index() -> Index:
    return Index(chunk_document(DATA_FILE.read_text()))
