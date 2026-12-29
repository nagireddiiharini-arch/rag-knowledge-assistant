from app.answer import ask
from app.rag import chunk_document, load_index


def test_chunking_splits_sections():
    chunks = chunk_document("# Title\n\n## One\nFirst body.\n\n## Two\nSecond body.")
    assert [c["title"] for c in chunks] == ["One", "Two"]


def test_retrieval_finds_forklift_section():
    results = load_index().search("Who can drive a forklift and what speed limit?")
    assert results[0]["title"] == "Forklift safety"


def test_answer_has_citation():
    result = ask("How often are cycle counts run?")
    assert result["source"] in {"extractive", "llm"}
    assert result["citations"][0]["title"] == "Inventory counts"


def test_unknown_question_is_refused():
    result = ask("What is the capital of France?")
    assert result["source"] == "refusal"
    assert result["citations"] == []


def test_cold_storage_temperature():
    result = ask("What temperature must the cold room stay at?")
    assert "2 and 6" in result["answer"]
