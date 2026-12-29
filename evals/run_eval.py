"""Eval: does retrieval cite the right manual section?

Run from the repo root:  python -m evals.run_eval
"""

from app.answer import ask

LABELLED = [
    ("What do I check when a delivery arrives?", "Receiving deliveries"),
    ("Who is allowed to drive forklifts?", "Forklift safety"),
    ("What is the forklift speed limit in the warehouse?", "Forklift safety"),
    ("When do cycle counts happen?", "Inventory counts"),
    ("What if an item is missing from its bin while picking?", "Order picking"),
    ("How fast are customer returns inspected?", "Returns processing"),
    ("What goes in the shift handover note?", "Shift handover"),
    ("What temperature should cold storage be?", "Cold storage"),
    ("Who handles late delivery escalations?", "Customer escalations"),
    ("What is the capital of France?", None),
]


def main() -> None:
    correct = 0
    for question, expected_title in LABELLED:
        result = ask(question)
        got = result["citations"][0]["title"] if result["citations"] else None
        ok = got == expected_title
        correct += ok
        print(f"{'OK  ' if ok else 'MISS'} {question} -> {got}")
    total = len(LABELLED)
    print(f"\nRetrieval accuracy: {correct}/{total} = {correct / total:.0%}")


if __name__ == "__main__":
    main()
