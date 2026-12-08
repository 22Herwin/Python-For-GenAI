"""Module 16 exercises - comparison utilities and CSV eval dashboard."""

import csv
from dataclasses import asdict
from pathlib import Path


def precision_at_k(ids: list[str], relevant: set[str], k: int = 3) -> float:
    return sum(item in relevant for item in ids[:k]) / max(min(k, len(ids)), 1)


def compare_retrievers(test_cases: list[dict], methods: dict[str, callable], k: int = 3) -> dict[str, float]:
    scores = {name: [] for name in methods}
    for case in test_cases:
        for name, retrieve in methods.items():
            scores[name].append(precision_at_k(retrieve(case["query"], k), set(case["relevant_ids"]), k))
    return {name: round(sum(values) / len(values), 3) for name, values in scores.items()}


def save_eval_csv(results: list, output: str = "data/rag_eval.csv") -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(item) for item in results]
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return path
